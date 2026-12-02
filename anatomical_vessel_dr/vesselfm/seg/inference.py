""" Script to perform inference with vesselFM."""

import logging
import warnings
from pathlib import Path

import torch
import torch.nn.functional as F
import hydra
import numpy as np
import nibabel as nib
from nibabel.orientations import apply_orientation, axcodes2ornt, io_orientation, ornt_transform
from tqdm import tqdm
from huggingface_hub import hf_hub_download
from monai.inferers import SlidingWindowInfererAdapt
from skimage.morphology import remove_small_objects
from skimage.exposure import equalize_hist

from anatomical_vessel_dr.vesselfm.seg.utils.data import generate_transforms
from anatomical_vessel_dr.vesselfm.seg.utils.io import determine_reader_writer
from anatomical_vessel_dr.vesselfm.seg.utils.evaluation import Evaluator, calculate_mean_metrics


warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)

# Training orientation: dataset.py loads the seed label maps with MONAI (nibabel x, y, z array order) and reorients
# them with Orientationd(axcodes="RAS").
TRAIN_AXCODES = ("R", "A", "S")

def to_train_orientation(image_data, image_path):
    """Present an image as in training (opt-in `train_orientation`).

    The SimpleITK reader returns the (z, y, x) array of the image as stored (e.g. LPS for most test sets), while the
    network was trained on RAS-oriented arrays in nibabel (x, y, z) order. Returns the reoriented array and the
    orientation transform that maps it back (see from_train_orientation).
    """
    affine = nib.load(str(image_path)).affine
    to_train = ornt_transform(io_orientation(affine), axcodes2ornt(TRAIN_AXCODES))
    from_train = ornt_transform(axcodes2ornt(TRAIN_AXCODES), io_orientation(affine))
    logger.info(f"train orientation: {''.join(nib.aff2axcodes(affine))} -> {''.join(TRAIN_AXCODES)}")
    return apply_orientation(np.asarray(image_data).transpose(2, 1, 0), to_train), from_train

def from_train_orientation(array, from_train):
    """Map an array in training orientation back to the reader's (z, y, x) layout of the stored image."""
    return np.ascontiguousarray(apply_orientation(array, from_train).transpose(2, 1, 0))

def load_model(cfg, device):
    try:
        logger.info(f"Loading model from {cfg.ckpt_path}.")
        # ckpt = torch.load(Path(cfg.ckpt_path), map_location=device, weights_only=True)
        ckpt = torch.load(Path(cfg.ckpt_path), map_location=device)
        ckpt = ckpt['state_dict'] if 'state_dict' in ckpt else ckpt
        # remove 'model.' prefix if present
        ckpt = {k.replace("model.", ""): v for k, v in ckpt.items()}
    except:
        logger.info(f"Loading model from Hugging Face.")
        hf_hub_download(repo_id='bwittmann/vesselFM', filename='meta.yaml') # required to track downloads
        ckpt = torch.load(
            hf_hub_download(repo_id='bwittmann/vesselFM', filename='vesselFM_base.pt'),
            map_location=device, weights_only=True
        )

    model = hydra.utils.instantiate(cfg.model)
    model.load_state_dict(ckpt)
    return model

def get_paths(cfg):
    image_paths = list(Path(cfg.image_path).iterdir())
    if cfg.mask_path:
        mask_paths = []
        mask_dir = Path(cfg.mask_path)
        for p in image_paths:
            # Get base name without .nii.gz or .nii extension
            base_name = p.name.replace('.nii.gz', '').replace('.nii', '')
            # Find matching mask file (could be .nii or .nii.gz)
            mask_candidates = list(mask_dir.glob(f"{base_name}.nii*"))
            assert len(mask_candidates) == 1, f"Expected exactly one mask for {base_name}, found {len(mask_candidates)}"
            mask_paths.append(mask_candidates[0])
    else:
        mask_paths = None
    return image_paths, mask_paths

def resample(image, factor=None, target_shape=None):
    if factor == 1:
        return image
    
    if target_shape:
        _, _, new_d, new_h, new_w = target_shape
    else:
        _, _, d, h, w = image.shape
        new_d, new_h, new_w = int(round(d / factor)), int(round(h / factor)), int(round(w / factor))
    return F.interpolate(image, size=(new_d, new_h, new_w), mode="trilinear", align_corners=False)

@hydra.main(config_path="configs", config_name="inference", version_base="1.3.2")
def main(cfg):
    # seed libraries
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)

    # set device
    logger.info(f"Using device {cfg.device}.")
    device = cfg.device

    # load model and ckpt
    model = load_model(cfg, device)
    model.to(device)
    model.eval()

    # init pre-processing transforms
    transforms = generate_transforms(cfg.transforms_config)

    # i/o
    output_folder = Path(cfg.output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)

    image_paths, mask_paths = get_paths(cfg)
    logger.info(f"Found {len(image_paths)} images in {cfg.image_path}.")

    file_ending = (cfg.image_file_ending if cfg.image_file_ending else image_paths[0].suffix)
    image_reader_writer = determine_reader_writer(file_ending)()
    save_writer = determine_reader_writer(file_ending)()

    # init sliding window inferer
    logger.debug(f"Sliding window patch size: {cfg.patch_size}")
    logger.debug(f"Sliding window batch size: {cfg.batch_size}.")
    logger.debug(f"Sliding window overlap: {cfg.overlap}.")
    inferer = SlidingWindowInfererAdapt(
        roi_size=cfg.patch_size, sw_batch_size=cfg.batch_size, overlap=cfg.overlap, 
        mode=cfg.mode, sigma_scale=cfg.sigma_scale, padding_mode=cfg.padding_mode
    )

    # loop over images
    metrics_dict = {}
    with torch.no_grad():
        for idx, image_path in tqdm(enumerate(image_paths), total=len(image_paths), desc="Processing images."):
            image_data, image_metadata = image_reader_writer.read_images(image_path)
            if cfg.train_orientation:
                image_data, from_train = to_train_orientation(image_data, image_path)
            preds = [] # average over test time augmentations
            for scale in cfg.tta.scales:
                # apply pre-processing transforms
                image = transforms(image_data.astype(np.float32))[None].to(device)
                mask = torch.tensor(image_reader_writer.read_images(mask_paths[idx])[0]).bool() if mask_paths else None
  
                # apply test time augmentation
                if cfg.tta.invert:
                    image = 1 - image if image.mean() > cfg.tta.invert_mean_thresh else image
                    
                if cfg.tta.equalize_hist:
                    image_np = image.cpu().squeeze().numpy()
                    image_equal_hist_np = equalize_hist(image_np, nbins=cfg.tta.hist_bins)
                    image = torch.from_numpy(image_equal_hist_np).to(image.device)[None][None]

                original_shape = image.shape
                image = resample(image, factor=scale)
                logits = inferer(image, model)
                logits = resample(logits, target_shape=original_shape)
                preds.append(logits.cpu().squeeze())

            # merging
            if cfg.merging.max:
                pred = torch.stack(preds).max(dim=0)[0].sigmoid()
            else:
                pred = torch.stack(preds).mean(dim=0).sigmoid()
            pred_thresh = (pred > cfg.merging.threshold).numpy()

            # post-processing
            if cfg.post.apply:
                pred_thresh = remove_small_objects(
                    pred_thresh, min_size=cfg.post.small_objects_min_size, connectivity=cfg.post.small_objects_connectivity
                )

            # back to the stored image's layout, so that saved predictions and metrics match the image and the labels
            if cfg.train_orientation:
                pred_thresh = from_train_orientation(pred_thresh, from_train)
                pred = torch.from_numpy(from_train_orientation(pred.numpy(), from_train))

            # save final pred, with the image's spacing, origin and direction so that it overlays the image in a viewer
            save_writer.write_seg(
                pred_thresh.astype(np.uint8), output_folder / f"{image_path.name.split('.')[0]}_{cfg.file_app}pred.{file_ending}",
                metadata=image_metadata.get("other", image_metadata),
            )
            if cfg.save_probs:  # probability map x 255 as uint8, same grid and header as the prediction
                save_writer.write_seg(
                    np.clip(np.rint(pred.numpy() * 255), 0, 255).astype(np.uint8),
                    output_folder / f"{image_path.name.split('.')[0]}_{cfg.file_app}prob.{file_ending}",
                    metadata=image_metadata.get("other", image_metadata),
                )

            if mask_paths is not None:
                metrics = Evaluator().estimate_metrics(pred, mask, threshold=cfg.merging.threshold, fast = False) # no post-processing
                logger.info(f"Dice of {image_path.name.split('.')[0]}: {metrics['dice'].item()}")
                logger.info(f"clDice of {image_path.name.split('.')[0]}: {metrics['cldice'].item()}")
                metrics_dict[image_path.name.split('.')[0]] = metrics

    if mask_paths is not None:
        mean_metrics = calculate_mean_metrics(list(metrics_dict.values()), round_to=cfg.round_to)
        logger.info(f"Mean metrics: dice {mean_metrics['dice'].item()}, cldice {mean_metrics['cldice'].item()}")
    logger.info("Done.")


if __name__ == "__main__":
    main()