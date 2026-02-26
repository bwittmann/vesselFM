import logging
from typing import Tuple, List, Dict, Any
from pathlib import Path
import random

import numpy as np
from omegaconf import OmegaConf
import torch
from torch.utils.data import Dataset
from monai.transforms import (
    LoadImaged,
    Compose,
    Lambda,
    EnsureChannelFirstd,
    Orientationd,
    EnsureTyped,
    ScaleIntensityd,
    RandCropByPosNegLabeld,
    RandFlipd,
    RandRotated,
    Rand3DElasticd,
    RandZoomd,
)
from monai.data import CacheDataset

from anatomical_vessel_dr.vesselfm.seg.utils.io import determine_reader_writer
from anatomical_vessel_dr.vesselfm.seg.utils.data import generate_transforms
from anatomical_vessel_dr.vesselfm.seg.transforms_synthseg import SynthSegd
from anatomical_vessel_dr.vesselfm.seg.transforms_vessel_overlay import RandVesselOverlayd


# Configure logging if not already configured
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def build_synthseg_transforms(
    synth_params: Dict[str, Any],
    patch_size: tuple = None,
    device: torch.device = None,
    mode: str = "train",
    weighted_crop: Dict[str, Any] = None,
    vessel_overlay: Dict[str, Any] = None,
) -> Compose:
    """
    Build MONAI Compose transform pipeline for SynthSeg following official pattern.
    
    Args:
        synth_params: Parameters for cc.SynthFromLabelTransform
        patch_size: Patch size for extraction (used for both weighted_crop and SynthSeg)
        device: Device to place tensors on (e.g., torch.device("cuda:0"))
        mode: "train" or "val" (affects augmentation)
        weighted_crop: Configuration for weighted cropping with keys:
            - enabled (bool): Whether to use weighted cropping
            - pos_ratio (float): Ratio of vessel-centered crops (default: 0.8)
            - neg_ratio (float): Ratio of background crops (default: 0.2)
            - vessel_label (int): Label value for vessels (default: 1)
        vessel_overlay: Configuration for vessel overlay augmentation with keys:
            - enabled (bool): Whether to use vessel overlay (requires weighted_crop.enabled=True)
            - vessel_maps_dir (str): Directory containing vessel-only label maps
            - prob (float): Probability of applying overlay (default: 0.5)
            - flip_prob (float): Probability of each flip augmentation (default: 0.5)
            - rotation_prob (float): Probability of rotation (default: 0.5)
            - vessel_label (int): Label value for vessels (default: 1)
            - gated_labels (list): Label values where vessels should NOT be overlayed (default: [0, 11, 12, 13, 14])
        
    Returns:
        Compose transform pipeline
    """
    synth_params = OmegaConf.to_container(synth_params, resolve=True)
    
    # Load numpy config files from paths
    if 'synth_labels_path' in synth_params:
        synth_labels = np.load(synth_params.pop('synth_labels_path'), allow_pickle=True)
        synth_params['synth_labels'] = tuple(tuple(group) for group in synth_labels)
    
    if 'synth_labels_maybe_path' in synth_params:
        synth_labels_maybe = np.load(synth_params.pop('synth_labels_maybe_path'), allow_pickle=True).item()
        synth_params['synth_labels_maybe'] = synth_labels_maybe
    
    if 'target_labels_path' in synth_params:
        target_labels = np.load(synth_params.pop('target_labels_path'), allow_pickle=True)
        synth_params['target_labels'] = tuple(target_labels)
    

    transforms_list = [
        # Load NIfTI label maps
        LoadImaged(keys=["label"]),
        # Ensure channel-first format
        EnsureChannelFirstd(keys=["label"]),
        # Standardize orientation
        Orientationd(keys=["label"], axcodes="RAS"),
    ]
    
    # Add weighted cropping if enabled
    if weighted_crop and weighted_crop.get('enabled', False):
        if patch_size is None:
            raise ValueError("patch_size must be specified when weighted_crop is enabled")
        
        vessel_label = weighted_crop.get('vessel_label', 1)
        pos_ratio = weighted_crop.get('pos_ratio', 0.8)
        neg_ratio = weighted_crop.get('neg_ratio', 0.2)
        
        logger.info(
            f"Using weighted cropping: crop_size={patch_size}, "
            f"pos={pos_ratio}, neg={neg_ratio}, vessel_label={vessel_label}"
        )
        
        transforms_list.extend([
            # Create binary vessel mask for weighted sampling
            Lambda(func=lambda d: {
                **d,
                "vessel_mask": (d["label"] == vessel_label).to(torch.uint8),
            }),
            # Weighted random crop using vessel mask
            RandCropByPosNegLabeld(
                keys=["label"],
                label_key="vessel_mask",
                spatial_size=patch_size,
                pos=pos_ratio,
                neg=neg_ratio,
            ),
            # Remove temporary vessel_mask key
            Lambda(func=lambda d: {k: v for k, v in d.items() if k != "vessel_mask"}),
        ])
        
        # Add vessel overlay augmentation if enabled (requires weighted_crop)
        if vessel_overlay and vessel_overlay.get('enabled', False):
            overlay_vessel_label = vessel_overlay.get('vessel_label', 1)
            overlay_prob = vessel_overlay.get('prob', 0.5)
            flip_prob = vessel_overlay.get('flip_prob', 0.5)
            rotation_prob = vessel_overlay.get('rotation_prob', 0.5)
            gated_labels = vessel_overlay.get('gated_labels', None)
            vessel_maps_dir = vessel_overlay.get('vessel_maps_dir')
            
            if vessel_maps_dir is None:
                raise ValueError("vessel_overlay.vessel_maps_dir must be specified when vessel_overlay is enabled")
            
            logger.info(
                f"Using vessel overlay augmentation: "
                f"vessel_maps_dir={vessel_maps_dir}, "
                f"prob={overlay_prob}, flip_prob={flip_prob}, rotation_prob={rotation_prob}, "
                f"gated_labels={gated_labels if gated_labels is not None else [0, 11, 12, 13, 14]}"
            )
            
            transforms_list.append(
                RandVesselOverlayd(
                    keys=["label"],
                    vessel_maps_dir=vessel_maps_dir,
                    patch_size=patch_size,
                    vessel_label=overlay_vessel_label,
                    prob=overlay_prob,
                    flip_prob=flip_prob,
                    rotation_prob=rotation_prob,
                    gated_labels=gated_labels,
                    device=device,
                )
            )
        
        # Don't use patch extraction in SynthSeg since we already cropped
        actual_patch_size = None
    else:
        # Use original patch extraction in SynthSeg
        actual_patch_size = patch_size
    
    transforms_list.extend([
        # Convert to uint8 and move to device for GPU-accelerated synthesis
        EnsureTyped(
            keys=["label"],
            dtype=torch.uint8,
            device=device,
        ),
        # DEBUG: Check label before synthesis
        # Lambda(func=lambda d: debug_check(d, "After loading label")),
        # SynthSeg synthesis (creates "image" key)
        SynthSegd(
            key_image="image",
            key_label="label",
            # patch_size=actual_patch_size, TODO remove
            params=synth_params,
        ),
        # DEBUG: Check after synthesis
        # Lambda(func=lambda d: debug_check(d, "After SynthSegd")),
        # Normalize synthesized image intensities
        ScaleIntensityd(keys=["image"]),
        # DEBUG: Check after scaling
        # Lambda(func=lambda d: debug_check(d, "After ScaleIntensityd")),
        # Binarize label to vessel mask
        Lambda(func=lambda d: {
            "image": d["image"],
            "mask": (d["label"] > 0).float(),
        }),
        # DEBUG Data validation to catch NaN/Inf before training
        # Lambda(func=lambda d: validate_sample(d)), 
    ])
    
    return Compose(transforms_list)


# def validate_sample(data_dict): #DEBUG TODO REMOVE
#     """Validate synthetic samples to prevent NaN/Inf in training"""
#     image = data_dict["image"]
#     mask = data_dict["mask"]
    
#     # Check for NaN/Inf
#     if torch.isnan(image).any() or torch.isinf(image).any():
#         raise ValueError(f"Invalid image: contains NaN or Inf")
    
#     if torch.isnan(mask).any() or torch.isinf(mask).any():
#         raise ValueError(f"Invalid mask: contains NaN or Inf")
    
#     # Check value ranges
#     if image.min() < -10 or image.max() > 10:
#         logger.warning(f"Image values outside expected range: [{image.min():.3f}, {image.max():.3f}]")
    
#     # Check mask is binary
#     unique_mask = torch.unique(mask)
#     if not torch.all((unique_mask == 0) | (unique_mask == 1)):
#         raise ValueError(f"Mask not binary: {unique_mask.tolist()}")
    
#     # Check for empty masks (all background)
#     vessel_ratio = mask.mean().item()
#     if vessel_ratio == 0:
#         logger.warning(f"Empty mask detected (no vessels)")
    
#     return data_dict


# def debug_check(data_dict, stage): #DEBUG TODO REMOVE
#     """Debug helper to trace where NaN appears"""
#     for key in data_dict.keys():
#         tensor = data_dict[key]
#         if isinstance(tensor, torch.Tensor):
#             has_nan = torch.isnan(tensor).any().item()
#             has_inf = torch.isinf(tensor).any().item()
#             print(f"[{stage}] {key}: shape={tensor.shape}, "
#                   f"range=[{tensor.min():.3f}, {tensor.max():.3f}], "
#                   f"NaN={has_nan}, Inf={has_inf}")
#             if has_nan or has_inf:
#                 raise ValueError(f"NaN/Inf detected at {stage} in {key}")
#     return data_dict


def prepare_synthseg_data(label_dir: Path, n_seed_maps: int = None) -> List[Dict[str, str]]:
    """
    Prepare SynthSeg data in MONAI dictionary format.
    
    Args:
        label_dir: Directory containing .nii or .nii.gz label maps
        n_seed_maps: Number of seed maps to randomly sample. If None, use all available maps.
        
    Returns:
        List of dictionaries with "label" key pointing to file paths
    """
    label_paths = sorted(list(label_dir.glob("*.nii.gz")) + list(label_dir.glob("*.nii")))
    
    if len(label_paths) == 0:
        raise ValueError(f"No .nii or .nii.gz files found in {label_dir}")
    
    logger.info(f"Found {len(label_paths)} label maps in {label_dir}")
    
    # Randomly sample n_seed_maps if specified
    if n_seed_maps is not None:
        if n_seed_maps > len(label_paths):
            logger.warning(
                f"Requested {n_seed_maps} seed maps but only {len(label_paths)} available. "
                f"Using all {len(label_paths)} maps."
            )
        else:
            label_paths = random.sample(label_paths, n_seed_maps)
            logger.info(f"Randomly sampled {n_seed_maps} seed maps from {len(label_paths)} available")
    
    # Convert to MONAI dictionary format
    data = [{"label": str(path)} for path in label_paths]
    
    return data


def prepare_real_ixi_data(data_dir: Path) -> List[Dict[str, str]]:
    """
    Prepare real IXI data in MONAI dictionary format.
    
    Args:
        data_dir: Directory containing paired image and label files
                 (e.g., IXI001_image.nii.gz and IXI001_label.nii.gz)
                 Note: Label files should be binary vessel masks (0=background, 1=vessel)
        
    Returns:
        List of dictionaries with "image" and "label" keys pointing to file paths
    """
    # Find all image files
    image_paths = sorted(list(data_dir.glob("*-MRA.nii.gz")) + list(data_dir.glob("*-MRA.nii")))
    
    if len(image_paths) == 0:
        raise ValueError(f"No *_MRA.nii or *_MRA.nii.gz files found in {data_dir}")
    
    # Match with corresponding label files
    data = []
    for img_path in image_paths:
        # Construct label path by replacing '_image' with '_label'
        label_path = Path(str(img_path).replace('MRA', 'Mask'))
        
        if not label_path.exists():
            logger.warning(f"Label file not found for {img_path.name}, skipping")
            continue
        
        data.append({
            "image": str(img_path),
            "label": str(label_path)
        })
    
    if len(data) == 0:
        raise ValueError(f"No valid image-label pairs found in {data_dir}")
    
    logger.info(f"Found {len(data)} image-label pairs in {data_dir}")
    
    return data


def build_real_ixi_transforms(
    patch_size: tuple,
    weighted_crop: Dict[str, Any],
    augmentation_config: Dict[str, Any],
    mode: str = "train",
) -> Compose:
    """
    Build MONAI Compose transform pipeline for real IXI data.
    
    Note: IXI label files are already binary vessel masks (0=background, 1=vessel).
    
    Args:
        patch_size: Patch size for extraction [128, 128, 128]
        weighted_crop: Configuration for weighted cropping with keys:
            - enabled (bool): Whether to use weighted cropping
            - pos_ratio (float): Ratio of vessel-centered crops (default: 0.8)
            - neg_ratio (float): Ratio of background crops (default: 0.2)
            - vessel_label (int): Label value for vessels (default: 1, already binary mask)
        augmentation_config: Parameters for augmentation with keys:
            - flip_prob (float): Probability of flipping (default: 0.5)
            - rotate_prob (float): Probability of rotation (default: 0.5)
            - rotate_range (float): Rotation range in radians (default: 0.175 ≈ 10°)
            - elastic_prob (float): Probability of elastic deformation (default: 0.5)
            - elastic_sigma (list): Sigma range for elastic [10, 20]
            - elastic_magnitude (list): Magnitude range for elastic [100, 500]
            - zoom_prob (float): Probability of zooming (default: 0.5)
            - zoom_range (list): Zoom factor range [0.9, 1.3]
        mode: "train" or "val" (affects augmentation)
        
    Returns:
        Compose transform pipeline
    """
    transforms_list = [
        # Load NIfTI volumes
        LoadImaged(keys=["image", "label"]),
        # Ensure channel-first format
        EnsureChannelFirstd(keys=["image", "label"]),
        # Standardize orientation
        Orientationd(keys=["image", "label"], axcodes="RAS"),
    ]
    
    # Add weighted cropping if enabled
    # Note: Labels are already binary vessel masks (0/1), so vessel_label should be 1
    if weighted_crop and weighted_crop.get('enabled', False):
        vessel_label = weighted_crop.get('vessel_label', 1)
        pos_ratio = weighted_crop.get('pos_ratio', 0.8)
        neg_ratio = weighted_crop.get('neg_ratio', 0.2)
        
        logger.info(
            f"Using weighted cropping for real IXI: crop_size={patch_size}, "
            f"pos={pos_ratio}, neg={neg_ratio}, vessel_label={vessel_label}"
        )
        
        transforms_list.append(
            # Weighted random crop using label as binary mask (already 0/1)
            RandCropByPosNegLabeld(
                keys=["image", "label"],
                label_key="label",  # Label is already binary vessel mask
                spatial_size=patch_size,
                pos=pos_ratio,
                neg=neg_ratio,
            )
        )
    else:
        logger.warning("Weighted cropping not enabled for real IXI dataset")
    
    # Normalize image intensities
    transforms_list.append(
        ScaleIntensityd(keys=["image"], minv=0, maxv=1)
    )
    
    # Add augmentation for training mode
    if mode == "train" and augmentation_config:
        flip_prob = augmentation_config.get('flip_prob', 0.5)
        rotate_prob = augmentation_config.get('rotate_prob', 0.5)
        rotate_range = augmentation_config.get('rotate_range', 0.175)  # ~10 degrees
        elastic_prob = augmentation_config.get('elastic_prob', 0.5)
        elastic_sigma = augmentation_config.get('elastic_sigma', [10, 20])
        elastic_magnitude = augmentation_config.get('elastic_magnitude', [100, 500])
        zoom_prob = augmentation_config.get('zoom_prob', 0.5)
        zoom_range = augmentation_config.get('zoom_range', [0.9, 1.3])
        
        logger.info(
            f"Adding augmentation: flip_prob={flip_prob}, rotate_prob={rotate_prob}, "
            f"elastic_prob={elastic_prob}, zoom_prob={zoom_prob}"
        )
        
        transforms_list.extend([
            # Random flipping along all axes
            RandFlipd(
                keys=["image", "label"],
                prob=flip_prob,
                spatial_axis=0,
            ),
            RandFlipd(
                keys=["image", "label"],
                prob=flip_prob,
                spatial_axis=1,
            ),
            RandFlipd(
                keys=["image", "label"],
                prob=flip_prob,
                spatial_axis=2,
            ),
            # Random rotation (±10 degrees)
            RandRotated(
                keys=["image", "label"],
                range_x=(-rotate_range, rotate_range),
                range_y=(-rotate_range, rotate_range),
                range_z=(-rotate_range, rotate_range),
                prob=rotate_prob,
                keep_size=True,
                mode=["bilinear", "nearest"],
                padding_mode="reflect",
            ),
            # Random elastic deformation
            Rand3DElasticd(
                keys=["image", "label"],
                sigma_range=tuple(elastic_sigma),
                magnitude_range=tuple(elastic_magnitude),
                prob=elastic_prob,
                mode=["bilinear", "nearest"],
                padding_mode="reflect",
            ),
            # Random zoom
            RandZoomd(
                keys=["image", "label"],
                min_zoom=zoom_range[0],
                max_zoom=zoom_range[1],
                prob=zoom_prob,
                mode=["trilinear", "nearest"],
                padding_mode="edge",
            ),
        ])
    
    # Final processing
    transforms_list.extend([
        # Ensure proper types
        EnsureTyped(keys=["image", "label"]),
        # Rename label to mask (already binary vessel mask, no binarization needed)
        Lambda(func=lambda d: {
            "image": d["image"],
            "mask": d["label"].float(),
        }),
    ])
    
    return Compose(transforms_list)


class DictToTupleWrapper:
    """
    Wrapper to convert MONAI dictionary output to (image, mask) tuple.
    Ensures compatibility with existing training code that expects tuples.
    """
    def __init__(self, dataset):
        self.dataset = dataset
        
    def __len__(self):
        return len(self.dataset)
        
    def __getitem__(self, idx):
        data_dict = self.dataset[idx]
        if isinstance(data_dict, list):
            data_dict = data_dict[0]  # Unwrap list if CacheDataset returns a list of dicts
        # Convert dict to tuple: (image, mask)
        return data_dict["image"], data_dict["mask"]


class UnionDataset(Dataset):
    """
    Dataset that accumulates all given datasets.
    Supports both file-based datasets and SynthSeg generative datasets.
    
    For Anatomical-DR datasets (type='anatomical_vessel_dr'), uses MONAI's CacheDataset with
    Compose transforms following the official synthseg-monai pattern.
    """
    def __init__(self, dataset_configs, mode, finetune=False):
        super().__init__()
        # init datasets
        self.finetune = finetune
        self.datasets, probs = [], []
        self.len = 0
        self.has_anatomical_vessel_dr = False 
        
        for name, dataset_config in dataset_configs.items():
            dataset_type = dataset_config.get('type', 'file_based')
            
            if dataset_type == 'anatomical_vessel_dr':
                self.has_anatomical_vessel_dr = True
                
                # Prepare data in MONAI dict format
                label_dir = Path(dataset_config.path)
                n_seed_maps = dataset_config.get('n_seed_maps', None)
                data = prepare_synthseg_data(label_dir, n_seed_maps=n_seed_maps)
                
                # Get configuration
                patch_size = dataset_config.get('patch_size', None)
                if patch_size is not None:
                    patch_size = tuple(patch_size)
                synth_params = dataset_config.get('synth_params', {})
                device_str = dataset_config.get('device', 'cpu')
                device = torch.device(device_str)
                cache_rate = dataset_config.get('cache_rate', 1.0)
                weighted_crop = dataset_config.get('weighted_crop', None)
                vessel_overlay = dataset_config.get('vessel_overlay', None)
                
                # Validate vessel_overlay requires weighted_crop
                if vessel_overlay and vessel_overlay.get('enabled', False):
                    if not (weighted_crop and weighted_crop.get('enabled', False)):
                        raise ValueError(
                            "vessel_overlay requires weighted_crop to be enabled. "
                            "Set weighted_crop.enabled=True to use vessel overlay augmentation."
                        )
                
                # Build transform pipeline
                transforms = build_synthseg_transforms(
                    synth_params=synth_params,
                    patch_size=patch_size,
                    device=device,
                    mode=mode,
                    weighted_crop=weighted_crop,
                    vessel_overlay=vessel_overlay,
                )
                
                # Create MONAI CacheDataset (caches label maps, regenerates synthesis)
                cache_dataset = CacheDataset(
                    data=data,
                    transform=transforms,
                    cache_rate=cache_rate,
                )
                
                # Wrap to convert dict output to tuple for compatibility
                wrapped_dataset = DictToTupleWrapper(cache_dataset)
                
                # Virtual dataset size (for epoch definition)
                dataset_size = dataset_config.get('dataset_size', len(data))
                
                self.len += dataset_size
                self.datasets.append(
                    {
                        "name": name,
                        "type": "anatomical_vessel_dr",
                        "dataset": wrapped_dataset,
                        "dataset_size": dataset_size,
                        "num_label_maps": len(data),
                        "sample_prop": dataset_config.sample_prop,
                    }
                )
                probs.append(dataset_config.sample_prop)
                logger.info(
                    f"Added Anatomical vessel DR dataset '{name}': "
                    f"{len(data)} label maps, "
                    f"{dataset_size} virtual samples, "
                    f"cache_rate={cache_rate}, "
                    f"device={device}"
                )
            
            elif dataset_type == 'real_ixi':
                # Real IXI dataset using MONAI CacheDataset + weighted sampling + augmentation
                
                # Prepare data in MONAI dict format (image-label pairs)
                data_dir = Path(dataset_config.path)
                data = prepare_real_ixi_data(data_dir)
                
                # Get configuration
                patch_size = dataset_config.get('patch_size', None)
                if patch_size is not None:
                    patch_size = tuple(patch_size)
                cache_rate = dataset_config.get('cache_rate', 1.0)
                weighted_crop = dataset_config.get('weighted_crop', None)
                augmentation_config = dataset_config.get('augmentation', None)
                
                # Build transform pipeline
                transforms = build_real_ixi_transforms(
                    patch_size=patch_size,
                    weighted_crop=weighted_crop,
                    augmentation_config=augmentation_config,
                    mode=mode,
                )
                
                # Create MONAI CacheDataset (caches full volumes, extracts patches online)
                cache_dataset = CacheDataset(
                    data=data,
                    transform=transforms,
                    cache_rate=cache_rate,
                )
                
                # Wrap to convert dict output to tuple for compatibility
                wrapped_dataset = DictToTupleWrapper(cache_dataset)
                
                # Virtual dataset size (for epoch definition)
                dataset_size = dataset_config.get('dataset_size', len(data))
                
                self.len += dataset_size
                self.datasets.append(
                    {
                        "name": name,
                        "type": "real_ixi",
                        "dataset": wrapped_dataset,
                        "dataset_size": dataset_size,
                        "num_volumes": len(data),
                        "sample_prop": dataset_config.sample_prop,
                    }
                )
                probs.append(dataset_config.sample_prop)
                logger.info(
                    f"Added Real IXI dataset '{name}': "
                    f"{len(data)} volumes, "
                    f"{dataset_size} virtual samples, "
                    f"cache_rate={cache_rate}"
                )
                
            else:
                # File-based dataset (original behavior - UNCHANGED for compatibility)
                data_dir = Path(dataset_config.path) / mode if finetune else Path(dataset_config.path)
                paths = sorted(list(data_dir.iterdir())) # ensures that we use same 1-shot sample

                self.len += len(paths)
                self.datasets.append(
                    {
                        "name": name,
                        "type": "file_based",
                        "paths": paths,
                        "reader": determine_reader_writer(dataset_config.file_format)(),
                        "transforms": generate_transforms(dataset_config.transforms[mode]),
                        "sample_prop": dataset_config.sample_prop,
                        "filter_dataset_IDs": dataset_config.filter_dataset_IDs
                    }
                )
                probs.append(dataset_config.sample_prop)
                logger.info(f"Added file-based dataset '{name}' with {len(paths)} samples")

        # ensure that probs sum up to 1
        probs = torch.tensor(probs)
        self.probs = probs / probs.sum()
        
    def __len__(self):
        return self.len

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        # sample dataset
        dataset_id = torch.multinomial(self.probs, 1).item()
        dataset = self.datasets[dataset_id]

        # Handle different dataset types
        if dataset["type"] == "anatomical_vessel_dr":
            # Anatomical vessel DR dataset: randomly sample from label maps
            # Note: CacheDataset returns same synthesis for same idx, so we randomize
            sample_idx = torch.randint(0, dataset["num_label_maps"], (1,)).item()
            return dataset["dataset"][sample_idx]
        
        elif dataset["type"] == "real_ixi":
            # Real IXI dataset: randomly sample from cached volumes
            # Note: Random cropping and augmentation in transforms ensure diversity
            sample_idx = torch.randint(0, dataset["num_volumes"], (1,)).item()
            return dataset["dataset"][sample_idx]
        
        else:
            # File-based dataset (original behavior)
            # sample data sample
            while True:
                data_idx = idx if self.finetune else torch.randint(0, len(dataset["paths"]), (1,)).item()
                sample_id =  dataset["paths"][data_idx]

                img_path = [path for path in sample_id.iterdir() if 'img' in path.name][0]
                mask_path = [path for path in sample_id.iterdir() if 'mask' in path.name][0]

                if dataset['filter_dataset_IDs'] is not None:
                    if int(img_path.stem.split("_")[-1]) in dataset['filter_dataset_IDs']:
                        continue

                img = dataset['reader'].read_images(str(img_path))[0].astype(np.float32)
                mask = dataset['reader'].read_images(str(mask_path))[0].astype(bool)

                transformed = dataset['transforms']({'Image': img, 'Mask': mask})
                return transformed['Image'], transformed['Mask'] > 0
