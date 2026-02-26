from pathlib import Path
import glob
import os
import numpy as np
import torch
from skimage.morphology import skeletonize, skeletonize_3d
from skimage.measure import euler_number, label
from sklearn.metrics import confusion_matrix, roc_auc_score, average_precision_score
import SimpleITK as sitk
from torch.utils.data import Dataset


class PretrainEvaluationDataset(Dataset):
    def __init__(self, data_path):
        data_dir = Path(data_path).resolve()
        self.val_data = {
            "IXI022-Guys-0701": [
                torch.tensor(read_nifti(data_dir / "IXI022-Guys-0701-MRA_0000.nii.gz"))[None],
                torch.tensor(read_nifti(data_dir / "IXI022-Guys-0701-Mask.nii.gz"))[None],
            ],
            "IXI033-HH-1259": [
                torch.tensor(read_nifti(data_dir / "IXI033-HH-1259-MRA_0000.nii.gz"))[None],
                torch.tensor(read_nifti(data_dir / "IXI033-HH-1259-Mask.nii.gz"))[None],
            ],
            # Uncomment for IXI-only training evaluation
            # "IXI303-HH-0968": [
            #     torch.tensor(read_nifti(data_dir / "IXI303-IOP-0968-MRA_0000.nii.gz"))[None],
            #     torch.tensor(read_nifti(data_dir / "IXI303-IOP-0968-Mask.nii.gz"))[None],
            # ],
            # "IXI332-HH-1134": [
            #     torch.tensor(read_nifti(data_dir / "IXI332-IOP-1134-MRA_0000.nii.gz"))[None],
            #     torch.tensor(read_nifti(data_dir / "IXI332-IOP-1134-Mask.nii.gz"))[None],
            # ],

            # Uncomment for mixed real-synthetic training evaluation
            "IXI_synth_01": [
                torch.tensor(read_nifti(data_dir / "IXI_synth_01_img.nii.gz"))[None],
                torch.tensor(read_nifti(data_dir / "IXI_synth_01_mask.nii.gz"))[None],
            ],
            "IXI_synth_02": [
                torch.tensor(read_nifti(data_dir / "IXI_synth_02_img.nii.gz"))[None],
                torch.tensor(read_nifti(data_dir / "IXI_synth_02_mask.nii.gz"))[None],
            ],
        }
        self._samples = list(self.val_data.keys())

    def __len__(self):
        return len(self._samples)

    def __getitem__(self, idx):
        name = self._samples[idx]
        image, mask = self.val_data[self._samples[idx]]
        return image, mask, name

class SyntheticValidationDataset(Dataset):
    def __init__(self, data_root):
        """
        Args:
            data_root: Path to folder containing numbered subfolders (1, 2, 3, ...)
                       Each subfolder contains img.npy and mask.npy
        """
        self.data_root = Path(data_root).resolve()
        
        # Find all numbered subdirectories
        subdirs = [d for d in self.data_root.iterdir() if d.is_dir() and d.name.isdigit()]
        # Sort by numeric value
        self.subdirs = sorted(subdirs, key=lambda x: int(x.name))
        
        # Verify each subfolder contains the required files
        for subdir in self.subdirs:
            assert (subdir / "img.npy").exists(), f"Missing img.npy in {subdir}"
            assert (subdir / "mask.npy").exists(), f"Missing mask.npy in {subdir}"
        
        print(f"Loaded {len(self.subdirs)} synthetic validation samples from {self.data_root}")

    def __len__(self):
        return len(self.subdirs)

    def __getitem__(self, idx):
        # Get the subfolder path
        subdir = self.subdirs[idx]
        img_path = subdir / "img.npy"
        mask_path = subdir / "mask.npy"
        
        # Load numpy arrays and convert to tensors
        # VesselFM usually expects a channel dimension at 0
        image = torch.tensor(np.load(img_path)).float()[None]
        mask = torch.tensor(np.load(mask_path)).float()[None]
        
        # Use subfolder name for logging
        name = subdir.name
        
        return image, mask, name

class Evaluator:
    def extract_labels(self, gt_array, pred_array):
        """
        Adapted from https://github.com/CoWBenchmark/TopCoW_Eval_Metrics/blob/master/metric_functions.py#L18.
        """
        labels_gt = np.unique(gt_array)
        labels_pred = np.unique(pred_array)
        labels = list(set().union(labels_gt, labels_pred))
        labels = [int(x) for x in labels]
        return labels

    def betti_number_error(self, gt, pred):
        """
        Adapted from https://github.com/CoWBenchmark/TopCoW_Eval_Metrics/blob/master/metric_functions.py#L250.
        """
        labels = self.extract_labels(gt_array=gt, pred_array=pred)
        labels.remove(0)

        if len(labels) == 0:
            return 0, 0
        assert len(labels) == 1 and 1 in labels, "Invalid binary segmentatio.n"

        gt_betti_numbers = self.betti_number(gt)
        pred_betti_numbers = self.betti_number(pred)
        betti_0_error = abs(pred_betti_numbers[0] - gt_betti_numbers[0])
        betti_1_error = abs(pred_betti_numbers[1] - gt_betti_numbers[1])
        return betti_0_error, betti_1_error

    def betti_number(self, img):
        """
        Adapted from https://github.com/CoWBenchmark/TopCoW_Eval_Metrics/blob/master/metric_functions.py#L186.
        """
        assert img.ndim == 3
        N6 = 1
        N26 = 3

        padded = np.pad(img, pad_width=1)
        assert set(np.unique(padded)).issubset({0, 1})

        _, b0 = label(padded, return_num=True, connectivity=N26)
        euler_char_num = euler_number(padded, connectivity=N26)
        _, b2 = label(1 - padded, return_num=True, connectivity=N6)

        b2 -= 1
        b1 = b0 + b2 - euler_char_num
        return [b0, b1, b2]

    def cl_dice(self, v_p, v_l):
        """
        Adapted from https://github.com/jocpae/clDice/blob/master/cldice_metric/cldice.py.
        """
        def cl_score(v, s):
            return np.sum(v * s) / np.sum(s)

        if len(v_p.shape) == 2:
            tprec = cl_score(v_p, skeletonize(v_l))
            tsens = cl_score(v_l, skeletonize(v_p))
        elif len(v_p.shape) == 3:
            tprec = cl_score(v_p, skeletonize_3d(v_l))
            tsens = cl_score(v_l, skeletonize_3d(v_p))
        else:
            raise ValueError(f"Invalid shape for cl_dice: {v_p.shape}")
        return 2 * tprec * tsens / (tprec + tsens + np.finfo(float).eps)

    def estimate_metrics(self, pred_seg, gt_seg, threshold=0.5, fast=True):
        metrics = {}
        pred_seg_thresh = (pred_seg >= threshold).float().cpu()

        # estimate metrics
        tn, fp, fn, tp = confusion_matrix(
            gt_seg.flatten().cpu().clone().numpy(),
            pred_seg_thresh.flatten().cpu().clone().numpy(),
            labels=[0, 1],
        ).ravel()

        if fast:
            metrics["dice"] = (2 * tp) / (2 * tp + fp + fn)
            return metrics

        # Check if only one class is present in ground truth
        gt_numpy = gt_seg.flatten().cpu().clone().detach().numpy()
        unique_classes = np.unique(gt_numpy)
        
        # Only compute ROC AUC and PR AUC if both classes are present
        if len(unique_classes) > 1:
            roc_auc = roc_auc_score(
                gt_numpy,
                pred_seg.flatten().cpu().clone().detach().numpy(),
            )

            pr_auc = average_precision_score(
                gt_numpy,
                pred_seg.flatten().cpu().clone().detach().numpy(),
            )
        else:
            # For patches with only one class, these metrics are undefined
            # Set to NaN so they can be filtered out during averaging
            roc_auc = np.nan
            pr_auc = np.nan

        cldice = self.cl_dice(
            pred_seg_thresh.squeeze().cpu().clone().detach().byte().numpy(),
            gt_seg.squeeze().cpu().clone().detach().byte().numpy(),
        )

        betti_0_error, betti_1_error = self.betti_number_error(
            gt_seg.squeeze().cpu().clone().detach().int().numpy(),
            pred_seg_thresh.squeeze().cpu().clone().detach().int().numpy(),
        )
        betti_0, betti_1, betti_2 = self.betti_number(
            pred_seg_thresh.squeeze().cpu().clone().detach().int().numpy()
        )

        metrics["recall_tpr_sensitivity"] = tp / (tp + fn)
        metrics["fpr"] = fp / (fp + tn)
        metrics["precision"] = tp / (tp + fp)
        metrics["specificity"] = tn / (tn + fp)
        metrics["jaccard_iou"] = tp / (tp + fp + fn)
        metrics["dice"] = (2 * tp) / (2 * tp + fp + fn)
        metrics["cldice"] = cldice
        metrics["accuracy"] = (tp + tn) / (tn + fp + tp + fn)
        metrics["roc_auc"] = roc_auc
        metrics["pr_auc_ap"] = pr_auc
        metrics["betti_0_error"] = betti_0_error
        metrics["betti_1_error"] = betti_1_error
        metrics["betti_0"] = betti_0
        metrics["betti_1"] = betti_1
        metrics["betti_2"] = betti_2
        return metrics


def read_nifti(path: str):
    return sitk.GetArrayFromImage(sitk.ReadImage(path))

def calculate_mean_metrics(results, round_to=2):
    mean = {}
    for k in results[0].keys():
        numbers = [r[k] for r in results]
        numbers = [n for n in numbers if np.isnan(n) == False]
        mean[k] = np.mean(numbers)

        if "dice" in k:
            mean[k] = mean[k] * 100
        mean[k] = np.round(mean[k], round_to)
    return mean

def calculate_statistics(results, round_to=4):
    """
    Calculate comprehensive statistics for all metrics.
    
    Parameters:
    -----------
    results : list of dict
        List of metric dictionaries from each sample
    round_to : int
        Number of decimal places to round to
        
    Returns:
    --------
    dict : Dictionary with statistics for each metric
        Each entry contains: mean, std, ci_lower, ci_upper, count
    """
    from scipy import stats
    
    statistics = {}
    
    for k in results[0].keys():
        # Collect all valid (non-NaN) values
        numbers = [r[k] for r in results]
        numbers = [n for n in numbers if not np.isnan(n)]
        
        if len(numbers) == 0:
            continue
            
        numbers = np.array(numbers)
        
        # Calculate mean and std
        mean_val = np.mean(numbers)
        std_val = np.std(numbers, ddof=1) if len(numbers) > 1 else 0.0
        
        # Calculate 95% confidence interval
        if len(numbers) > 1:
            ci = stats.t.interval(
                confidence=0.95,
                df=len(numbers) - 1,
                loc=mean_val,
                scale=stats.sem(numbers)
            )
            ci_lower, ci_upper = ci
        else:
            ci_lower = ci_upper = mean_val
        
        statistics[k] = {
            'mean': np.round(mean_val, round_to),
            'std': np.round(std_val, round_to),
            'ci_lower': np.round(ci_lower, round_to),
            'ci_upper': np.round(ci_upper, round_to),
            'count': len(numbers)
        }
    
    return statistics
