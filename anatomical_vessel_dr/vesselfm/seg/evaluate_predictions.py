"""
Evaluate vessel segmentation predictions.

This script computes Dice and clDice scores between pre-produced predictions
and ground truth masks without performing inference.
"""

import argparse
import json
import logging
import re
from pathlib import Path
import numpy as np
import torch
from tqdm import tqdm

from anatomical_vessel_dr.vesselfm.seg.utils.io import determine_reader_writer
from anatomical_vessel_dr.vesselfm.seg.utils.evaluation import Evaluator, calculate_mean_metrics, calculate_statistics


logging.basicConfig(level=logging.INFO, format='%(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def evaluate_predictions(pred_dir, mask_dir, output_file=None, pred_pattern="*_pred.nii.gz", 
                        mask_pattern="*.nii.gz", threshold=0.5, round_to=4):
    """
    Evaluate predictions against ground truth masks.
    
    Parameters:
    -----------
    pred_dir : str
        Directory containing prediction files
    mask_dir : str
        Directory containing ground truth mask files
    output_file : str, optional
        Path to save detailed statistics (default: None, saves to pred_dir/evaluation_results.txt)
    pred_pattern : str
        Glob pattern for prediction files (default: *_pred.nii.gz)
    mask_pattern : str
        Glob pattern for mask files (default: *.nii.gz)
    threshold : float
        Threshold for binarizing predictions if they are probabilistic (default: 0.5)
    round_to : int
        Number of decimal places to round metrics (default: 4)
    """
    pred_path = Path(pred_dir)
    mask_path = Path(mask_dir)
    
    # Find all prediction files
    pred_files = sorted(pred_path.glob(pred_pattern))
    
    if len(pred_files) == 0:
        raise ValueError(f"No prediction files found in {pred_dir} matching {pred_pattern}")
    
    logger.info("=" * 70)
    logger.info("Vessel Segmentation Evaluation")
    logger.info("=" * 70)
    logger.info(f"Prediction directory: {pred_dir}")
    logger.info(f"Mask directory: {mask_dir}")
    logger.info(f"Found {len(pred_files)} prediction files")
    logger.info(f"Threshold: {threshold}")
    logger.info("-" * 70)
    
    # Initialize reader
    file_ending = pred_files[0].suffix.lstrip('.') if pred_files[0].suffix != '.gz' else 'nii.gz'
    reader = determine_reader_writer(file_ending)()
    
    # Evaluate each prediction
    metrics_dict = {}
    evaluator = Evaluator()
    missing_masks = []
    
    for pred_file in tqdm(pred_files, desc="Evaluating predictions"):
        # Find corresponding mask file
        # Remove the _pred (binary) or _prob (save_probs) suffix from filename to match with mask
        base_name = re.sub(r"_(pred|prob)$", "", pred_file.name.replace('.nii.gz', '').replace('.nii', ''))
        
        # Try to find matching mask
        mask_candidates = list(mask_path.glob(f"{base_name}.nii*"))
        
        if len(mask_candidates) == 0:
            logger.warning(f"No mask found for {pred_file.name} (expected {base_name}.nii*)")
            missing_masks.append(pred_file.name)
            continue
        
        if len(mask_candidates) > 1:
            logger.warning(f"Multiple masks found for {base_name}, using first: {mask_candidates[0].name}")
        
        mask_file = mask_candidates[0]
        
        # Load prediction and mask
        pred_data = reader.read_images(pred_file)[0]
        mask_data = reader.read_images(mask_file)[0]
        
        # Convert to torch tensors
        pred_tensor = torch.from_numpy(pred_data.astype(np.float32))
        mask_tensor = torch.from_numpy(mask_data.astype(bool))
        
        # Ensure prediction is in [0, 1] range for probabilistic outputs
        if pred_tensor.max() > 1.0:
            pred_tensor = pred_tensor / 255.0  # Assuming uint8 format
        
        # Calculate metrics
        metrics = evaluator.estimate_metrics(pred_tensor, mask_tensor, threshold=threshold, fast = False)
        
        # Store results
        metrics_dict[base_name] = metrics
        
        logger.info(f"{base_name}: Dice={metrics['dice']:.{round_to}f}, "
                   f"clDice={metrics['cldice']:.{round_to}f}")
    
    # Calculate statistics
    if metrics_dict:
        stats = calculate_statistics(list(metrics_dict.values()), round_to=round_to)
        
        # Print only Dice and clDice to stdout
        logger.info("-" * 70)
        logger.info("Summary Statistics:")
        logger.info(f"  Successfully evaluated: {len(metrics_dict)} cases")
        logger.info("")
        
        # Dice statistics
        if 'dice' in stats:
            d = stats['dice']
            logger.info(f"  Dice Score:")
            logger.info(f"    Mean ± Std:  {d['mean']:.{round_to}f} ± {d['std']:.{round_to}f}")
            logger.info(f"    95% CI:      [{d['ci_lower']:.{round_to}f}, {d['ci_upper']:.{round_to}f}]")
        
        # clDice statistics
        if 'cldice' in stats:
            cl = stats['cldice']
            logger.info(f"  clDice Score:")
            logger.info(f"    Mean ± Std:  {cl['mean']:.{round_to}f} ± {cl['std']:.{round_to}f}")
            logger.info(f"    95% CI:      [{cl['ci_lower']:.{round_to}f}, {cl['ci_upper']:.{round_to}f}]")
        
        # Determine output file path
        if output_file is None:
            results_file = pred_path / "evaluation_results.json"
        else:
            results_file = Path(output_file)
            results_file.parent.mkdir(parents=True, exist_ok=True)
        
        # Convert metrics_dict values to serializable format
        serializable_metrics = {}
        for case_name, metrics in metrics_dict.items():
            serializable_metrics[case_name] = {
                k: float(v) if not np.isnan(v) else None 
                for k, v in metrics.items()
            }
        
        # Prepare output data
        output_data = {
            "metadata": {
                "prediction_directory": str(pred_dir),
                "mask_directory": str(mask_dir),
                "threshold": threshold,
                "num_cases": len(metrics_dict),
                "round_to": round_to
            },
            "individual_results": serializable_metrics,
            "summary_statistics": stats
        }
        
        # Save to JSON
        with open(results_file, 'w') as f:
            json.dump(output_data, f, indent=2)
        
        logger.info(f"\nDetailed results for all metrics saved to: {results_file}")
    
    if missing_masks:
        logger.warning(f"\nWarning: {len(missing_masks)} prediction(s) missing corresponding masks:")
        for name in missing_masks[:10]:
            logger.warning(f"  - {name}")
        if len(missing_masks) > 10:
            logger.warning(f"  ... and {len(missing_masks) - 10} more")
    
    logger.info("=" * 70)


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate vessel segmentation predictions against ground truth",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example:
  python evaluate_predictions.py \\
    --pred-dir ./outputs/predictions \\
    --mask-dir ./data/ground_truth \\
    --pred-pattern "*_pred.nii.gz" \\
    --output-file ./results/metrics.json \\
    --threshold 0.5

Notes:
  - Predictions and masks are matched by filename (removing the '_pred' or '_prob' suffix)
  - Probability maps saved with save_probs=true (0-255) are rescaled to [0, 1]; use
    --pred-pattern "*_prob.nii.gz" and --threshold to score them at another threshold
  - Results are saved in JSON format for easy parsing
        """
    )
    
    parser.add_argument(
        "--pred-dir",
        type=str,
        required=True,
        help="Directory containing prediction files"
    )
    parser.add_argument(
        "--mask-dir",
        type=str,
        required=True,
        help="Directory containing ground truth mask files"
    )
    parser.add_argument(
        "--output-file",
        type=str,
        default=None,
        help="Path to save detailed statistics in JSON format (default: <pred-dir>/evaluation_results.json)"
    )
    parser.add_argument(
        "--pred-pattern",
        type=str,
        default="*_pred.nii.gz",
        help="Glob pattern for prediction files (default: *_pred.nii.gz)"
    )
    parser.add_argument(
        "--mask-pattern",
        type=str,
        default="*.nii.gz",
        help="Glob pattern for mask files (default: *.nii.gz)"
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Threshold for binarizing predictions (default: 0.5)"
    )
    parser.add_argument(
        "--round-to",
        type=int,
        default=4,
        help="Number of decimal places for metrics (default: 4)"
    )
    
    args = parser.parse_args()
    
    evaluate_predictions(
        pred_dir=args.pred_dir,
        mask_dir=args.mask_dir,
        output_file=args.output_file,
        pred_pattern=args.pred_pattern,
        mask_pattern=args.mask_pattern,
        threshold=args.threshold,
        round_to=args.round_to
    )


if __name__ == "__main__":
    main()
