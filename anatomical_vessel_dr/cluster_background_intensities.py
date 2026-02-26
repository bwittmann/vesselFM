"""
Perform unsupervised intensity clustering on background voxels.

This script takes a medical image scan and its segmentation mask, then performs
intensity-based clustering on all voxels labeled as background (label=0) in the mask.
Uses Gaussian Mixture Models (GMM) with Expectation-Maximization algorithm.
"""

import os
# Fix OpenBLAS threading issues - MUST be set before importing numpy/sklearn
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['NUMEXPR_NUM_THREADS'] = '1'

import argparse
import numpy as np
import nibabel as nib
from pathlib import Path
from sklearn.mixture import GaussianMixture
import time


def load_nifti(file_path):
    """
    Load a NIfTI file and return data and affine.
    
    Parameters:
    -----------
    file_path : str or Path
        Path to .nii or .nii.gz file
    
    Returns:
    --------
    data : np.ndarray
        Image data
    affine : np.ndarray
        Affine transformation matrix
    """
    img = nib.load(str(file_path))
    data = img.get_fdata()
    affine = img.affine
    return data, affine


def save_nifti(data, affine, file_path):
    """
    Save data as a NIfTI file.
    
    Parameters:
    -----------
    data : np.ndarray
        Image data to save
    affine : np.ndarray
        Affine transformation matrix
    file_path : str or Path
        Output path
    """
    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    
    img = nib.Nifti1Image(data, affine=affine)
    nib.save(img, str(file_path))


def extract_random_crop(scan_data, mask_data, crop_size, random_state=42):
    """
    Extract a random crop from scan and mask volumes.
    
    Parameters:
    -----------
    scan_data : np.ndarray
        3D scan volume
    mask_data : np.ndarray
        3D mask volume
    crop_size : tuple or int
        Size of crop (x, y, z). If int, uses same size for all dimensions.
    random_state : int
        Random seed for reproducibility
    
    Returns:
    --------
    scan_crop : np.ndarray
        Cropped scan
    mask_crop : np.ndarray
        Cropped mask
    crop_location : tuple
        (x, y, z) start coordinates of crop
    """
    np.random.seed(random_state)
    
    # Convert crop_size to tuple if needed
    if isinstance(crop_size, int):
        crop_size = (crop_size, crop_size, crop_size)
    
    vol_shape = np.array(scan_data.shape)
    crop_shape = np.array(crop_size)
    
    # Ensure crop fits within volume
    if np.any(vol_shape < crop_shape):
        # Adjust crop size to fit volume
        crop_shape = np.minimum(crop_shape, vol_shape)
        print(f"  Warning: Adjusted crop size to {tuple(crop_shape)} to fit volume {tuple(vol_shape)}")
    
    # Calculate valid ranges for crop extraction
    max_start = vol_shape - crop_shape
    
    # Sample random starting position
    start = np.array([
        np.random.randint(0, max_start[0] + 1) if max_start[0] > 0 else 0,
        np.random.randint(0, max_start[1] + 1) if max_start[1] > 0 else 0,
        np.random.randint(0, max_start[2] + 1) if max_start[2] > 0 else 0
    ])
    
    end = start + crop_shape
    
    # Extract crop
    scan_crop = scan_data[
        start[0]:end[0],
        start[1]:end[1],
        start[2]:end[2]
    ]
    
    mask_crop = mask_data[
        start[0]:end[0],
        start[1]:end[1],
        start[2]:end[2]
    ]
    
    return scan_crop, mask_crop, tuple(start)


def cluster_background_intensities(scan_path, mask_path, output_path, n_clusters,
                                   background_label=0, crop_size=None, random_state=42, 
                                   normalize_intensities=True, max_sample_size=100000, 
                                   min_percentile=0.0, merge_output_path=None, verbose=True):
    """
    Perform intensity-based clustering on background voxels using GMM.
    
    Parameters:
    -----------
    scan_path : str or Path
        Path to input scan (.nii.gz)
    mask_path : str or Path
        Path to segmentation mask (.nii.gz)
    output_path : str or Path
        Path to save clustered output (.nii.gz)
    n_clusters : int
        Number of clusters for GMM
    background_label : int
        Label value in mask indicating background voxels (default: 0)
    crop_size : tuple, int, or None
        Size of random crop to extract (x, y, z). If int, uses same for all dims.
        If None, uses entire volume (default: None)
    random_state : int
        Random seed for reproducibility (default: 42)
    normalize_intensities : bool
        Whether to normalize intensities before clustering (default: True)
    max_sample_size : int or None
        Maximum number of background voxels to sample for GMM fitting. 
        If None or >= total background voxels, uses all voxels.
        Recommended: 50000-100000 for speed without quality loss (default: 100000)
    min_percentile : float
        Minimum intensity percentile threshold (0-100). Background voxels with intensities
        below this percentile will be excluded from clustering and assigned to cluster 0.
        Use to filter out low-intensity noise. Default: 0.0 (no filtering)
    merge_output_path : str, Path, or None
        If provided, saves a merged label map with original labels preserved and
        clustered background assigned progressive IDs (default: None)
    verbose : bool
        Print progress information
    
    Returns:
    --------
    stats : dict
        Clustering statistics
    """
    if verbose:
        print("=" * 70)
        print("Background Intensity Clustering")
        print("=" * 70)
        print(f"Scan: {Path(scan_path).name}")
        print(f"Mask: {Path(mask_path).name}")
        print(f"Number of clusters: {n_clusters}")
        print(f"Background label: {background_label}")
        print("-" * 70)
    
    start_time = time.time()
    
    # Load data
    if verbose:
        print("Loading scan and mask...")
    scan_data, scan_affine = load_nifti(scan_path)
    mask_data, mask_affine = load_nifti(mask_path)
    
    # Verify shapes match
    if scan_data.shape != mask_data.shape:
        raise ValueError(f"Scan shape {scan_data.shape} does not match mask shape {mask_data.shape}")
    
    if verbose:
        print(f"  Original scan shape: {scan_data.shape}")
    
    # Extract random crop if requested
    if crop_size is not None:
        if verbose:
            print(f"  Extracting random crop of size {crop_size}...")
        scan_data, mask_data, crop_location = extract_random_crop(
            scan_data, mask_data, crop_size, random_state
        )
        if verbose:
            print(f"    Crop location: {crop_location}")
            print(f"    Crop shape: {scan_data.shape}")
    
    # Extract background voxels
    background_mask = (mask_data == background_label)
    n_background_voxels = background_mask.sum()
    
    if verbose:
        print(f"  Working with shape: {scan_data.shape}")
        print(f"  Background voxels: {n_background_voxels:,} ({n_background_voxels/mask_data.size*100:.1f}%)")
    
    if n_background_voxels == 0:
        raise ValueError(f"No voxels found with label {background_label} in mask")
    
    if n_background_voxels < n_clusters:
        raise ValueError(f"Number of background voxels ({n_background_voxels}) is less than n_clusters ({n_clusters})")
    
    # Extract intensities from background voxels
    background_intensities = scan_data[background_mask]
    
    if verbose:
        print(f"  Intensity range: [{background_intensities.min():.2f}, {background_intensities.max():.2f}]")
        print(f"  Intensity mean: {background_intensities.mean():.2f}")
        print(f"  Intensity std: {background_intensities.std():.2f}")
    
    # Apply percentile-based filtering to exclude low-intensity noise
    if min_percentile > 0:
        # Calculate percentile on non-zero intensities to avoid issues with zero-padded regions
        non_zero_intensities = background_intensities[background_intensities > 0]
        
        if len(non_zero_intensities) > 0:
            percentile_threshold = np.percentile(non_zero_intensities, min_percentile)
            # Ensure threshold is at least slightly above zero
            percentile_threshold = max(percentile_threshold, 1e-6)
        else:
            # All background is zero - use standard percentile
            percentile_threshold = np.percentile(background_intensities, min_percentile)
        
        # Create mask for voxels above the percentile threshold
        above_threshold = background_intensities >= percentile_threshold
        n_filtered = (~above_threshold).sum()
        n_remaining = above_threshold.sum()
        
        if verbose:
            print(f"\nPercentile-based noise filtering:")
            print(f"  Min percentile: {min_percentile}%")
            print(f"  Intensity threshold: {percentile_threshold:.2f}")
            print(f"  Filtered out: {n_filtered:,} voxels ({n_filtered/n_background_voxels*100:.1f}%)")
            print(f"  Remaining for clustering: {n_remaining:,} voxels ({n_remaining/n_background_voxels*100:.1f}%)")
        
        if n_remaining < n_clusters:
            raise ValueError(f"After percentile filtering, only {n_remaining} voxels remain, which is less than n_clusters ({n_clusters}). "
                           f"Consider lowering --min-percentile or reducing --n-clusters.")
        
        # Store indices for later assignment
        below_threshold_mask = ~above_threshold
        
        # Keep only intensities above threshold for clustering
        background_intensities_filtered = background_intensities[above_threshold]
        
        if verbose:
            print(f"  Filtered intensity range: [{background_intensities_filtered.min():.2f}, {background_intensities_filtered.max():.2f}]")
            print(f"  Filtered intensity mean: {background_intensities_filtered.mean():.2f}")
    else:
        # No filtering
        above_threshold = np.ones(len(background_intensities), dtype=bool)
        below_threshold_mask = np.zeros(len(background_intensities), dtype=bool)
        background_intensities_filtered = background_intensities
    
    # Use filtered intensities for statistics and clustering
    n_clustering_voxels = len(background_intensities_filtered)
    
    # Normalize intensities if requested (using filtered data)
    if normalize_intensities:
        intensity_mean = background_intensities_filtered.mean()
        intensity_std = background_intensities_filtered.std()
        
        if intensity_std > 0:
            intensities_normalized = (background_intensities_filtered - intensity_mean) / intensity_std
        else:
            intensities_normalized = background_intensities_filtered - intensity_mean
        
        intensities_for_clustering = intensities_normalized
        if verbose:
            print(f"  Normalized intensities: mean={intensities_for_clustering.mean():.3f}, std={intensities_for_clustering.std():.3f}")
    else:
        intensities_for_clustering = background_intensities_filtered
    
    # Random sampling for faster GMM fitting
    use_sampling = max_sample_size is not None and n_clustering_voxels > max_sample_size
    
    if use_sampling:
        # Sample random subset of background voxels for fitting
        np.random.seed(random_state)
        sample_indices = np.random.choice(n_clustering_voxels, size=max_sample_size, replace=False)
        intensities_sample = intensities_for_clustering[sample_indices]
        
        if verbose:
            print(f"\nUsing random sampling for GMM fitting:")
            print(f"  Sampled {max_sample_size:,} / {n_clustering_voxels:,} background voxels ({max_sample_size/n_clustering_voxels*100:.1f}%)")
        
        X_fit = intensities_sample.reshape(-1, 1)
    else:
        if verbose:
            print(f"\nUsing all {n_clustering_voxels:,} filtered background voxels for GMM fitting")
        X_fit = intensities_for_clustering.reshape(-1, 1)
    
    # Reshape all data for prediction
    X_all = intensities_for_clustering.reshape(-1, 1)
    
    # Fit Gaussian Mixture Model using EM algorithm
    if verbose:
        print(f"Fitting Gaussian Mixture Model with {n_clusters} components...")
    
    gmm = GaussianMixture(
        n_components=n_clusters,
        covariance_type='full',  # Full covariance for each component
        random_state=random_state,
        max_iter=100,
        n_init=10,  # Multiple initializations for robustness
        verbose=0
    )
    
    cluster_start = time.time()
    gmm.fit(X_fit)
    fit_time = time.time() - cluster_start
    
    if verbose:
        print(f"  GMM fitting completed in {fit_time:.2f}s")
        print(f"  Converged: {gmm.converged_}")
        print(f"  Number of iterations: {gmm.n_iter_}")
        print(f"  Log-likelihood: {gmm.score(X_fit):.2f}")
    
    # Predict labels for ALL background voxels (that passed filtering)
    if verbose and use_sampling:
        print(f"Predicting cluster labels for all {n_clustering_voxels:,} filtered background voxels...")
    
    predict_start = time.time()
    cluster_labels_filtered = gmm.predict(X_all)
    predict_time = time.time() - predict_start
    
    cluster_time = fit_time + predict_time
    
    if verbose:
        if use_sampling:
            print(f"  Prediction completed in {predict_time:.2f}s")
        print(f"  Total clustering time: {cluster_time:.2f}s")
    
    # Calculate mean intensity for each cluster to sort them
    cluster_mean_intensities = []
    for cluster_id in range(n_clusters):
        cluster_mask = (cluster_labels_filtered == cluster_id)
        cluster_intensities = background_intensities_filtered[cluster_mask]
        cluster_mean_intensities.append(cluster_intensities.mean())
    
    # Sort clusters by mean intensity (ascending)
    sorted_cluster_indices = np.argsort(cluster_mean_intensities)
    
    # Create mapping from old cluster ID to new sorted cluster ID
    # sorted_cluster_indices[0] has the lowest mean intensity -> will be new label 0
    old_to_new_cluster_mapping = {}
    for new_id, old_id in enumerate(sorted_cluster_indices):
        old_to_new_cluster_mapping[old_id] = new_id
    
    if verbose:
        print(f"\nSorting clusters by mean intensity:")
        for new_id, old_id in enumerate(sorted_cluster_indices):
            print(f"  Cluster {old_id} (mean={cluster_mean_intensities[old_id]:.2f}) -> New ID {new_id}")
    
    # Remap cluster labels according to intensity sorting
    sorted_cluster_labels_filtered = np.array([old_to_new_cluster_mapping[label] for label in cluster_labels_filtered])
    
    # Create full cluster labels array for ALL background voxels
    # Assign filtered-out voxels to cluster 0 (lowest intensity cluster)
    sorted_cluster_labels = np.zeros(n_background_voxels, dtype=np.int16)
    sorted_cluster_labels[above_threshold] = sorted_cluster_labels_filtered
    sorted_cluster_labels[below_threshold_mask] = 0  # Assign noise to lowest intensity cluster
    
    if min_percentile > 0 and verbose:
        n_assigned_to_zero = (sorted_cluster_labels == 0).sum()
        print(f"\nNoise handling:")
        print(f"  Voxels assigned to cluster 0 (lowest intensity): {n_assigned_to_zero:,}")
        print(f"    - From clustering: {(sorted_cluster_labels_filtered == 0).sum():,}")
        print(f"    - From filtering: {below_threshold_mask.sum():,}")
    
    # Create output volume
    # Initialize with a special value (e.g., -1) for non-background voxels
    output_data = np.full_like(mask_data, fill_value=-1, dtype=np.int16)
    
    # Assign sorted cluster labels to background voxels
    output_data[background_mask] = sorted_cluster_labels
    
    # Print cluster statistics (in sorted order by mean intensity)
    if verbose:
        print(f"\nCluster Statistics (sorted by mean intensity):")
        print("-" * 70)
        for new_cluster_id in range(n_clusters):
            # Get statistics for ALL voxels in this cluster (including filtered ones)
            cluster_mask_all = (sorted_cluster_labels == new_cluster_id)
            cluster_size = cluster_mask_all.sum()
            cluster_intensities_all = background_intensities[cluster_mask_all]
            
            # Get original cluster ID before sorting
            old_cluster_id = sorted_cluster_indices[new_cluster_id]
            
            print(f"  Cluster {new_cluster_id} (original GMM cluster {old_cluster_id}):")
            print(f"    Voxels: {cluster_size:,} ({cluster_size/n_background_voxels*100:.1f}%)")
            print(f"    Intensity: mean={cluster_intensities_all.mean():.2f}, std={cluster_intensities_all.std():.2f}")
            print(f"    Intensity range: [{cluster_intensities_all.min():.2f}, {cluster_intensities_all.max():.2f}]")
            
            # GMM parameters
            mean = gmm.means_[old_cluster_id, 0]
            variance = gmm.covariances_[old_cluster_id, 0, 0]
            weight = gmm.weights_[old_cluster_id]
            
            if normalize_intensities and intensity_std > 0:
                # Convert back to original scale
                original_mean = mean * intensity_std + intensity_mean
                original_std = np.sqrt(variance) * intensity_std
                print(f"    GMM: mean={original_mean:.2f}, std={original_std:.2f}, weight={weight:.3f}")
            else:
                print(f"    GMM: mean={mean:.2f}, std={np.sqrt(variance):.2f}, weight={weight:.3f}")
    
    # Save output
    if verbose:
        print(f"\nSaving output to: {output_path}")
    
    save_nifti(output_data, scan_affine, output_path)
    
    # Create and save merged label map if requested
    if merge_output_path is not None:
        if verbose:
            print(f"\nCreating merged label map...")
        
        # Start with the original mask
        merged_data = mask_data.copy()
        
        # Find the maximum label ID in the original mask (excluding background 0)
        # to determine where to start assigning remaining cluster IDs
        max_original_label = int(mask_data.max())
        
        if verbose:
            print(f"  Original mask: max label ID = {max_original_label}")
            print(f"  Cluster 0 (lowest intensity) -> Label 0 (new background)")
            print(f"  Original labels (1-{max_original_label}) preserved")
            if n_clusters > 1:
                print(f"  Remaining clusters -> Labels {max_original_label + 1} to {max_original_label + n_clusters - 1}")
        
        # Assign label IDs based on sorted clusters:
        # - Cluster 0 (lowest mean intensity) -> Label 0 (new background)
        # - Clusters 1 to n-1 (increasing intensity) -> Labels max_original_label+1 onwards
        for cluster_id in range(n_clusters):
            cluster_mask_indices = background_mask & (output_data == cluster_id)
            
            if cluster_id == 0:
                # Lowest intensity cluster becomes new background (label 0)
                new_label = 0
            else:
                # Other clusters get progressive IDs after max original label
                new_label = max_original_label + cluster_id
            
            merged_data[cluster_mask_indices] = new_label
            
            if verbose:
                n_voxels = cluster_mask_indices.sum()
                mean_intensity = cluster_mean_intensities[sorted_cluster_indices[cluster_id]]
                print(f"    Cluster {cluster_id} (mean={mean_intensity:.2f}) -> Label {new_label} ({n_voxels:,} voxels)")
        
        if verbose:
            print(f"  Saving merged label map to: {merge_output_path}")
        
        save_nifti(merged_data.astype(np.int16), mask_affine, merge_output_path)
        
        if verbose:
            print(f"  ✓ Merged label map saved")
    
    total_time = time.time() - start_time
    
    if verbose:
        print(f"\n{'=' * 70}")
        print(f"✓ Clustering complete in {total_time:.2f}s")
        print(f"  Output saved: {output_path}")
        print(f"  Output encoding: -1 = foreground (non-background), 0-{n_clusters-1} = cluster labels (sorted by intensity)")
        if merge_output_path is not None:
            print(f"  Merged output saved: {merge_output_path}")
            if n_clusters > 1:
                print(f"  Merged encoding: 0 = lowest intensity cluster (new background), 1-{max_original_label} = original labels, {max_original_label + 1}-{max_original_label + n_clusters - 1} = remaining clusters")
            else:
                print(f"  Merged encoding: 0 = clustered background, 1-{max_original_label} = original labels")
        print(f"{'=' * 70}")
    
    return {
        'n_background_voxels': n_background_voxels,
        'n_clusters': n_clusters,
        'converged': gmm.converged_,
        'n_iterations': gmm.n_iter_,
        'log_likelihood': gmm.score(X_fit),
        'cluster_sizes': [int((sorted_cluster_labels == i).sum()) for i in range(n_clusters)],
        'cluster_mean_intensities': [cluster_mean_intensities[sorted_cluster_indices[i]] for i in range(n_clusters)],
        'processing_time': total_time,
        'used_crop': crop_size is not None,
        'crop_size': crop_size,
        'used_sampling': use_sampling,
        'sample_size': max_sample_size if use_sampling else n_background_voxels
    }


def find_matching_pairs(scan_folder, mask_folder, scan_pattern, mask_pattern, verbose=True):
    """
    Find and match scan-mask file pairs based on filename patterns.
    
    Parameters:
    -----------
    scan_folder : Path
        Path to folder containing scan files
    mask_folder : Path
        Path to folder containing mask files
    scan_pattern : str
        Filename pattern for scans (e.g., "-MRA.nii.gz")
    mask_pattern : str
        Filename pattern for masks (e.g., "-Mask.nii.gz")
    verbose : bool
        Print matching information
    
    Returns:
    --------
    pairs : list of tuples
        List of (scan_path, mask_path, base_name) tuples
    """
    scan_folder = Path(scan_folder)
    mask_folder = Path(mask_folder)
    
    if not scan_folder.exists():
        raise ValueError(f"Scan folder not found: {scan_folder}")
    if not mask_folder.exists():
        raise ValueError(f"Mask folder not found: {mask_folder}")
    
    # Find all files matching the patterns
    scan_files = sorted([f for f in scan_folder.iterdir() 
                        if f.is_file() and f.name.endswith(scan_pattern)])
    mask_files = sorted([f for f in mask_folder.iterdir() 
                        if f.is_file() and f.name.endswith(mask_pattern)])
    
    if verbose:
        print(f"\nFound {len(scan_files)} scan files with pattern '{scan_pattern}'")
        print(f"Found {len(mask_files)} mask files with pattern '{mask_pattern}'")
    
    # Create dictionaries mapping base names to file paths
    scan_dict = {}
    for scan_file in scan_files:
        # Remove the pattern suffix to get base name
        base_name = scan_file.name[:-len(scan_pattern)]
        scan_dict[base_name] = scan_file
    
    mask_dict = {}
    for mask_file in mask_files:
        # Remove the pattern suffix to get base name
        base_name = mask_file.name[:-len(mask_pattern)]
        mask_dict[base_name] = mask_file
    
    # Match pairs based on base names
    pairs = []
    unmatched_scans = []
    unmatched_masks = []
    
    for base_name in sorted(scan_dict.keys()):
        if base_name in mask_dict:
            pairs.append((scan_dict[base_name], mask_dict[base_name], base_name))
        else:
            unmatched_scans.append(base_name)
    
    for base_name in mask_dict.keys():
        if base_name not in scan_dict:
            unmatched_masks.append(base_name)
    
    if verbose:
        print(f"\nMatched {len(pairs)} scan-mask pairs")
        if unmatched_scans:
            print(f"\nWarning: {len(unmatched_scans)} scans without matching masks:")
            for name in unmatched_scans[:5]:  # Show first 5
                print(f"  - {name}")
            if len(unmatched_scans) > 5:
                print(f"  ... and {len(unmatched_scans) - 5} more")
        if unmatched_masks:
            print(f"\nWarning: {len(unmatched_masks)} masks without matching scans:")
            for name in unmatched_masks[:5]:  # Show first 5
                print(f"  - {name}")
            if len(unmatched_masks) > 5:
                print(f"  ... and {len(unmatched_masks) - 5} more")
    
    return pairs


def batch_cluster_background(scan_folder, mask_folder, output_folder, scan_pattern, 
                            mask_pattern, n_clusters, background_label=0, crop_size=None,
                            random_state=42, normalize_intensities=True, max_sample_size=100000,
                            min_percentile=0.0, merge_output_folder=None, verbose=True):
    """
    Perform batch clustering on multiple scan-mask pairs.
    
    Parameters:
    -----------
    scan_folder : str or Path
        Path to folder containing scan files
    mask_folder : str or Path
        Path to folder containing mask files
    output_folder : str or Path
        Path to folder for saving clustered outputs
    scan_pattern : str
        Filename pattern for scans (e.g., "-MRA.nii.gz")
    mask_pattern : str
        Filename pattern for masks (e.g., "-Mask.nii.gz")
    n_clusters : int
        Number of clusters for GMM
    background_label : int
        Label value indicating background voxels
    crop_size : tuple, int, or None
        Size of random crop
    random_state : int
        Random seed
    normalize_intensities : bool
        Whether to normalize intensities
    max_sample_size : int or None
        Maximum number of voxels to sample
    min_percentile : float
        Minimum intensity percentile threshold for filtering noise
    merge_output_folder : str, Path, or None
        If provided, folder for saving merged label maps
    verbose : bool
        Print progress information
    
    Returns:
    --------
    results : list of dict
        Clustering statistics for each processed pair
    """
    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)
    
    if merge_output_folder is not None:
        merge_output_folder = Path(merge_output_folder)
        merge_output_folder.mkdir(parents=True, exist_ok=True)
    
    # Find matching pairs
    pairs = find_matching_pairs(scan_folder, mask_folder, scan_pattern, mask_pattern, verbose)
    
    if len(pairs) == 0:
        print("\nNo matching scan-mask pairs found!")
        return []
    
    if verbose:
        print(f"\n{'=' * 70}")
        print(f"Starting batch processing of {len(pairs)} pairs")
        print(f"{'=' * 70}\n")
    
    results = []
    failed_pairs = []
    
    for i, (scan_path, mask_path, base_name) in enumerate(pairs, 1):
        if verbose:
            print(f"\n{'#' * 70}")
            print(f"Processing pair {i}/{len(pairs)}: {base_name}")
            print(f"{'#' * 70}")
        
        # Define output paths
        output_path = output_folder / f"{base_name}_clustered.nii.gz"
        merge_output_path = None
        if merge_output_folder is not None:
            merge_output_path = merge_output_folder / f"{base_name}_merged.nii.gz"
        
        try:
            # Process this pair
            stats = cluster_background_intensities(
                scan_path=scan_path,
                mask_path=mask_path,
                output_path=output_path,
                n_clusters=n_clusters,
                background_label=background_label,
                crop_size=crop_size,
                random_state=random_state,
                normalize_intensities=normalize_intensities,
                max_sample_size=max_sample_size,
                min_percentile=min_percentile,
                merge_output_path=merge_output_path,
                verbose=verbose
            )
            stats['base_name'] = base_name
            stats['scan_path'] = str(scan_path)
            stats['mask_path'] = str(mask_path)
            stats['output_path'] = str(output_path)
            if merge_output_path is not None:
                stats['merge_output_path'] = str(merge_output_path)
            results.append(stats)
            
        except Exception as e:
            print(f"\n{'!' * 70}")
            print(f"ERROR processing {base_name}: {str(e)}")
            print(f"{'!' * 70}\n")
            failed_pairs.append((base_name, str(e)))
    
    # Print summary
    if verbose:
        print(f"\n{'=' * 70}")
        print(f"Batch Processing Summary")
        print(f"{'=' * 70}")
        print(f"Total pairs: {len(pairs)}")
        print(f"Successful: {len(results)}")
        print(f"Failed: {len(failed_pairs)}")
        
        if failed_pairs:
            print(f"\nFailed pairs:")
            for base_name, error in failed_pairs:
                print(f"  - {base_name}: {error}")
        
        if results:
            total_time = sum(r['processing_time'] for r in results)
            avg_time = total_time / len(results)
            print(f"\nTiming:")
            print(f"  Total processing time: {total_time:.2f}s")
            print(f"  Average per pair: {avg_time:.2f}s")
        
        print(f"{'=' * 70}")
    
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Perform unsupervised intensity clustering on background voxels using Gaussian Mixture Models",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic batch processing: cluster background into 3 tissue types
  python cluster_background_intensities.py \\
    --scan-folder /path/to/scans \\
    --mask-folder /path/to/masks \\
    --output-folder /path/to/outputs \\
    --scan-pattern "-MRA.nii.gz" \\
    --mask-pattern "-Mask.nii.gz" \\
    --n-clusters 3

  # Batch processing with merged label maps
  python cluster_background_intensities.py \\
    --scan-folder /path/to/scans \\
    --mask-folder /path/to/masks \\
    --output-folder /path/to/clusters \\
    --merge-output-folder /path/to/merged \\
    --scan-pattern "-MRA.nii.gz" \\
    --mask-pattern "-Mask.nii.gz" \\
    --n-clusters 3

  # Use random crop to avoid memory issues with large volumes
  python cluster_background_intensities.py \\
    --scan-folder /path/to/scans \\
    --mask-folder /path/to/masks \\
    --output-folder /path/to/outputs \\
    --scan-pattern "-MRA.nii.gz" \\
    --mask-pattern "-Mask.nii.gz" \\
    --n-clusters 3 \\
    --crop-size 128 128 128

  # Cluster into 5 groups without normalization
  python cluster_background_intensities.py \\
    --scan-folder /path/to/scans \\
    --mask-folder /path/to/masks \\
    --output-folder /path/to/outputs \\
    --scan-pattern ".nii.gz" \\
    --mask-pattern "_mask.nii.gz" \\
    --n-clusters 5 \\
    --no-normalize

  # Use different background label (e.g., label 1 instead of 0)
  python cluster_background_intensities.py \\
    --scan-folder /path/to/scans \\
    --mask-folder /path/to/masks \\
    --output-folder /path/to/outputs \\
    --scan-pattern "-scan.nii.gz" \\
    --mask-pattern "-mask.nii.gz" \\
    --n-clusters 4 \\
    --background-label 1

Notes:
  - Uses Gaussian Mixture Models (GMM) with Expectation-Maximization algorithm
  - Only voxels with mask value == background-label are clustered
  - Output: -1 for foreground voxels, 0 to (n_clusters-1) for cluster labels
  - Normalization (z-score) is recommended for better clustering
  - Use --crop-size to extract random crop and avoid memory issues
  - GMM assumes intensity distributions are mixtures of Gaussians
  - Multiple initializations ensure robust convergence
        """
    )
    
    # Required arguments
    parser.add_argument(
        "--scan-folder",
        type=str,
        required=True,
        help="Path to folder containing scan files"
    )
    parser.add_argument(
        "--mask-folder",
        type=str,
        required=True,
        help="Path to folder containing mask files"
    )
    parser.add_argument(
        "--output-folder",
        type=str,
        required=True,
        help="Path to folder for saving clustered outputs"
    )
    parser.add_argument(
        "--scan-pattern",
        type=str,
        default="-MRA.nii.gz",
        help="Filename pattern/suffix for scan files (e.g., '-MRA.nii.gz')"
    )
    parser.add_argument(
        "--mask-pattern",
        type=str,
        default="-MRA.nii.gz",
        help="Filename pattern/suffix for mask files (e.g., '-Mask.nii.gz')"
    )
    parser.add_argument(
        "--n-clusters",
        type=int,
        required=True,
        help="Number of clusters for Gaussian Mixture Model"
    )
    
    # Optional arguments
    parser.add_argument(
        "--merge-output-folder",
        type=str,
        default=None,
        help="Path to folder for saving merged label maps. "
             "If provided, creates label maps with original foreground labels preserved "
             "and background clusters assigned progressive IDs."
    )
    parser.add_argument(
        "--background-label",
        type=int,
        default=0,
        help="Label value in mask indicating background voxels (default: 0)"
    )
    parser.add_argument(
        "--crop-size",
        type=int,
        nargs='*',
        default=None,
        help="Random crop size (x y z) or single value for all dims. "
             "Use to avoid memory issues with large volumes. Example: 128 128 128 or 128"
    )
    parser.add_argument(
        "--no-normalize",
        action="store_true",
        help="Disable intensity normalization (normalization is enabled by default)"
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)"
    )
    parser.add_argument(
        "--max-sample-size",
        type=int,
        default=200000,
        help="Maximum number of background voxels to sample for GMM fitting. "
             "Use None or 0 to use all voxels. Recommended: 50000-100000 for speed (default: 100000)"
    )
    parser.add_argument(
        "--min-percentile",
        type=float,
        default=0.0,
        help="Minimum intensity percentile threshold (0-100). Background voxels with intensities "
             "below this percentile will be filtered out as noise and assigned to cluster 0. "
             "Useful for removing low-intensity noise. Default: 0.0 (no filtering). "
             "Suggested values: 1-10 for noisy data."
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress progress output"
    )
    
    args = parser.parse_args()
    
    # Validate inputs
    if args.n_clusters < 1:
        parser.error("--n-clusters must be at least 1")
    
    if args.min_percentile < 0 or args.min_percentile >= 100:
        parser.error("--min-percentile must be between 0 and 100")
    
    # Validate folder paths
    scan_folder = Path(args.scan_folder)
    mask_folder = Path(args.mask_folder)
    
    if not scan_folder.exists():
        parser.error(f"Scan folder not found: {scan_folder}")
    
    if not mask_folder.exists():
        parser.error(f"Mask folder not found: {mask_folder}")
    
    # Parse crop_size
    crop_size = None
    if args.crop_size is not None:
        if len(args.crop_size) == 1:
            crop_size = args.crop_size[0]  # Single value for all dimensions
        elif len(args.crop_size) == 3:
            crop_size = tuple(args.crop_size)  # (x, y, z)
        else:
            parser.error("--crop-size must be either 1 value or 3 values (x y z)")
    
    # Common parameters
    max_sample = None if args.max_sample_size == 0 else args.max_sample_size
    
    # Execute batch processing
    batch_cluster_background(
        scan_folder=scan_folder,
        mask_folder=mask_folder,
        output_folder=args.output_folder,
        scan_pattern=args.scan_pattern,
        mask_pattern=args.mask_pattern,
        n_clusters=args.n_clusters,
        background_label=args.background_label,
        crop_size=crop_size,
        random_state=args.random_state,
        normalize_intensities=not args.no_normalize,
        max_sample_size=max_sample,
        min_percentile=args.min_percentile,
        merge_output_folder=args.merge_output_folder,
        verbose=not args.quiet
    )


if __name__ == "__main__":
    main()
