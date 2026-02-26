"""
Vessel overlay transform for synthetic vessel augmentation.
Overlays vessel-only label maps onto existing label crops.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import nibabel as nib
from monai.config import KeysCollection
from monai.transforms import MapTransform, Randomizable

logger = logging.getLogger(__name__)


class RandVesselOverlayd(MapTransform, Randomizable):
    """
    Dictionary-based randomizable transform that overlays vessel-only label maps
    onto existing label crops for data augmentation.
    
    Randomly selects a vessel map, crops it to match the patch size, applies
    random spatial augmentations (flips and rotations), and overlays vessels
    onto the existing label.
    
    Args:
        keys: Keys in the dictionary to operate on (typically ["label"])
        vessel_maps_dir: Directory containing vessel-only .nii/.nii.gz files
        patch_size: Spatial size of the patches to crop from vessel maps
        vessel_label: Label value for vessels (default: 1)
        prob: Probability of applying the overlay (default: 0.5)
        flip_prob: Probability of applying each flip augmentation (default: 0.5)
        rotation_prob: Probability of applying each rotation (default: 0.5)
        gated_labels: List of label values where vessels should NOT be overlayed (default: [0, 11, 12, 13, 14])
        device: Device to load vessel maps onto (default: "cpu")
        allow_missing_keys: Don't raise error if key doesn't exist (default: False)
    """
    
    def __init__(
        self,
        keys: KeysCollection,
        vessel_maps_dir: str,
        patch_size: Tuple[int, int, int],
        vessel_label: int = 1,
        prob: float = 0.5,
        flip_prob: float = 0.5,
        rotation_prob: float = 0.5,
        gated_labels: Optional[List[int]] = None,
        device: torch.device = torch.device("cpu"),
        allow_missing_keys: bool = False,
    ):
        super().__init__(keys, allow_missing_keys)
        
        self.vessel_maps_dir = Path(vessel_maps_dir)
        self.patch_size = patch_size
        self.vessel_label = vessel_label
        self.prob = prob
        self.flip_prob = flip_prob
        self.rotation_prob = rotation_prob
        self.gated_labels = gated_labels if gated_labels is not None else [0, 11, 12, 13, 14]
        self.device = device
        
        # Load and cache vessel map paths
        self.vessel_map_paths = self._load_vessel_map_paths()
        
        # Cache for loaded vessel maps (in memory on device)
        self.vessel_map_cache: Dict[int, torch.Tensor] = {}
        
        # Randomization state
        self._do_transform = False
        self._selected_map_idx = 0
        self._crop_start = (0, 0, 0)
        self._flip_dims = []
        self._rotation_k = 0
        self._rotation_axes = (0, 1)
        
        logger.info(
            f"Initialized RandVesselOverlayd: "
            f"{len(self.vessel_map_paths)} vessel maps, "
            f"patch_size={patch_size}, prob={prob}, "
            f"gated_labels={self.gated_labels}, device={device}"
        )
    
    def _load_vessel_map_paths(self) -> List[Path]:
        """Load all vessel map file paths from directory."""
        if not self.vessel_maps_dir.exists():
            raise ValueError(f"Vessel maps directory not found: {self.vessel_maps_dir}")
        
        paths = sorted(
            list(self.vessel_maps_dir.glob("*.nii.gz")) +
            list(self.vessel_maps_dir.glob("*.nii")) +
            list(self.vessel_maps_dir.glob("*.npy"))
        )
        
        if len(paths) == 0:
            raise ValueError(f"No .nii, .nii.gz, or .npy files found in {self.vessel_maps_dir}")
        
        logger.info(f"Found {len(paths)} vessel maps in {self.vessel_maps_dir}")
        return paths
    
    def _load_vessel_map(self, idx: int) -> torch.Tensor:
        """Load and cache a vessel map by index."""
        if idx not in self.vessel_map_cache:
            file_path = self.vessel_map_paths[idx]
            
            # Determine file type and load accordingly
            if file_path.suffix == '.npy':
                # Load numpy file
                data = np.load(str(file_path))
            else:
                # Load NIfTI file (.nii or .nii.gz)
                nii = nib.load(str(file_path))
                data = nii.get_fdata()
            
            # Convert to tensor and move to device
            # Ensure channel-first format [C, H, W, D]
            tensor = torch.from_numpy(data).to(self.device)
            if tensor.ndim == 3:
                tensor = tensor.unsqueeze(0)  # Add channel dimension
            
            # Convert to uint8 to match label dtype
            tensor = tensor.to(torch.uint8)
            
            self.vessel_map_cache[idx] = tensor
            logger.debug(f"Cached vessel map {idx}: shape={tensor.shape}")
        
        return self.vessel_map_cache[idx]
    
    def randomize(self, data: Optional[Dict] = None) -> None:
        """
        Randomize transform parameters.
        Called by MONAI before each __call__.
        """
        # Decide whether to apply transform
        self._do_transform = self.R.random() < self.prob
        
        if not self._do_transform:
            return
        
        # Select random vessel map
        self._selected_map_idx = self.R.randint(0, len(self.vessel_map_paths))
        
        # Load vessel map to get its shape
        vessel_map = self._load_vessel_map(self._selected_map_idx)
        vessel_shape = vessel_map.shape[1:]  # [H, W, D] without channel
        
        # Compute random crop start position
        # Ensure vessel_map >= patch_size in all dimensions
        self._crop_start = tuple(
            self.R.randint(0, max(1, vessel_shape[i] - self.patch_size[i] + 1))
            for i in range(3)
        )
        
        # Randomize flip augmentations (each dimension independently)
        self._flip_dims = [
            i + 1  # +1 because dim 0 is channel
            for i in range(3)
            if self.R.random() < self.flip_prob
        ]
        
        # Randomize rotation (90° increments around random axis pair)
        if self.R.random() < self.rotation_prob:
            # Random number of 90° rotations (1, 2, or 3 = 90°, 180°, 270°)
            self._rotation_k = self.R.randint(1, 4)
            # Random axes to rotate around (excluding channel dim 0)
            axes_options = [(1, 2), (1, 3), (2, 3)]  # (H,W), (H,D), (W,D)
            self._rotation_axes = axes_options[self.R.randint(0, 3)]
        else:
            self._rotation_k = 0
    
    def _apply_spatial_augmentation(self, vessel_crop: torch.Tensor) -> torch.Tensor:
        """Apply random flips and rotations to vessel crop."""
        augmented = vessel_crop
        
        # Apply flips
        if self._flip_dims:
            augmented = torch.flip(augmented, dims=self._flip_dims)
        
        # Apply rotation
        if self._rotation_k > 0:
            augmented = torch.rot90(
                augmented,
                k=self._rotation_k,
                dims=self._rotation_axes
            )
        
        return augmented
    
    def __call__(self, data: Dict) -> Dict:
        """
        Apply vessel overlay transform.
        
        Args:
            data: Dictionary containing label map (or list of dicts from RandCropByPosNegLabeld)
            
        Returns:
            Dictionary with overlayed vessels (if transform applied)
        """
        # Handle list input from RandCropByPosNegLabeld - unwrap to dict
        if isinstance(data, list):
            d = dict(data[0])  # Unwrap first element
        else:
            d = dict(data)
        
        self.randomize(d)
        
        if not self._do_transform:
            return d
        
        for key in self.key_iterator(d):
            # Get existing label
            label = d[key]  # Shape: [C, H, W, D]
            
            # Load selected vessel map
            vessel_map = self._load_vessel_map(self._selected_map_idx)
            vessel_map = vessel_map.to(label.device)  # Ensure same device
            
            # Crop vessel map to match patch size
            h, w, d_dim = self._crop_start
            vessel_crop = vessel_map[
                :,
                h : h + self.patch_size[0],
                w : w + self.patch_size[1],
                d_dim : d_dim + self.patch_size[2],
            ]
            
            # Apply spatial augmentations
            vessel_crop = self._apply_spatial_augmentation(vessel_crop)
            
            # Gated additive overlay: add vessels only where they exist AND label is not in gated_labels
            vessel_mask = vessel_crop == self.vessel_label
            
            # Create gating mask: True where label is NOT in gated_labels (safe to overlay)
            gating_mask = torch.ones_like(label, dtype=torch.bool)
            for gated_label in self.gated_labels:
                gating_mask &= (label != gated_label)
            
            # Combine masks: overlay only where vessel exists AND gating allows
            final_mask = vessel_mask & gating_mask
            label[final_mask] = self.vessel_label
            
            d[key] = label
        
        return d
