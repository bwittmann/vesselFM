"""Code for custom transforms for Synthseg training in MONAI.

From: https://github.com/brudfors/synthseg-monai/tree/main
"""
import cornucopia as cc
import torch
from random import randrange
from monai.transforms import (
    MapTransform,
    RandomizableTransform,
    Resized,
    ResizeWithPadOrCropd,
)
from monai.data.meta_tensor import MetaTensor

class SynthSegd(MapTransform, RandomizableTransform):
    """Transform to SynthSeg transform a label map to an intensity image.
    """
    def __init__(self, 
                 key_image="image", 
                 key_label="label",
                 patch_size=None,
                 params=None,
        ):
        RandomizableTransform.__init__(self, 1.0)        
        self.key_image = key_image
        self.key_label = key_label
        if params is None: params = {}
        self.params = params
        self.patch_size = patch_size

    def __call__(self, data):
        d = dict(data)

        label = d[self.key_label]
        meta = label.meta
        label = label.as_tensor()

        synth = cc.SynthFromLabelTransform(
            **self.params,
            patch=self.patch_size,
        )
        image, label = synth(label)

        d[self.key_image] = MetaTensor(image)
        d[self.key_image].copy_meta_from(meta)

        d[self.key_label] = MetaTensor(label)
        d[self.key_label].copy_meta_from(meta)

        return d

