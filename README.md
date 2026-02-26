# Anatomy-Conditioned Domain Randomization for Zero-Shot 3D Cerebrovascular Segmentation
## Overview
This repository accompanies an anonymous MICCAI submission on **strict zero-shot 3D cerebrovascular segmentation** via **anatomy-conditioned domain randomization**. Training samples are synthesized *on the fly* from dense whole-brain seed maps, optionally enriched with vessel overlays constrained to plausible intracranial regions, and converted to images using a SynthSeg-style label-to-image generator with contrast-aware label grouping.

The codebase is implemented **on top of the public vesselFM repository** (see `README_vesselFM.md` for attribution); most training/evaluation infrastructure originates from vesselFM, while this repo adds:
- custom MONAI transforms implementing the proposed synthesis/vessel enrichment pipeline,
- dataset interfaces and experiment configuration files (OmegaConf/Hydra) to reproduce the paper’s runs,
- minor modifications to the training/evaluation scripts.

## Installation
To set up the Python environment and install all dependencies, install the UV package manager (see official docs), and run the following command in the root folder of the project:

```
uv sync
```

Then, activate the virtual environment:
```
source ./venv/bin/activate
```

## Data Preparation
This repository does not redistribute data. The training pipeline assumes you already have  **merged brain tissues+vessels label maps** in TOF space (voxel-aligned). Details on how these inputs are constructed are provided in the manuscript.

Then, to produce the final seed label maps needed for training, run the following script, which performs intensity clustering of the extra-cerebral structures in the TOF-MRA scans:

```
python anatomical_vessel_dr/cluster_background_intensities.py \
    --scan-folder /path/to/tof_scans \
    --mask-folder /path/to/brain_tissues_and_vessels_masks \
    --output-folder /path/to/output_bkg_clusters \
    --merge-output-folder /path/to/output_merged \
    --n-clusters 5
```

Please refer to the code for further details and execution examples.

## Config files for training
Set up the following config files (fill the fields marked with `# TODO`):
- `anatomical_vessel_dr/vesselfm/seg/configs/data/anatomical_dr.yaml`
- `anatomical_vessel_dr/vesselfm/seg/configs/train_anatom_dr.yaml`

## Training 
To launch the main training experiment:
```
python anatomical_vessel_dr/vesselfm/seg/train.py --config-name train_anatom_dr run_name=name_of_the_run
```


## Baseline training
### Supervised IXI baseline
To train the supervised IXI baseline, set up the following config files (fill the fields marked with `# TODO`):
- `anatomical_vessel_dr/vesselfm/seg/configs/data/real_ixi.yaml`
- `anatomical_vessel_dr/vesselfm/seg/configs/train_real_ixi_ablation.yaml`

Then run:
```
python anatomical_vessel_dr/vesselfm/seg/train.py --config-name train_real_ixi_ablation run_name=name_of_the_ablation_run
```

### vesselFM-DR
To train the vesselFM-DR baseline, you need to generate the training samples with vesselFM's original domain randomization framework first.
Please refer to `anatomical_vessel_dr/vesselfm/d_drand/README.md` for detailed instructions on how to do it. 

To reproduce our vesselFM-DR baseline:
- Generate 5000 background images with the `anatomical_vessel_dr/vesselfm/d_drand/gen_bg.py` script, with
    - 2000 with no background geometry and perlin noise (`mode_bg_geom=None`, `mode_bg_noise='perlin'`)
    - 1000 with polyhedrons and perlin noise (`mode_bg_geom='voronoi'`, `mode_bg_noise='perlin'`)
    - 1000 with spheres and perlin noise (`mode_bg_geom='spheres'`, `mode_bg_noise='perlin'`)
    - 1000 plain images
- Set up the config file `anatomical_vessel_dr/vesselfm/d_drand/config.yaml` correctly (fill the fields marked with `# TODO`), leaving default parameters.
- Launch the `anatomical_vessel_dr/vesselfm/d_drand/gen_data.py` script to generate 50,000 training samples.
- Set up the config file `anatomical_vessel_dr/vesselfm/seg/config/data/drand.yaml` with the path to the folder containing the generated training samples.

Set the required variables (fill the fields marked with `# TODO`) in `anatomical_vessel_dr/vesselfm/seg/config/train.yaml`.

Finally, launch the training:
```
python anatomical_vessel_dr/vesselfm/seg/train.py --config-name train
```

## Evaluation
To perform evaluation, set up the `anatomical_vessel_dr/vesselfm/seg/configs/inference.yaml` config file (fill the fields marked with `# TODO`), then run:
```
python anatomical_vessel_dr/vesselfm/seg/inference.py
```

## License
Code in this repository is licensed under [GNU General Public License v3.0](LICENSE).