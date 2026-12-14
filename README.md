[![Paper DOI](https://img.shields.io/badge/DOI-10.5194%2Fessd--18--9571--2026-blue)](https://doi.org/10.5194/essd-18-9571-2026)
[![Dataset DOI](https://img.shields.io/badge/Dataset-Zenodo-orange)](https://doi.org/10.5281/zenodo.20091885)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

# CSRFormer

**An Instantaneous Global-Ocean Clear-Sky Radiative Flux Dataset Derived from CERES**

## Overview

CSRFormer (Clear-Sky Radiation Transformer) is a physically constrained deep-learning framework designed to reconstruct instantaneous top-of-atmosphere (TOA) clear-sky shortwave (SW) and longwave (LW) radiative fluxes over the global ocean.

The model integrates atmospheric profiles from ERA5, aerosol properties from MERRA-2, sea surface temperature from NOAA OISST, and auxiliary information from CERES SSF. By combining vertically resolved atmospheric information with physical constraints, CSRFormer provides clear-sky radiative flux estimates matched to the CERES Aqua satellite overpass time, supporting instantaneous Cloud Radiative Effect (CRE) analyses.

This repository provides the source code associated with the manuscript published in Earth System Science Data (ESSD). The main workflow is organized into runnable Python scripts covering data preprocessing, spatiotemporal collocation, dataset construction, model training, evaluation, all-sky inference, and input feature importance analysis.

## Dataset Availability

The CSRFormer clear-sky radiative flux dataset is publicly available on Zenodo:

- **Dataset version:** v2
- **Temporal coverage:** 2018–2020
- **Spatial coverage:** Global ocean
- **Spatial sampling:** CERES SSF footprint scale (approximately 20 km at nadir)
- **Data format:** NetCDF
- **Dataset DOI:** https://doi.org/10.5281/zenodo.20091885

Version 2 of the dataset incorporates band-specific training-domain quality control (QC) flags introduced during the peer-review process. These flags provide information on the degree of training-data support for the corresponding atmospheric conditions and are not calibrated estimates of prediction uncertainty.

The dataset and the source code are maintained as separate research outputs.

## Repository Structure

- `pipeline/`: Main runnable Python scripts representing the canonical CSRFormer workflow.
- `lib/`: Supporting modules and utility functions required by the pipeline.
- `docs/`: Documentation of processing stages, input/output specifications, and environment guidance.
- `run_order.md`: Recommended execution order of the pipeline scripts.
- `environment_notes.md`: Dependencies and guidance for configuring the runtime environment.

## Workflow

The CSRFormer workflow is organized into eight main stages.

| Stage | Script | Description |
|---|---|---|
| P1 | `P1_CERES_slice.py` | CERES SSF data preprocessing |
| P2 | `P2_MERRA2_1H_interpolate.py` | Temporal interpolation of MERRA-2 fields |
| P2 | `P2_exclude_cloud_containmation_optimized.py` | Clear-sky sample screening and cloud-contamination filtering |
| P2 | `P2_stack_train_data_all.py` | Preparation and aggregation of training samples |
| P3 | `P3_CERES_Reanalysis_match.py` | Spatiotemporal collocation of CERES footprints with auxiliary datasets |
| P3 | `P3_create_Dataloader_index.py` | Generation of data-loading indices |
| P4 | `P4_create_LMDB_dataset.py` | Construction of LMDB datasets |
| P4 | `P4_mean_std.py` | Calculation of normalization statistics |
| P5 | `P5_constrain_model_train.py` | Training of the physically constrained CSRFormer model |
| P6 | `P6_model_test.py` | Model testing and performance evaluation |
| P7 | `P7_apply_to_allsky.py` | Application of CSRFormer to all-sky CERES footprints |
| P8 | `P8_input_importance.py` | Permutation-based input feature importance analysis |

## Getting Started

Before running the pipeline:

1. Obtain the required input datasets from their original data providers.
2. Configure the Python environment according to `environment_notes.md`.
3. Update the input and output paths in the relevant scripts to match your local computing environment.
4. Follow the recommended execution order provided in `run_order.md`.
5. Refer to the documentation in `docs/` for stage-specific input and output requirements.

The workflow is designed for large-scale satellite and reanalysis datasets. Computational and storage requirements depend on the temporal coverage and volume of the input data.

## Input Datasets

The main input and reference datasets used in this study include:

- CERES Single Scanner Footprint (SSF)
- CERES Cloud Radiative Swath (CRS)
- CERES SYN1deg
- ERA5 reanalysis
- MERRA-2 reanalysis
- NOAA Optimum Interpolation Sea Surface Temperature (OISST)
- MODIS MYD06_L2

These third-party datasets are distributed by their respective data providers and remain subject to their original terms of use.

## Software Release

- **Software version:** v1.0.0
- **Associated dataset version:** v2

This is the first official software release of CSRFormer associated with the revised ESSD manuscript. The software is versioned independently of the radiative flux dataset.

## Citation

If you use CSRFormer or its associated dataset in your research,
please cite the following publication and the corresponding
dataset or source code, as appropriate.

### Paper

Zheng, B., Zhu, Y., Cao, Y., Huang, K.-E., Liu, J.,
Wang, Y., Shi, J., Wei, Y., Rosenfeld, D., Zhou, C.,
and Wang, M.: CSRFormer: an instantaneous global-ocean
clear-sky radiative flux dataset derived from CERES,
Earth Syst. Sci. Data, 18, 9571–9605,
https://doi.org/10.5194/essd-18-9571-2026, 2026.

### BibTeX

```bibtex
@article{zheng2026csrformer,
  author    = {Zheng, B. and Zhu, Y. and Cao, Y. and
               Huang, K.-E. and Liu, J. and Wang, Y. and
               Shi, J. and Wei, Y. and Rosenfeld, D. and
               Zhou, C. and Wang, M.},
  title     = {{CSRFormer}: an instantaneous global-ocean
               clear-sky radiative flux dataset derived
               from {CERES}},
  journal   = {Earth System Science Data},
  volume    = {18},
  number    = {12},
  pages     = {9571--9605},
  year      = {2026},
  publisher = {Copernicus Publications},
  doi       = {10.5194/essd-18-9571-2026},
  url       = {https://essd.copernicus.org/articles/18/9571/2026/}
}
```

### Dataset

Zheng, B., Zhu, Y., Cao, Y., Huang, K.-E., Liu, J.,
Wang, Y., Shi, J., Wei, Y., Rosenfeld, D., Zhou, C.,
and Wang, M.: CSRFormer: An Instantaneous Global-ocean
Clear-sky Radiative Flux Dataset Derived From CERES,
Zenodo [data set], Version 2,
https://doi.org/10.5281/zenodo.20091885, 2026.

### Source Code

Zheng, B.: CSRFormer: Source code for reconstructing
instantaneous global-ocean clear-sky radiative fluxes,
GitHub [code],
https://github.com/Boya928861918/CSRFormer, 2026.

Machine-readable citation metadata is available in
[CITATION.cff](CITATION.cff).


## License

The source code in this repository is distributed under the MIT License. See the `LICENSE` file for details.

The associated radiative flux dataset is distributed separately through Zenodo under the license specified in its dataset record.

## Acknowledgements

We acknowledge the CERES, ERA5, MERRA-2, NOAA OISST, and MODIS teams for providing the datasets used in this study.
