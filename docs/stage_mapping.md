# Stage Mapping

| Packaged script | Source file | Role |
| --- | --- | --- |
| pipeline/P4_create_LMDB_dataset.py | P4_create_LMDB_dataset.py | Build LMDB training datasets from prepared CERES, ERA5, and MERRA-2 inputs. |
| pipeline/P5_constrain_model_train.py | P5_constrain_model_train.py | Train the main constrained CSRFormer model used for evaluation and inference. |
| pipeline/P1_CERES_slice.py | P1_CERES_slice.ipynb | Slice CERES SSF source files and export footprint-level parquet subsets. |
| pipeline/P2_MERRA2_1H_interpolate.py | P2_MERRA2_1H_interpolate.ipynb | Interpolate MERRA-2 aerosol fields from coarse temporal resolution to hourly files. |
| pipeline/P2_exclude_cloud_containmation_optimized.py | P2_exclude_cloud_containmation_optimized.ipynb | Filter CERES samples to reduce cloud contamination and align quality flags. |
| pipeline/P2_stack_train_data_all.py | P2_stack_train_data_all.ipynb | Stack matched variables into the training-table format used downstream. |
| pipeline/P3_CERES_Reanalysis_match.py | P3_CERES_Reanalysis_match.ipynb | Match CERES footprints with ERA5, MERRA-2, and SST products. |
| pipeline/P3_create_Dataloader_index.py | P3_create_Dataloader_index.ipynb | Create cached sample indices for efficient dataloader construction. |
| pipeline/P4_mean_std.py | P4_mean_std.ipynb | Compute mean and standard deviation statistics for dataset normalization. |
| pipeline/P6_model_test.py | P6_model_test.ipynb | Evaluate trained CSRFormer checkpoints and export test/validation predictions. |
| pipeline/P7_apply_to_allsky.py | P7_apply_to_allsky.ipynb | Apply the trained model to all-sky samples and export prediction products. |
| pipeline/P8_input_importance.py | P8_input_importance.ipynb | Estimate feature importance and sensitivity diagnostics for the trained model. |

## Intentionally omitted non-mainline notebooks

- `P2_exclude_cloud_containmation.ipynb`: superseded by the optimized variant.
- `P4_TEMP_create_LMDB_dataset.ipynb`: temporary/debug workflow, not kept as the mainline submission path.
- `P5_model_train.ipynb`: older or alternate training path; `P5_constrain_model_train.py` is the canonical training script.
