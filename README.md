# submit_CODE

This package reorganizes the main CSRFormer workflow into runnable Python scripts for code submission.
It preserves the current pipeline logic while packaging the canonical P1-P8 stages and the helper modules they depend on.

## Layout

- `pipeline/`: main runnable scripts representing the canonical workflow
- `lib/`: required helper modules copied from the original project
- `docs/`: stage mapping, I/O notes, and environment guidance
- `run_order.md`: recommended execution order
- `environment_notes.md`: dependency notes for reproducing the runtime environment

## Canonical stage scripts

- `P1_CERES_slice.py`
- `P2_MERRA2_1H_interpolate.py`
- `P2_exclude_cloud_containmation_optimized.py`
- `P2_stack_train_data_all.py`
- `P3_CERES_Reanalysis_match.py`
- `P3_create_Dataloader_index.py`
- `P4_create_LMDB_dataset.py`
- `P4_mean_std.py`
- `P5_constrain_model_train.py`
- `P6_model_test.py`
- `P7_apply_to_allsky.py`
- `P8_input_importance.py`

## Important note

The packaged scripts intentionally retain the original hard-coded external data and model paths from the source notebooks/scripts.
Update those paths only if your submission environment uses different storage locations.
