# Run Order

1. `pipeline/P1_CERES_slice.py`
   Slice CERES SSF files into footprint-level subsets.
2. `pipeline/P2_MERRA2_1H_interpolate.py`
   Interpolate MERRA-2 aerosol data to hourly resolution.
3. `pipeline/P2_exclude_cloud_containmation_optimized.py`
   Apply cloud-contamination filtering.
4. `pipeline/P2_stack_train_data_all.py`
   Assemble training tables.
5. `pipeline/P3_CERES_Reanalysis_match.py`
   Match CERES with ERA5, MERRA-2, and SST data.
6. `pipeline/P3_create_Dataloader_index.py`
   Build cached sample indices.
7. `pipeline/P4_create_LMDB_dataset.py`
   Create LMDB datasets.
8. `pipeline/P4_mean_std.py`
   Compute normalization statistics.
9. `pipeline/P5_constrain_model_train.py`
   Train the canonical constrained model.
10. `pipeline/P6_model_test.py`
   Evaluate the trained model and export predictions.
11. `pipeline/P7_apply_to_allsky.py`
   Apply the trained model to all-sky samples.
12. `pipeline/P8_input_importance.py`
   Run the input-importance analysis.
