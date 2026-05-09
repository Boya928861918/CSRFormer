# Input and Output Notes

## Preprocessing stages

- `P1_*`: slice CERES SSF data into manageable parquet subsets.
- `P2_*`: prepare hourly MERRA-2 fields, cloud-screened CERES subsets, and stacked training tables.
- `P3_*`: match CERES footprints with ERA5, MERRA-2, SST, and build cached sample indices.
- `P4_*`: convert prepared data into LMDB datasets and normalization statistics.

## Model stages

- `P5_*`: train the constrained CSRFormer model and save checkpoints/logs.
- `P6_*`: evaluate model performance and export prediction files.
- `P7_*`: apply the trained model to all-sky data and generate downstream products.
- `P8_*`: compute feature-importance and sensitivity diagnostics.

The exact input and output locations remain the same as in the original notebooks/scripts and are encoded as absolute paths inside the packaged scripts.
