# Environment Notes

The submission package keeps the original project logic and therefore expects a scientific Python environment with most of the following packages available:

- numpy
- pandas
- xarray
- scipy
- pyarrow
- netCDF4
- matplotlib
- cartopy
- tqdm
- cdsapi
- pyhdf
- torch
- accelerate
- scikit-learn
- lmdb
- msgpack
- msgpack-numpy

The original workflow also assumes access to external datasets such as ERA5, MERRA-2, NOAA SST, CERES SSF, and model checkpoints under the absolute paths retained in the scripts.
