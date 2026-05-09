#!/opt/conda/bin/python
"""
Source notebook: P2_MERRA2_1H_interpolate.ipynb
Purpose: Interpolate MERRA-2 aerosol fields from coarse temporal resolution to hourly files.
Upstream inputs: Original MERRA-2 aerosol NetCDF files.
Downstream outputs: Hourly interpolated MERRA-2 files for CERES matching.
External data locations: This script keeps the original hard-coded paths from the notebook export.
"""

from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
LIB_DIR = ROOT_DIR / "lib"
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

RUN_AS_SCRIPT = __name__ == "__main__"


# ---- Notebook cell 1: top-level definitions/configuration ----
import os
import pandas as pd
import xarray as xr
import numpy as np
from tqdm import tqdm
import multiprocessing
from datetime import datetime, timedelta

# ---- Notebook cell 2: top-level definitions/configuration ----
path_MERRA2_aerosol = r'/work7/share/MERRA-2/inst3_3d_aer_Nv/2021/'
path_save = r'/work10/boyang/MERRA2_profile/hourly_1H/2021/'
aa_MERRA2_aerosol = [txt for txt in os.listdir(path_MERRA2_aerosol) if txt.endswith('.nc4')]

if RUN_AS_SCRIPT:
    if not os.path.exists(path_save):
        os.makedirs(path_save)
    aa_MERRA2_aerosol.sort()

# ---- Notebook cell 3: top-level definitions/configuration ----
def func_MERRA2_1H_interpolate(item):
    import dask
    if os.path.exists(path_save + aa_MERRA2_aerosol[item]):
        return None
    date_str = aa_MERRA2_aerosol[item].split('.')[-2]
    current_date = datetime.strptime(date_str, '%Y%m%d')
    next_date = current_date + timedelta(days=1)
    next_date_str = next_date.strftime('%Y%m%d')

    next_day_filename = None

    for fname in aa_MERRA2_aerosol:
        if f".{next_date_str}." in fname:
            next_day_filename = fname
            break

    if next_day_filename is None:
        return f"Skipped (next day file for {next_date_str} not found)"

    ds_MERRA = xr.open_dataset(path_MERRA2_aerosol + aa_MERRA2_aerosol[item], chunks='auto')

    # Open only the next file, select the first time step, and load it into memory immediately
    # Because only one time step is used, the memory footprint stays small
    with xr.open_dataset(path_MERRA2_aerosol + next_day_filename) as ds_temp:
        next_timestep = ds_temp.isel(time=0).load()

    # Concatenate the chunked data with the small array already loaded into memory
    ds_MERRA_test_merge = xr.concat([ds_MERRA, next_timestep.expand_dims('time')], dim='time')

    ds_MERRA.close() # Close the file handle promptly

    del ds_MERRA, next_timestep

    ds_MERRA_test_hourly = ds_MERRA_test_merge.resample(time='1H').interpolate('linear')

    del ds_MERRA_test_merge

    for var in ds_MERRA_test_hourly.data_vars:
        if ds_MERRA_test_hourly[var].dtype == np.float64:
            ds_MERRA_test_hourly[var] = ds_MERRA_test_hourly[var].astype(np.float32)
            
    ds_MERRA_test_hourly = ds_MERRA_test_hourly.drop_isel(time=-1)
    
    encoding_zlib = {var: {'zlib': True, 'complevel': 5} for var in ds_MERRA_test_hourly.data_vars}

    ds_MERRA_test_hourly.to_netcdf(path_save + aa_MERRA2_aerosol[item], mode='w', format='NETCDF4', encoding=encoding_zlib)

    del ds_MERRA_test_hourly
    return 0

# ---- Notebook cell 4: top-level definitions/configuration ----
import dask

if RUN_AS_SCRIPT:
    dask.config.set(scheduler='single-threaded')

# ---- Notebook cell 5: top-level definitions/configuration ----
ds_test = xr.open_dataset(path_MERRA2_aerosol + aa_MERRA2_aerosol[0])

# ---- Notebook cell 6: top-level definitions/configuration ----
# No top-level definitions extracted from this cell.

if RUN_AS_SCRIPT:
    ds_test

# ---- Notebook cell 7: top-level definitions/configuration ----
pool = multiprocessing.Pool(processes=24)

if RUN_AS_SCRIPT:
    with tqdm(total=len(aa_MERRA2_aerosol)-1) as pbar:
        for result in pool.imap_unordered(func_MERRA2_1H_interpolate, range(len(aa_MERRA2_aerosol)-1)):
            if result and "Error" in result:
                print(result) # Print the error message
            pbar.update()
    pool.close()
    pool.join()


def main():
    """Notebook-export compatibility entrypoint."""
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
