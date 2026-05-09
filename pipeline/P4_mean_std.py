#!/opt/conda/bin/python
"""
Source notebook: P4_mean_std.ipynb
Purpose: Compute mean and standard deviation statistics for dataset normalization.
Upstream inputs: Prepared ERA5, MERRA-2, and CERES-aligned training data.
Downstream outputs: Normalization statistics used during training and inference.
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
import xarray as xr
import numpy as np
import pandas as pd
import os
from tqdm import tqdm

# ---- Notebook cell 2: top-level definitions/configuration ----
path_save = r'/work10/boyang/LW_Clear_Sky_ML_Program/train_data/CERES/hour/2020/'
path_save_ERA5 = r'/work10/boyang/LW_Clear_Sky_ML_Program/train_data/ERA5/hour/2020/'
path_save_MERRA2 = r'/work10/boyang/LW_Clear_Sky_ML_Program/train_data/MERRA2/hour/2020/'
path_save_values = r'/work10/boyang/LW_Clear_Sky_ML_Program/train_data/'
aa_SSF = [txt for txt in os.listdir(path_save) if txt.endswith('.csv')]
aa_ERA = [txt for txt in os.listdir(path_save_ERA5) if txt.endswith('.nc')]
aa_MERRA2_aerosol = [txt for txt in os.listdir(path_save_MERRA2) if txt.endswith('.nc4')]

if RUN_AS_SCRIPT:
    aa_MERRA2_aerosol.sort(), aa_SSF.sort()

# ---- Notebook cell 4: top-level definitions/configuration ----
variables = ['t', 'q', 'o3', 'r']

if RUN_AS_SCRIPT:
    if not os.path.exists(path_save_values + 'mean_ERA5.csv'):
        df_mean = pd.DataFrame(columns=variables)
        df_mean.to_csv(path_save_values + 'mean_ERA5.csv', index=False)
        df_std = pd.DataFrame(columns=variables)
        df_std.to_csv(path_save_values + 'variance_ERA5.csv', index=False)

# ---- Notebook cell 5: top-level definitions/configuration ----
# No top-level definitions extracted from this cell.

if RUN_AS_SCRIPT:
    for i in tqdm(range(len(aa_ERA)), desc='Calculating for ERA5'):
        var_mean, var_variance = [], []
        ds_ERA5 = xr.open_dataset(path_save_ERA5+aa_ERA[i])
        for var in variables:
            ds_ERA5_var = ds_ERA5[var].to_numpy()
            mean = ds_ERA5_var.mean()
            variance = ds_ERA5_var.var()
            var_variance.append(variance)  # Store variance
            var_mean.append(mean)
        df_mean = pd.DataFrame([var_mean], columns=variables)
        df_mean.to_csv(path_save_values + 'mean_ERA5.csv', mode='a', header=False, index=False)
        df_variance = pd.DataFrame([var_variance], columns=variables)
        df_variance.to_csv(path_save_values + 'variance_ERA5.csv', mode='a', header=False, index=False)

# ---- Notebook cell 6: top-level definitions/configuration ----
variables = ['BCPHILIC', 'BCPHOBIC', 'DU001', 'DU002', 'DU003', 'DU004', 'DU005']

if RUN_AS_SCRIPT:
    if not os.path.exists(path_save_values + 'mean_MERRA2.csv'):
        df_mean = pd.DataFrame(columns=variables)
        df_mean.to_csv(path_save_values + 'mean_MERRA2.csv', index=False)
        df_std = pd.DataFrame(columns=variables)
        df_std.to_csv(path_save_values + 'variance_MERRA2.csv', index=False)

# ---- Notebook cell 7: top-level definitions/configuration ----
# No top-level definitions extracted from this cell.

if RUN_AS_SCRIPT:
    for i in tqdm(range(len(aa_MERRA2_aerosol)), desc='Calculating for MERRA2'):
        var_mean, var_variance = [], []
        ds_MERRA2 = xr.open_dataset(path_save_MERRA2+aa_MERRA2_aerosol[i])
        for var in variables:
            ds_MERRA2_var = ds_MERRA2[var].to_numpy()
            mean = ds_MERRA2_var.mean()
            variance = ds_MERRA2_var.var()
            var_variance.append(variance)  # Store variance
            var_mean.append(mean)
        df_mean = pd.DataFrame([var_mean], columns=variables)
        df_mean.to_csv(path_save_values + 'mean_MERRA2.csv', mode='a', header=False, index=False)
        df_variance = pd.DataFrame([var_variance], columns=variables)
        df_variance.to_csv(path_save_values + 'variance_MERRA2.csv', mode='a', header=False, index=False)

# ---- Notebook cell 8: top-level definitions/configuration ----
df_test = pd.read_csv(path_save + aa_SSF[0])
variables = df_test.columns.tolist()

if RUN_AS_SCRIPT:
    if not os.path.exists(path_save_values + 'mean_CERES.csv'):
        df_mean = pd.DataFrame(columns=df_test.columns)
        df_mean.to_csv(path_save_values + 'mean_CERES.csv', index=False)
        df_std = pd.DataFrame(columns=df_test.columns)
        df_std.to_csv(path_save_values + 'variance_CERES.csv', index=False)

# ---- Notebook cell 9: top-level definitions/configuration ----
# No top-level definitions extracted from this cell.

if RUN_AS_SCRIPT:
    df_SSF_var

# ---- Notebook cell 10: top-level definitions/configuration ----
# No top-level definitions extracted from this cell.

if RUN_AS_SCRIPT:
    for i in tqdm(range(len(aa_SSF)), desc='Calculating for CERES'):
        var_mean, var_variance = [], []
        df_SSF = pd.read_csv(path_save + aa_SSF[i])
        for var in variables:
            df_SSF_var = df_SSF[var].to_numpy()
            mean = df_SSF_var.mean()
            variance = df_SSF_var.var()
            var_variance.append(variance)  # Store variance
            var_mean.append(mean)
        df_mean = pd.DataFrame([var_mean], columns=variables)
        df_mean.to_csv(path_save_values + 'mean_CERES.csv', mode='a', header=False, index=False)
        df_variance = pd.DataFrame([var_variance], columns=variables)
        df_variance.to_csv(path_save_values + 'variance_CERES.csv', mode='a', header=False, index=False)


def main():
    """Notebook-export compatibility entrypoint."""
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
