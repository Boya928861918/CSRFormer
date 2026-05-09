import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch import Tensor

import math
from datetime import datetime, timedelta
from pathlib import Path
import numpy as np
import os
import re
import pandas as pd
import xarray as xr
import concurrent
from concurrent.futures import ThreadPoolExecutor, as_completed
import multiprocessing
import pickle
from tqdm import tqdm
from functools import lru_cache

class LightweightRadiationDataset(Dataset):
    def __init__(self, sample_index, init_args):
        """
        Initialize a lightweight dataset.
        :param sample_index: Pre-built sample index list.
        :param init_args: Dictionary containing all root-directory paths.
        """
        self.samples = sample_index
        self.parquet_root = Path(init_args['parquet_root'])
        self.era5_root = Path(init_args['era5_root'])
        self.merra2_root = Path(init_args['merra2_root'])

        self.ceres_cols = [
            "Lon_SSF", "Lat_SSF", "SZA_SSF", "RZA_SSF", "VZA_SSF", "SST", "AOD", "Clear_Frac", 
            "wind_U", "wind_V", "Solar_SSF", "date", "DayOfYear", 
            "TOA_SSF", "LW_upward_SSF"
        ]
        
        # This class is stateless and does not maintain complex caches
        # Each __getitem__ call reads files directly

    def __len__(self):
        return len(self.samples)
    
    @lru_cache(maxsize=64)
    def _get_ceres_df(self, ceres_path):
        """
        Cached parquet reader.
        Only read the parquet file when ceres_path is new and not already cached.
        """
        # Use usecols to read only required columns for better performance
        return pd.read_parquet(ceres_path)

    @lru_cache(maxsize=64)
    def _get_era5_ds(self, era5_path):
        """Cached ERA5 NetCDF reader."""
        return xr.open_dataset(era5_path)

    @lru_cache(maxsize=64)
    def _get_merra2_ds(self, merra2_path):
        """Cached MERRA-2 NetCDF reader."""
        return xr.open_dataset(merra2_path)

    def _get_row_by_index(self, df, row_idx, source_path):
        """
        Prefer treating row_idx as an original label index so non-contiguous filtered indices remain compatible.
        If the parquet index has been reset to a RangeIndex, fall back to positional indexing.
        """
        if row_idx in df.index:
            return df.loc[row_idx]
        if 0 <= row_idx < len(df):
            return df.iloc[row_idx]

        raise IndexError(
            f"row_index {row_idx} not found in {source_path}; "
            f"len(df)={len(df)}, index_range=({df.index.min()}, {df.index.max()})"
        )

    def _get_point_index_from_row(self, df, row_idx, source_path):
        """
        The ERA5/MERRA2 point dimension is stored by filtered parquet row position,
        rather than by the original parquet label index.
        """
        try:
            point_idx = df.index.get_loc(row_idx)
        except KeyError:
            raise IndexError(
                f"row_index {row_idx} not found in {source_path} when resolving point index"
            )

        if isinstance(point_idx, slice):
            if point_idx.stop - point_idx.start != 1:
                raise ValueError(
                    f"row_index {row_idx} in {source_path} maps to multiple rows via slice {point_idx}"
                )
            return point_idx.start

        if isinstance(point_idx, np.ndarray):
            if point_idx.size != 1:
                raise ValueError(
                    f"row_index {row_idx} in {source_path} maps to multiple rows: {point_idx}"
                )
            return int(point_idx.item())

        return int(point_idx)

    def _get_point_by_index(self, ds, row_idx, source_path):
        """
        Try positional sampling first to remain compatible with older data;
        if the point coordinate stores original label indices, fall back to sel.
        """
        point_size = ds.sizes.get("point")
        if point_size is not None and 0 <= row_idx < point_size:
            return ds.isel(point=row_idx)

        if "point" in ds.coords:
            point_values = ds["point"].values
            if row_idx in point_values:
                return ds.sel(point=row_idx)

        raise IndexError(
            f"row_index {row_idx} not found in {source_path}; "
            f"point_size={point_size}"
        )

    def _to_float(self, value, field_name, source_path, row_idx):
        """Explicitly cast scalar values that may have object dtype in parquet/xarray to float."""
        if isinstance(value, np.ndarray):
            if value.ndim != 0:
                raise ValueError(
                    f"{field_name} at row_index {row_idx} in {source_path} is not a scalar: "
                    f"shape={value.shape}"
                )
            value = value.item()

        try:
            return float(value)
        except (TypeError, ValueError):
            raise ValueError(
                f"{field_name} at row_index {row_idx} in {source_path} cannot be converted to float: "
                f"value={value!r}, type={type(value).__name__}"
            )

    def _extract_hour_value(self, date_value, source_path, row_idx):
        """Robustly extract the hour from date fields stored as strings, integers, or floats."""
        if isinstance(date_value, np.ndarray):
            if date_value.ndim != 0:
                raise ValueError(
                    f"date at row_index {row_idx} in {source_path} is not a scalar: "
                    f"shape={date_value.shape}"
                )
            date_value = date_value.item()

        if isinstance(date_value, (int, np.integer)):
            date_str = str(date_value)
        elif isinstance(date_value, (float, np.floating)):
            date_str = str(int(date_value))
        else:
            date_str = str(date_value)

        digits = "".join(ch for ch in date_str if ch.isdigit())
        if len(digits) < 2:
            raise ValueError(
                f"date at row_index {row_idx} in {source_path} does not contain a valid hour: "
                f"value={date_value!r}"
            )

        return float(digits[-2:])

    def _stack_vertical_vars(self, ds_point, var_names, source_path):
        """
        Match the main dataloader behavior: fill missing variables with zeros instead of raising immediately.
        """
        level_dim = None
        for candidate in ("lev", "pressure_level"):
            if candidate in ds_point.dims:
                level_dim = candidate
                break

        if level_dim is None:
            raise ValueError(f"Cannot determine vertical dimension for {source_path}: dims={ds_point.dims}")

        level_size = int(ds_point.sizes[level_dim])
        data = []
        for var in var_names:
            if var in ds_point:
                data.append(ds_point[var].values)
            else:
                data.append(np.zeros(level_size, dtype=np.float32))
        return np.stack(data, axis=-1)
    
    def __getitem__(self, idx):
        sample_info = self.samples[idx]

        # Read paths and row index directly from sample_info
        ceres_path = sample_info["ceres_path"]
        era5_path = sample_info["era5_path"]
        merra2_path = sample_info["merra2_path"]
        row_idx = sample_info["row_index"]

        # --- Load planar data (now via cache) ---
        df = self._get_ceres_df(ceres_path)
        row = self._get_row_by_index(df, row_idx, ceres_path)
        point_idx = sample_info.get("point_index")
        if point_idx is None:
            point_idx = self._get_point_index_from_row(df, row_idx, ceres_path)
        hour_value = self._extract_hour_value(row["date"], ceres_path, row_idx)
        planar = torch.tensor([
            self._to_float(row["Lon_SSF"], "Lon_SSF", ceres_path, row_idx),
            self._to_float(row["Lat_SSF"], "Lat_SSF", ceres_path, row_idx),
            self._to_float(row["SZA_SSF"], "SZA_SSF", ceres_path, row_idx),
            self._to_float(row["RZA_SSF"], "RZA_SSF", ceres_path, row_idx),
            self._to_float(row["VZA_SSF"], "VZA_SSF", ceres_path, row_idx),
            self._to_float(row["SST"], "SST", ceres_path, row_idx),
            self._to_float(row["AOD"], "AOD", ceres_path, row_idx),
            self._to_float(row["Clear_Frac"], "Clear_Frac", ceres_path, row_idx),
            self._to_float(row["wind_U"], "wind_U", ceres_path, row_idx),
            self._to_float(row["wind_V"], "wind_V", ceres_path, row_idx),
            self._to_float(row["Solar_SSF"], "Solar_SSF", ceres_path, row_idx),
            hour_value,
            self._to_float(row["DayOfYear"], "DayOfYear", ceres_path, row_idx)
        ], dtype=torch.float32)
        targets = torch.tensor([
            self._to_float(row["TOA_SSF"], "TOA_SSF", ceres_path, row_idx),
            self._to_float(row["LW_upward_SSF"], "LW_upward_SSF", ceres_path, row_idx)
        ], dtype=torch.float32)

        # --- Load ERA5 vertical data (now via cache) ---
        ds_era5 = self._get_era5_ds(era5_path)

        era5_point = self._get_point_by_index(ds_era5, point_idx, era5_path).rename({'pressure_level': 'lev'})
        era5_vertical = self._stack_vertical_vars(era5_point, ['t', 'q', 'o3', 'r'], era5_path)

        # --- Load MERRA-2 vertical data (now via cache) ---
        ds_merra2 = self._get_merra2_ds(merra2_path)

        merra2_point = self._get_point_by_index(ds_merra2, point_idx, merra2_path)
        merra2_vertical = self._stack_vertical_vars(
            merra2_point,
            ['BCPHILIC', 'BCPHOBIC', 'DU001', 'DU002', 'DU003', 'DU004', 'DU005'],
            merra2_path,
        )

        del df, ds_era5, ds_merra2

        return {
            "planar": planar,
            "era5_vertical": torch.from_numpy(era5_vertical).float(),
            "merra2_vertical": torch.from_numpy(merra2_vertical).float(),
            "targets": targets
        }
