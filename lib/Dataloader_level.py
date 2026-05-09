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
from concurrent.futures import ThreadPoolExecutor, as_completed, ProcessPoolExecutor
import multiprocessing
import pickle
from tqdm import tqdm

class CERESRadiationDataset(Dataset):
    
    def __init__(self, parquet_root, era5_root, merra2_root, start_date, end_date, Clear_Frac=99.9, cache_size=512, create_index=False):
        """
        Args:
            parquet_root: CERES平面数据parquet目录
            era5_root: ERA5廓线nc文件目录
            merra2_root: MERRA-2廓线nc文件目录
            start_date: 起始日期 (格式: "20190101")
            end_date: 结束日期 (格式: "20191231")
        """
        self.parquet_root = Path(parquet_root)
        self.era5_root = Path(era5_root)
        self.merra2_root = Path(merra2_root)
        self.Clear_Frac = Clear_Frac
        
        # Step 1: create the time index
        self.start_date = start_date
        self.end_date = end_date
        self.date_range = self._create_date_range(start_date, end_date)
        
        # Step 2: build file indices
        self.ceres_files = self._find_files(self.parquet_root, r"CERES_SST_AOD_(\d{10})\.parquet")
        if start_date[:4] == '2021':
            self.era5_files = self._find_files(self.era5_root, r"ERA5_plevel2021_(\d{4})_(\d{2})_(\d{2})_(\d{2})\.nc")
        else:
            self.era5_files = self._find_files(self.era5_root, r"ERA5_pressure_levels_(\d{4})_(\d{2})_(\d{2})_(\d{2})\.nc")
        self.merra2_files = self._find_files(self.merra2_root, r"MERRA2_\d+\.inst3_3d_aer_Nv\.(\d{10})\.nc4")
        
        # Step 3: create the sample index
        self.create_index = create_index  # 是否创建索引文件
        self.samples = self._create_sample_index()

        # Add the caching system
        self.ceres_cache = {}
        self.era5_cache = {}
        self.merra2_cache = {}
        self.cache_size = cache_size  # 缓存
        
        # Group sample indices by file
        self._group_samples_by_file()
        
        # Step 4: preload file metadata

        self.transform = None  # 转换函数


        
    def _create_date_range(self, start, end):
        """生成日期范围"""
        start_dt = datetime.strptime(start, "%Y%m%d")
        end_dt = datetime.strptime(end, "%Y%m%d")
        dates = []
        current_dt = start_dt
        while current_dt <= end_dt:
            dates.append(current_dt)
            current_dt += timedelta(days=1)
        return dates
    
    def _find_files(self, directory, pattern):
        """查找匹配模式的文件并构建映射"""
        files = {}
        pattern = re.compile(pattern)
        
        for file_path in directory.glob("*"):
            if match := pattern.match(file_path.name):
                # Handle CERES filename: CERES_SST_AOD_2019010100.parquet
                if "CERES" in pattern.pattern:
                    timestamp = match.group(1)
                    key = timestamp
                
                # Handle ERA5 filename: ERA5_pressure_levels_2019_01_01_00.nc
                elif "ERA5" in pattern.pattern:
                    year, month, day, hour = match.groups()
                    key = f"{year}{month}{day}{hour}"
                
                # Handle MERRA-2 filename: MERRA2_400.inst3_3d_aer_Nv.2019010100.nc4
                elif "MERRA2" in pattern.pattern:
                    key = match.group(1)
                
                files[key] = file_path
        return files
    
    def _create_sample_index(self):
        samples = []
        """创建样本索引列表"""
        cache_file = f"/work10/boyang/LW_Clear_Sky_ML_Program/dataloader/sample_index_cache_{self.start_date}_{self.end_date}_{self.Clear_Frac}.pkl"
        if os.path.exists(cache_file) and not self.create_index:
            print(f"加载缓存样本索引: {cache_file}")
            with open(cache_file, 'rb') as f:
                return pickle.load(f)
        tasks = []
        
        for date in self.date_range:
            for hour in range(0, 24):
                time_key = date.strftime("%Y%m%d") + f"{hour:02d}"
                
                # Check whether all required files exist
                try:
                    ceres_path = self.ceres_files.get(time_key)
                    era5_path = self.era5_files.get(time_key)
                    merra2_path = self.merra2_files.get(time_key)
                except:
                    print("CERES/ERA/MERRA2存在文件缺失！")
                if ceres_path and era5_path and merra2_path:
                    tasks.append({
                        "time_key": time_key,
                        "ceres_path": ceres_path,
                        "era5_path": era5_path,
                        "merra2_path": merra2_path
                    })
        print(f"Found {len(tasks)} 个时间键任务")

        # Process in batches
        batch_size = 128
        total_batches = (len(tasks) + batch_size - 1) // batch_size
        retry_queue = []
        with tqdm(total=total_batches, desc="处理批次") as pbar:
            with ProcessPoolExecutor(max_workers=128) as executor:
                for i in range(0, len(tasks), batch_size):
                    batch_tasks = tasks[i:i+batch_size]
                    futures = {executor.submit(self._process_time_key, task): task for task in batch_tasks}

                    for future in as_completed(futures):
                        try:
                            # time_samples = future.result()
                            # samples.extend(time_samples)
                            samples.extend(future.result())
                        except IOError as e:  # 专门捕获I/O错误
                            print(f"I/O错误: {task['time_key']}, 加入重试队列")
                            retry_queue.append(task)
                        except Exception as e:
                            task = futures[future]
                            print(f"Error processing time key {task['time_key']} 出错: {e}")
                    pbar.update(1)
                    pbar.set_postfix({"样本数": len(samples)})
        if retry_queue:
            print(f"开始重试 {len(retry_queue)} 个失败任务")
            
            # Create the retry progress bar
            with tqdm(total=len(retry_queue), desc="重试失败任务") as retry_pbar:
                with ProcessPoolExecutor(max_workers=32) as retry_executor:
                    # Submit retry tasks
                    retry_futures = {
                        retry_executor.submit(self._process_time_key, task): task 
                        for task in retry_queue
                    }
                    
                    # Process retry results
                    retry_completed = 0
                    retry_failed = []
                    
                    for future in as_completed(retry_futures):
                        task = retry_futures[future]
                        try:
                            time_samples = future.result()
                            samples.extend(time_samples)
                            retry_completed += 1
                            retry_pbar.update(1)
                            retry_pbar.set_postfix({
                                "成功": retry_completed,
                                "失败": len(retry_failed),
                                "总数": len(retry_queue)
                            })
                        except IOError as e:
                            print(f"重试失败(IO错误): {task['time_key']} - {e}")
                            retry_failed.append(task)
                            retry_pbar.update(1)
                        except Exception as e:
                            print(f"重试失败(其他错误): {task['time_key']} - {e}")
                            retry_failed.append(task)
                            retry_pbar.update(1)
            
            # Report retry results
            success_rate = retry_completed / len(retry_queue) * 100
            print(f"重试完成: 成功 {retry_completed}/{len(retry_queue)} ({success_rate:.1f}%)")
            
            # Handle tasks that failed twice
            if retry_failed:
                print(f"仍有 {len(retry_failed)} 个任务失败:")
                for task in retry_failed:
                    print(f"  - {task['time_key']}")
                
                # Save the list of failed tasks
                failure_log = f"/work10/boyang/failed_tasks_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
                with open(failure_log, 'w') as f:
                    for task in retry_failed:
                        f.write(f"{task['time_key']}\n")
                print(f"失败任务列表已保存至: {failure_log}")

        print(f"总样本数: {len(samples)}")
        try:
            with open(cache_file, "wb") as f:
                pickle.dump(samples, f)
            print(f"样本索引已保存到缓存: {cache_file}")
        except Exception as e:
            print(f"保存缓存失败: {e}")
        return samples
    
    def _process_time_key(self, task):
        """处理单个时间键的任务"""
        samples = []
        ceres_path = task["ceres_path"]
        if self.Clear_Frac > 90:
            columns_to_check_nan = [
            "Lon_SSF", "Lat_SSF", "SZA_SSF", "RZA_SSF", "VZA_SSF", "SST", "AOD", 
            "Clear_Frac", "wind_U", "wind_V", "Solar_SSF", 
            "TOA_SSF", "LW_upward_SSF", 'modis_is_cloudy', 'sunglint_flag_nearest'
            ]
        else:
            columns_to_check_nan = [
            "Lon_SSF", "Lat_SSF", "SZA_SSF", "RZA_SSF", "VZA_SSF", "SST", "AOD", 
            "Clear_Frac", "wind_U", "wind_V", "Solar_SSF", 
            "TOA_SSF", "LW_upward_SSF"]
        try:
            df = pd.read_parquet(ceres_path)
            df = df[columns_to_check_nan]  # 只保留需要检查NaN的列
            df = df.dropna()
            df["Lat_SSF"] = df["Lat_SSF"].astype(np.float32)
            df["Lon_SSF"] = df["Lon_SSF"].astype(np.float32)
            df["Clear_Frac"] = df["Clear_Frac"].astype(np.float64)
            if self.Clear_Frac > 90:
                mask = (df["Clear_Frac"] >= self.Clear_Frac) & (df["Lat_SSF"] >= -60) & (df["Lat_SSF"] <= 60) & (df['sunglint_flag_nearest'] == 1)
                    #  & (df['modis_is_cloudy'] == False) \
                    
            else:
                mask = (df["Clear_Frac"] >= self.Clear_Frac) & (df["Lat_SSF"] >= -60) & (df["Lat_SSF"] <= 60)
            df = df[mask]
            return [{"ceres_path": ceres_path,
                    "era5_path": task["era5_path"],
                    "merra2_path": task["merra2_path"],
                    "lon": row["Lon_SSF"],
                    "lat": row["Lat_SSF"],
                    "row_index": idx,
                    "point_index": point_idx,
                    "time_key": task["time_key"]} for point_idx, (idx, row) in enumerate(df.iterrows())]

                    #     "ceres_path": ceres_path,
                    #     "era5_path": task["era5_path"],
                    #     "merra2_path": task["merra2_path"],
                    #     "lon": row["Lon_SSF"],
                    #     "lat": row["Lat_SSF"],
                    #     "row_index": idx,
                    #     "time_key": task["time_key"]
                    # })
                # else:
                #     # print(f"跳过包含NaN值的行: {ceres_path}, 行索引: {idx}")
        except Exception as e:
            print(f"加载parquet文件出错 {ceres_path}: {e}")
            return []
        
    def _get_row_by_index(self, df, row_idx, source_path):
        """
        sample_index 里保存的 row_index 可能是过滤前保留下来的原始标签索引，
        这里优先按标签取值，避免把标签误当作 iloc 位置索引。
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
        ERA5/MERRA2 的 point 维对应过滤后 parquet 的行位置，而不是 parquet 标签索引。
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
        先兼容旧的按位置索引逻辑；如果 point 坐标保存了原始标签索引，再退回到 sel。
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

    
    def _has_nan_values(self, row):
        """检查parquet行中是否包含NaN值"""
        columns_to_check = [
            "Lon_SSF", "Lat_SSF", "SZA_SSF", "RZA_SSF", "VZA_SSF", "SST", "AOD", 
            "Clear_Frac", "wind_U", "wind_V", "Solar_SSF", 
            "TOA_SSF", "LW_upward_SSF"
        ]
        
        for col in columns_to_check:
            if pd.isna(row[col]):
                if (col == "RZA_SSF") or (col == "VZA_SSF"):
                    print("VZA或RZA存在nan值")
                return True
        return False

    def _group_samples_by_file(self):
        """按文件分组样本索引以提高效率"""
        self.ceres_file_groups = {}
        self.era5_file_groups = {}
        self.merra2_file_groups = {}
        
        # Group CERES files
        for idx, sample in enumerate(self.samples):
            ceres_path = sample["ceres_path"]
            if ceres_path not in self.ceres_file_groups:
                self.ceres_file_groups[ceres_path] = []
            self.ceres_file_groups[ceres_path].append((idx, sample["row_index"]))
        
        # Group ERA5 files
        for idx, sample in enumerate(self.samples):
            era5_path = sample["era5_path"]
            if era5_path not in self.era5_file_groups:
                self.era5_file_groups[era5_path] = []
            self.era5_file_groups[era5_path].append((idx, sample["row_index"]))
        
        # Group MERRA-2 files
        for idx, sample in enumerate(self.samples):
            merra2_path = sample["merra2_path"]
            if merra2_path not in self.merra2_file_groups:
                self.merra2_file_groups[merra2_path] = []
            self.merra2_file_groups[merra2_path].append((idx, sample["row_index"]))
        
        # Preload metadata for all files
    
    def _preload_file_metadata(self):
        """Preload metadata for all files into memory."""
        print("Preloading file metadata...")

        max_workers = 64
        
        # CERES file metadata - multithreaded loading
        ceres_paths = list(self.ceres_file_groups.keys())[:self.cache_size]
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit all loading tasks
            futures = {executor.submit(self._load_ceres_file, path): path for path in ceres_paths}
            
            # Show progress with tqdm
            for future in tqdm(concurrent.futures.as_completed(futures), 
                            total=len(futures),
                            desc="Loading CERES metadata"):
                path = futures[future]
                try:
                    future.result()  # Ensure the task completes
                except Exception as e:
                    print(f"Error loading CERES file {path}: {e}")
        
        # ERA5 file metadata - multithreaded loading
        era5_paths = list(self.era5_file_groups.keys())[:self.cache_size]
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(self._load_era5_file, path): path for path in era5_paths}
            
            for future in tqdm(concurrent.futures.as_completed(futures), 
                            total=len(futures),
                            desc="Loading ERA5 metadata"):
                path = futures[future]
                try:
                    future.result()
                except Exception as e:
                    print(f"Error loading ERA5 file {path}: {e}")
        
        # MERRA-2 file metadata - multithreaded loading
        merra2_paths = list(self.merra2_file_groups.keys())[:self.cache_size]
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(self._load_merra2_file, path): path for path in merra2_paths}
            
            for future in tqdm(concurrent.futures.as_completed(futures), 
                            total=len(futures),
                            desc="Loading MERRA-2 metadata"):
                path = futures[future]
                try:
                    future.result()
                except Exception as e:
                    print(f"Error loading MERRA-2 file {path}: {e}")        

        # # CERES file metadata
        # n = 0
        #     n += 1
        
        # # ERA5 file metadata
        # n = 0
        #     n += 1
        
        # # MERRA-2 file metadata
        # n = 0
        #     n += 1
    
    def _load_ceres_file(self, ceres_path):
        """Load a CERES file into the cache."""
        if ceres_path in self.ceres_cache:
            return self.ceres_cache[ceres_path]
        
        try:
            df = pd.read_parquet(ceres_path)
            self.ceres_cache[ceres_path] = df
            
            # Cache management
            if len(self.ceres_cache) > self.cache_size:
                oldest_key = next(iter(self.ceres_cache))
                del self.ceres_cache[oldest_key]
            
            return df
        except Exception as e:
            print(f"Error loading CERES file {ceres_path}: {e}")
            return None

    def _load_era5_file(self, era5_path):
        """Load an ERA5 file into the cache."""
        if era5_path in self.era5_cache:
            return self.era5_cache[era5_path]
        
        try:
            ds = xr.open_dataset(era5_path)
            self.era5_cache[era5_path] = ds
            
            # Cache management
            if len(self.era5_cache) > self.cache_size:
                oldest_key = next(iter(self.era5_cache))
                self.era5_cache[oldest_key].close()
                del self.era5_cache[oldest_key]
            
            return ds
        except Exception as e:
            print(f"Error loading ERA5 file {era5_path}: {e}")
            return None

    def _load_merra2_file(self, merra2_path):
        """Load a MERRA-2 file into the cache."""
        if merra2_path in self.merra2_cache:
            return self.merra2_cache[merra2_path]
        
        try:
            ds = xr.open_dataset(merra2_path)
            self.merra2_cache[merra2_path] = ds
            
            # Cache management
            if len(self.merra2_cache) > self.cache_size:
                oldest_key = next(iter(self.merra2_cache))
                self.merra2_cache[oldest_key].close()
                del self.merra2_cache[oldest_key]
            
            return ds
        except Exception as e:
            print(f"Error loading MERRA-2 file {merra2_path}: {e}")
            return None
    #     """Preload NetCDF metadata to speed up access."""
        
    #     # Preload coordinate metadata for all ERA5 files
    #         try:
    #                     "lons": ds.longitude.values,
    #                     "lats": ds.latitude.values,
    #                     "path": path
    #                 }
    #         except Exception as e:
        
    #     # Preload coordinate metadata for MERRA-2 files
    #         try:
    #                     "lons": ds.longitude.values,
    #                     "lats": ds.latitude.values,
    #                     "path": path
    #                 }
    #         except Exception as e:

        
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # Load planar data
        planar_ori = self._get_planar_data(sample)
        planar = planar_ori[:-2]
        
        # Load ERA5 vertical data
        era5_vertical = self._get_vertical_data(
            sample, "era5", ['t', 'q', 'o3', 'r']
            # , self.era5_datasets
        )
        
        # Load MERRA-2 vertical data
        merra2_vertical = self._get_vertical_data(
            sample, "merra2", ['BCPHILIC', 'BCPHOBIC', 'DU001', 'DU002', 'DU003', 'DU004', 'DU005']
            # , self.merra2_datasets
        )

        # Load target values
        targets = planar_ori[-2:]
        
        sample_dict = {
            "planar": planar,
            "era5_vertical": era5_vertical,
            "merra2_vertical": merra2_vertical,
            "targets": targets
        }

        if self.transform:
            sample_dict = self.transform(sample_dict)
            
        return sample_dict
    
    def _get_planar_data(self, sample):
        """Load planar data."""
        ceres_path = sample["ceres_path"]
        row_idx = sample["row_index"]
        
        df = self._load_ceres_file(ceres_path)
        # Check the cache
        
        # df = pd.read_parquet(ceres_path)
        row = self._get_row_by_index(df, row_idx, ceres_path)
        if "point_index" not in sample:
            sample["point_index"] = self._get_point_index_from_row(df, row_idx, ceres_path)
        hour_value = self._extract_hour_value(row["date"], ceres_path, row_idx)
        
        # Build the planar feature vector
        return torch.tensor([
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
            self._to_float(row["DayOfYear"], "DayOfYear", ceres_path, row_idx),
            self._to_float(row["TOA_SSF"], "TOA_SSF", ceres_path, row_idx),
            self._to_float(row["LW_upward_SSF"], "LW_upward_SSF", ceres_path, row_idx)
            ], dtype=torch.float32)
    
    def _get_vertical_data(self, sample, ds_type, var_names, dataset_info=None):
        """Load vertical data."""
        ds_key = sample["time_key"]
        if ds_type == "era5":
            path = self.era5_files.get(ds_key)
        else:
            path = self.merra2_files.get(ds_key)
        
        if ds_type == "era5":
            ds = self._load_era5_file(path)
        else:
            ds = self._load_merra2_file(path)
        # Open the dataset
        # ds = xr.open_dataset(path)
        point_idx = sample.get("point_index")
        if point_idx is None:
            ceres_path = sample["ceres_path"]
            df = self._load_ceres_file(ceres_path)
            point_idx = self._get_point_index_from_row(df, sample["row_index"], ceres_path)
            sample["point_index"] = point_idx
        ds_point = self._get_point_by_index(ds, point_idx, path)
        if ds_type == "era5":
            ds_point = ds_point.rename({'pressure_level': 'lev'})
        
        if not ((float(ds_point.longitude.values), float(ds_point.latitude.values)) == (sample["lon"], sample["lat"])):
            print(f"Warning: point locations do not match for {ds_type} {ds_key}:")
            print(ds_point['lon', 'lat'])
            return torch.zeros(0)
        
        # Extract variable data
        data = []
        for var in var_names:
            if var in ds_point:
                var_data = ds_point[var].values
                data.append(var_data)
            else:
                print(f"Variable {var} is not present in {path}")
                data.append(np.zeros(ds.dims["lev"] if "lev" in ds_point.dims else ds.dims["pressure"]))
        
        # Combine data and close the file
        vertical_data = np.stack(data, axis=-1)
        ds.close()
        ds_point.close()
        
        return torch.tensor(vertical_data, dtype=torch.float32)

class VerticalDataCollator:
    """Batch collation class for vertical-profile data."""
    
    def __init__(self, era5_levels=37, merra2_levels=72):
        self.era5_levels = era5_levels
        self.merra2_levels = merra2_levels
    
    def __call__(self, batch):
        # Planar data
        planar = torch.stack([item["planar"] for item in batch])
        targets = torch.stack([item["targets"] for item in batch])

        # Initialize vertical-data tensors
        era5_batch = torch.zeros(len(batch), self.era5_levels, 4)
        merra2_batch = torch.zeros(len(batch), self.merra2_levels, 7)
        
        # Fill tensors
        for i, item in enumerate(batch):
            era5_data = item["era5_vertical"]
            merra2_data = item["merra2_vertical"]
            
            # Ensure data shapes match
            if era5_data.shape[0] == self.era5_levels:
                era5_batch[i] = era5_data
            elif era5_data.nelement() > 0:
                era5_batch[i, :min(self.era5_levels, era5_data.shape[0]), :era5_data.shape[1]] = (
                    era5_data[:self.era5_levels, :4])
            
            if merra2_data.shape[0] == self.merra2_levels:
                merra2_batch[i] = merra2_data
            elif merra2_data.nelement() > 0:
                merra2_batch[i, :min(self.merra2_levels, merra2_data.shape[0]), :merra2_data.shape[1]] = (
                    merra2_data[:self.merra2_levels, :7])
        
        return {
            "planar": planar,
            "era5_vertical": era5_batch,
            "merra2_vertical": merra2_batch,
            "targets": targets
        }

# Function for creating the data loader
def create_dataloader(parquet_dir, era5_dir, merra2_dir, start_date, end_date,
                     batch_size=32, num_workers=4, shuffle=True, Clear_Frac=99.9, cache_size = 512, create_index=False):
    """Create the multi-source data loader."""
    
    dataset = CERESRadiationDataset(
        parquet_root=parquet_dir,
        era5_root=era5_dir,
        merra2_root=merra2_dir,
        start_date=start_date,
        end_date=end_date, 
        Clear_Frac=Clear_Frac,
        cache_size = cache_size
    )
    
    collator = VerticalDataCollator(
        era5_levels=37,  # Adjust to match the actual data
        merra2_levels=72  # 72 levels in MERRA-2
    )
    
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collator,
        persistent_workers=True
    )

def compute_dataset_statistics(dataloader):
    """
    Compute dataset means and standard deviations (using a subset for efficiency)
    
    Args:
        dataloader: original DataLoader
        sample_size: number of samples used for the computation
        
    Returns:
        stats: dictionary containing statistics for all features
    """
    # Initialize accumulators
    planar_sum = np.zeros(13)  # Number of planar features: lon, lat, sza, sst, aod
    planar_sq_sum = np.zeros(13)
    
    era5_sum = np.zeros(4)    # Number of ERA5 features: t, rh
    era5_sq_sum = np.zeros(4)
    
    merra2_sum = np.zeros(7)  # Number of MERRA-2 features: dust, bc
    merra2_sq_sum = np.zeros(7)

    target_sum = np.zeros(2)  # Number of targets: toa, lw
    target_sq_sum = np.zeros(2)
    
    # Compute statistics on a subset
    sampled_indices = np.random.choice(len(dataloader.dataset), 
                                      int(len(dataloader.dataset)/5),
                                      replace=False)
    subset = torch.utils.data.Subset(dataloader.dataset, sampled_indices)
    subset_loader = DataLoader(subset, batch_size=128, collate_fn=dataloader.collate_fn)
    
    print("Computing dataset statistics...")
    for batch in tqdm(subset_loader, total=len(subset_loader)):
        # Planar features (lon, lat, sza, sst, aod)
        planar = batch['planar'].numpy()
        planar_sum += planar.sum(axis=0)
        planar_sq_sum += (planar ** 2).sum(axis=0)
        
        # ERA5 vertical data (t, rh)
        era5 = batch['era5_vertical'].numpy().reshape(-1, 4)
        era5_sum += era5.sum(axis=0)
        era5_sq_sum += (era5 ** 2).sum(axis=0)
        
        # MERRA-2 vertical data (dust, bc)
        merra2 = batch['merra2_vertical'].numpy().reshape(-1, 7)
        merra2_sum += merra2.sum(axis=0)
        merra2_sq_sum += (merra2 ** 2).sum(axis=0)

        # Targets (toa, lw)
        targets = batch['targets'].numpy()
        target_sum += targets.sum(axis=0)
        target_sq_sum += (targets ** 2).sum(axis=0)
    
    n = len(subset)
    
    # Compute means and standard deviations
    planar_mean = planar_sum / (n * planar.shape[1])
    planar_std = np.sqrt(planar_sq_sum/(n * planar.shape[1]) - planar_mean**2)
    
    era5_mean = era5_sum / (n * 37)
    era5_std = np.sqrt(np.abs(era5_sq_sum/(n * 37) - era5_mean**2))
    
    merra2_mean = merra2_sum / (n*72)
    merra2_std = np.sqrt(np.abs(merra2_sq_sum/(n*72) - merra2_mean**2))

    target_mean = target_sum / n
    target_std = np.sqrt(np.abs(target_sq_sum / n - target_mean ** 2))
    
    return {
        'planar': (planar_mean, planar_std),
        'era5': (era5_mean, era5_std),
        'merra2': (merra2_mean, merra2_std), 
        'targets': (target_mean, target_std)
    }

class NormalizationTransform:
    """Apply dataset normalization transform"""
    
    def __init__(self, stats):
        """
        Args:
            stats: dictionary containing the statistics for each feature
        """
        self.stats = stats
        
        # Convert to tensors to enable GPU acceleration
        self.planar_mean = torch.tensor(stats['planar'][0], dtype=torch.float32)
        self.planar_std = torch.tensor(stats['planar'][1], dtype=torch.float32)
        
        self.era5_mean = torch.tensor(stats['era5'][0], dtype=torch.float32)
        self.era5_std = torch.tensor(stats['era5'][1], dtype=torch.float32)
        
        self.merra2_mean = torch.tensor(stats['merra2'][0], dtype=torch.float32)
        self.merra2_std = torch.tensor(stats['merra2'][1], dtype=torch.float32)

        self.target_mean = torch.tensor(stats['targets'][0], dtype=torch.float32)
        self.target_std = torch.tensor(stats['targets'][1], dtype=torch.float32)
    
    def __call__(self, sample):
        """Apply normalization transform"""
        # Normalize planar features
        sample['planar'] = (sample['planar'] - self.planar_mean) / self.planar_std
        
        # Normalize ERA5 vertical data
        era5 = sample['era5_vertical']
        era5_normalized = (era5 - self.era5_mean) / self.era5_std
        sample['era5_vertical'] = era5_normalized
        
        # Normalize MERRA-2 vertical data
        merra2 = sample['merra2_vertical']
        merra2_normalized = (merra2 - self.merra2_mean) / self.merra2_std
        sample['merra2_vertical'] = merra2_normalized

        # Normalize target values
        targets = sample['targets']
        targets_normalized = (targets - self.target_mean) / self.target_std
        sample['targets'] = targets_normalized
        
        return sample
