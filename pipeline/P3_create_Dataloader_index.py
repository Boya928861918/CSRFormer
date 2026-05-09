#!/opt/conda/bin/python
"""
Source notebook: P3_create_Dataloader_index.ipynb
Purpose: Create cached sample indices for efficient dataloader construction.
Upstream inputs: Prepared CERES parquet files and associated auxiliary data paths.
Downstream outputs: Pickled sample-index caches used by dataset loaders.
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
import re
import pickle
from datetime import datetime, timedelta
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd
from tqdm import tqdm
def _create_date_range(start, end):
    """Generate a date range."""
    start_dt = datetime.strptime(start, "%Y%m%d")
    end_dt = datetime.strptime(end, "%Y%m%d")
    dates = []
    current_dt = start_dt
    while current_dt <= end_dt:
        dates.append(current_dt)
        current_dt += timedelta(days=1)
    return dates
def _find_files(directory, pattern):
    """Find files matching a specific pattern and build a timestamp-to-path mapping."""
    files = {}
    compiled_pattern = re.compile(pattern)
    
    for file_path in directory.glob("*"):
        if match := compiled_pattern.match(file_path.name):
            # Handle CERES filename: CERES_SST_AOD_2019010100.csv
            if "CERES" in pattern:
                timestamp = match.group(1)
                key = timestamp
            
            # Handle ERA5 filename: ERA5_pressure_levels_2019_01_01_00.nc
            elif "ERA5" in pattern:
                year, month, day, hour = match.groups()
                key = f"{year}{month}{day}{hour}"
            
            # Handle MERRA-2 filename: MERRA2_400.inst3_3d_aer_Nv.2019010100.nc4
            elif "MERRA2" in pattern:
                key = match.group(1)
            
            files[key] = file_path
    return files
def _has_nan_values(row):
    """Check whether the specified columns in a CSV row contain NaN values."""
    columns_to_check = [
        "Lon_SSF", "Lat_SSF", "SZA_SSF", "RZA_SSF", "VZA_SSF", "SST", "AOD", 
        "Clear_Frac", "wind_U", "wind_V", "Solar_SSF", 
        "TOA_SSF", "LW_upward_SSF"
    ]
    
    for col in columns_to_check:
        if pd.isna(row[col]):
            return True
    return False
def _process_time_key(task, clear_frac_threshold):
    """Process the files for a single time key and extract samples."""
    samples = []
    ceres_path = task["ceres_path"]
    try:
        df = pd.read_csv(ceres_path)
        for idx, row in df.iterrows():
            if not _has_nan_values(row):
                if row["Clear_Frac"] < clear_frac_threshold:
                    continue
                if -60 <= row["Lat_SSF"] <= 60:
                    continue
                samples.append({
                    "ceres_path": ceres_path,
                    "era5_path": task["era5_path"],
                    "merra2_path": task["merra2_path"],
                    "lon": row["Lon_SSF"],
                    "lat": row["Lat_SSF"],
                    "row_index": idx,
                    "time_key": task["time_key"]
                })
    except Exception as e:
        print(f"Error loading CSV file {ceres_path} : {e}")
    return samples
def create_sample_index(csv_root, era5_root, merra2_root, start_date, end_date, clear_frac, output_dir="."):
    """
    Create and save the sample index file.

    Args:
        csv_root (str): Path to the CERES CSV data directory.
        era5_root (str): Path to the ERA5 NetCDF file directory.
        merra2_root (str): Path to the MERRA-2 NetCDF file directory.
        start_date (str): Start date in "YYYYMMDD" format.
        end_date (str): End date in "YYYYMMDD" format.
        clear_frac (float): Minimum clear-sky fraction required for a sample to be included.
        output_dir (str): Directory for saving the output index file.
    """
    samples = []
    
    # Define the output cache file path
    cache_file = Path(output_dir) / f"sample_index_cache_{start_date}_{end_date}_{clear_frac}.pkl"
    if cache_file.exists():
        print(f"Index file already exists, skipping generation: {cache_file}")
        return

    # Step 1: create the date range
    date_range = _create_date_range(start_date, end_date)
    
    # Step 2: build file indices
    ceres_files = _find_files(Path(csv_root), r"CERES_SST_AOD_(\d{10})\.csv")
    era5_files = _find_files(Path(era5_root), r"ERA5_pressure_levels_(\d{4})_(\d{2})_(\d{2})_(\d{2})\.nc")
    merra2_files = _find_files(Path(merra2_root), r"MERRA2_\d+\.inst3_3d_aer_Nv\.(\d{10})\.nc4")

    # Step 3: create the processing task list
    tasks = []
    for date in date_range:
        for hour in range(0, 24):
            time_key = date.strftime("%Y%m%d") + f"{hour:02d}"
            
            ceres_path = ceres_files.get(time_key)
            era5_path = era5_files.get(time_key)
            merra2_path = merra2_files.get(time_key)

            if ceres_path and era5_path and merra2_path:
                tasks.append({
                    "time_key": time_key,
                    "ceres_path": ceres_path,
                    "era5_path": era5_path,
                    "merra2_path": merra2_path
                })
    
    print(f"Found {len(tasks)}  time-key tasks to process.")

    # Step 4: process tasks in parallel with a thread pool
    with ThreadPoolExecutor(max_workers=os.cpu_count() or 1) as executor:
        # Pass the clear-sky threshold (clear_frac) to each worker thread
        futures = {executor.submit(_process_time_key, task, clear_frac): task for task in tasks}
        
        for future in tqdm(as_completed(futures), total=len(tasks), desc="Processing files"):
            try:
                time_samples = future.result()
                if time_samples:
                    samples.extend(time_samples)
            except Exception as e:
                task = futures[future]
                print(f"Error processing time key {task['time_key']} : {e}")
                
    print(f"Total number of created samples: {len(samples)}")

    # Step 5: save the index list to file
    try:
        os.makedirs(output_dir, exist_ok=True)
        with open(cache_file, "wb") as f:
            pickle.dump(samples, f)
        print(f"Sample index successfully saved to: {cache_file}")
    except Exception as e:
        print(f"Failed to save cache file: {e}")

if RUN_AS_SCRIPT:
    if __name__ == '__main__':
        # --- Configuration ---
        # Adjust these paths and parameters for your environment
        year = 2018
        csv_dir = "/work10/boyang/LW_Clear_Sky_ML_Program/train_data/CERES/hour/{}/".format(year)
        era5_dir = "/work10/boyang/LW_Clear_Sky_ML_Program/train_data/ERA5/hour/{}/".format(year)
        merra2_dir = "/work10/boyang/LW_Clear_Sky_ML_Program/train_data/MERRA2/hour/{}/".format(year)

        start_date = "{}0101".format(year)
        end_date = "{}1231".format(year)
        lmdb_path = '/work10/boyang/LW_Clear_Sky_ML_Program/train_data/dataset_{}_clear.lmdb'.format(year)
        CLEAR_SKY_FRACTION = 99.9
        OUTPUT_CACHE_DIR = f"/work10/boyang/LW_Clear_Sky_ML_Program/dataloader/"

        # --- End configuration ---

        print("Starting sample-index generation...")
        create_sample_index(
            csv_root=csv_dir,
            era5_root=era5_dir,
            merra2_root=merra2_dir,
            start_date=start_date,
            end_date=end_date,
            clear_frac=CLEAR_SKY_FRACTION,
            output_dir=OUTPUT_CACHE_DIR
        )
        print("Sample-index generation finished.")


def main():
    """Notebook-export compatibility entrypoint."""
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
