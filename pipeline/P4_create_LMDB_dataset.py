#!/opt/conda/bin/python
"""
Source script: P4_create_LMDB_dataset.py
Purpose: Build LMDB training datasets from prepared CERES, ERA5, and MERRA-2 inputs.
Upstream inputs: Matched CERES parquet files, auxiliary NetCDF inputs, and dataloader configs.
Downstream outputs: LMDB datasets plus metadata for model training.
External data locations: This script keeps the original hard-coded paths from the source file.
"""

from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
LIB_DIR = ROOT_DIR / "lib"
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

RUN_AS_SCRIPT = __name__ == "__main__"

import lmdb
import pickle
import os
from tqdm import tqdm
from Dataloader_level import create_dataloader, compute_dataset_statistics, NormalizationTransform # These are expected to be local project modules
from LMDB_loader import create_lmdb_dataloader, LMDBRadiationDataset

from torch.utils.data import DataLoader, Subset, Dataset
import torch
import numpy as np
import pandas as pd
import multiprocessing
import math

def is_valid_sample(sample):
    """Check whether a sample is valid (contains no NaN values)."""
    # Check all fields
    for key in ['planar', 'era5_vertical', 'merra2_vertical', 'targets']:
        tensor = sample[key]
        
        # # Check whether the object is a tensor
            
        # Check NaN values
        if torch.isnan(tensor).any():
            return False
            
        # Check Inf values
        if torch.isinf(tensor).any():
            return False
            
    return True
# -------------------- 将以下代码替换到你的写入脚本中 --------------------
import multiprocessing
import os
import lmdb
import msgpack
import msgpack_numpy
from tqdm import tqdm
# Make sure to import the original Dataset class; YourOriginalDatasetClass is used here as a placeholder

# Global variable used to store the dataset instance in worker processes
worker_dataset = None

def init_worker(dataset_class, dataset_init_args):
    """
    每个工作进程的Initializer。
    它接收 Dataset 的类和初始化参数，并创建一个全局的 Dataset 实例。
    """
    global worker_dataset
    msgpack_numpy.patch() # 在每个子进程中应用补丁
    worker_dataset = dataset_class(**dataset_init_args)

def _worker_process_samples(indices_chunk):
    """
    子进程的工作函数：现在它使用全局的 worker_dataset。
    参数中不再需要传递 dataset 和 process_id。
    """
    global worker_dataset
    processed_data = []
    
    for original_idx in indices_chunk:
        try:
            sample = worker_dataset[original_idx]
            # 假设你有一个 is_valid_sample 函数
            if is_valid_sample(sample):
                # }
                value = {
                            'planar': sample['planar'].numpy().tobytes(),
                            'era5': sample['era5_vertical'].numpy().tobytes(),
                            'merra2': sample['merra2_vertical'].numpy().tobytes(),
                            'targets': sample['targets'].numpy().tobytes(),
                            'dtypes': {
                                'planar': str(sample['planar'].numpy().dtype),
                                'era5': str(sample['era5_vertical'].numpy().dtype),
                                'merra2': str(sample['merra2_vertical'].numpy().dtype),
                                'targets': str(sample['targets'].numpy().dtype)
                            },
                            'shapes': {
                                'planar': sample['planar'].shape,
                                'era5': sample['era5_vertical'].shape,
                                'merra2': sample['merra2_vertical'].shape,
                                'targets': sample['targets'].shape
                            }
                        }

                processed_data.append((original_idx, msgpack.dumps(value)))
            else:
                pass # 可以选择跳过或记录无效样本
        except Exception as e:
            print(f"Worker {os.getpid()}: Error processing sample {original_idx}: {e}")
            
    return processed_data

def create_lmdb_dataset_parallel_resumable(
    dataloader, 
    original_dataset_class,      # 新增Args: 原始 Dataset 的类
    original_dataset_init_args,  # 新增Args: 一个包含初始化参数的字典
    lmdb_path, 
    map_size=1099511627776, 
    num_workers=None, 
    resume=True, 
    batch_write_size=2000
):
    # --- 从这里开始，是完整的、修复后的主函数 ---
    os.makedirs(lmdb_path, exist_ok=True)
    # Note: the dataset here is used only for metadata and size estimation; it is not passed to child processes
    dataset_for_info = dataloader.dataset
    total_samples = len(dataset_for_info)
    
    start_index = 0
    # ... (你的断点续传逻辑和空间估算逻辑可以保持不变) ...
    # ... (这里省略，使用你原来的代码即可) ...

    print(f"最终使用的 map_size: {map_size/1024/1024/1024:.2f} GB")
    env = lmdb.open(lmdb_path, map_size=map_size, writemap=True, max_readers=2048, max_spare_txns=128, lock=False)
    
    if num_workers is None:
        num_workers = max(1, multiprocessing.cpu_count() // 2)
    print(f"Using {num_workers} 个子进程进行处理...")

    indices_to_process = list(range(start_index, total_samples))
    if not indices_to_process:
        print("没有需要处理的样本。")
        env.close()
        return
        
    # 将要处理的索引列表切分成更小的任务块
    processing_chunk_size = 2000 # 可以根据任务复杂度调整
    chunks = [indices_to_process[i : i + processing_chunk_size] for i in range(0, len(indices_to_process), processing_chunk_size)]

    print(f"总共 {len(indices_to_process)} 个样本, 已切分成 {len(chunks)} 个任务块。")

    # Using initializer 来安全地初始化每个工作进程
    with multiprocessing.Pool(
        processes=num_workers,
        initializer=init_worker,
        initargs=(original_dataset_class, original_dataset_init_args)
    ) as pool, tqdm(total=len(indices_to_process), desc="写入LMDB") as pbar:
        
        write_buffer = []
        # 注意：这里传递给 imap_unordered 的只有索引块列表 chunks
        for worker_result in pool.imap_unordered(_worker_process_samples, chunks):
            if worker_result:
                write_buffer.extend(worker_result)
            
            if len(write_buffer) >= batch_write_size:
                with env.begin(write=True) as txn:
                    for original_idx, serialized_data in write_buffer:
                        key = str(original_idx).encode()
                        txn.put(key, serialized_data)
                pbar.update(len(write_buffer))
                write_buffer = []

    # 6. 写入剩余的缓存数据
    if write_buffer:
        with env.begin(write=True) as txn:
            for original_idx, serialized_data in write_buffer:
                key = str(original_idx).encode()
                txn.put(key, serialized_data)
        pbar.update(len(write_buffer))
        processed_count += len(write_buffer)

    # 7. 最终写入元数据 (与您的单线程版本逻辑一致)
    with env.begin(write=True) as txn:
        final_total_samples = env.stat()['entries']
        if txn.get(b'__metadata__'):
             final_total_samples -= 1
        
        # Using msgpack 写入元数据
        metadata = {
            'total_samples': final_total_samples,
            'batch_size_source': dataloader.batch_size,
        }
        txn.put(b'__metadata__', msgpack.dumps(metadata))
    
    env.close()
    print(f"\nLMDB数据集创建完成: {lmdb_path}")

# 假设你原始的 Dataset 类叫这个名字
from Dataloader_level import CERESRadiationDataset
from lite_dataloader import LightweightRadiationDataset
import warnings
warnings.filterwarnings('ignore', category=pd.errors.DtypeWarning)

for year in range(2019, 2021):
    csv_dir = "/work10/boyang/LW_Clear_Sky_ML_Program/train_data/CERES/hour/{}/".format(year)
    era5_dir = "/work10/boyang/LW_Clear_Sky_ML_Program/train_data/ERA5/hour/{}/".format(year)
    merra2_dir = "/work10/boyang/LW_Clear_Sky_ML_Program/train_data/MERRA2/hour/{}/".format(year)

    start_date = "{}0101".format(year)
    end_date = "{}1231".format(year)
    lmdb_path = '/work10/boyang/LW_Clear_Sky_ML_Program/train_data/dataset_{}_all.lmdb'.format(year)

    # This dictionary contains the paths passed to the lightweight dataset
    dataset_init_args = {
        'csv_root': csv_dir,
        'era5_root': era5_dir,
        'merra2_root': merra2_dir
    }

    print(">>> Step 1: creating or loading the sample index (executed only once)...")
    # Instantiate the original heavyweight dataset; it automatically handles the .pkl cache
    full_dataset = CERESRadiationDataset(
        csv_root=csv_dir,
        era5_root=era5_dir,
        merra2_root=merra2_dir,
        start_date=start_date,
        end_date=end_date, 
        # Clear_Frac=99.9, 
        Clear_Frac=0, 
        create_index=True
    )
    # 从中提取出最终的样本索引列表
    complete_sample_index = full_dataset.samples
    print(f"<<< 样本索引准备就绪，总样本数: {len(complete_sample_index)}")

    # 准备一个临时的 Dataloader 只是为了传递给 LMDB 创建函数
    # 注意：我们将Using LightweightRadiationDataset 替代它
    # 这里有点绕，但只是为了兼容 create_lmdb_dataset_parallel_resumable 的函数签名
    dummy_dataloader = DataLoader(full_dataset) 

    print(">>> 步骤 2: 开始使用多进程创建 LMDB 数据集...")

    # 更新 init_args，把预先计算好的索引也加进去
    lightweight_init_args = {
        'sample_index': complete_sample_index,
        'init_args': dataset_init_args
    }

    create_lmdb_dataset_parallel_resumable(
        dataloader=dummy_dataloader,  # 只是为了传递 total_samples 等信息
        original_dataset_class=LightweightRadiationDataset,  # <--- 使用新的轻量级类
        original_dataset_init_args=lightweight_init_args,   # <--- 传递包含索引和路径的参数
        lmdb_path=lmdb_path,
        num_workers=32,
        map_size=1500 * 1024 * 1024 * 1024, 
        resume=False, # 建议从头开始创建
        batch_write_size=1000 # 每次批量写入1000个样本
    )

    print("<<< LMDB 数据集创建完成！")
