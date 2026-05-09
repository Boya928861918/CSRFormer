#!/opt/conda/bin/python
"""
Source notebook: P8_input_importance.ipynb
Purpose: Estimate feature importance and sensitivity diagnostics for the trained model.
Upstream inputs: Validation/test data, normalization statistics, and trained model checkpoints.
Downstream outputs: Input-importance tables and figures.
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
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, ConcatDataset, Subset
from torch import Tensor
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
import math
from datetime import datetime, timedelta
from pathlib import Path
import numpy as np
import os
import re
import pandas as pd
import xarray as xr
from concurrent.futures import ThreadPoolExecutor, as_completed
import multiprocessing
import pickle
from tqdm import tqdm
from matplotlib import pyplot as plt
from sklearn.metrics import r2_score
from sklearn.metrics import mean_squared_error
from Dataloader_level import create_dataloader, compute_dataset_statistics, NormalizationTransform, VerticalDataCollator
from LMDB_loader import create_lmdb_dataloader, LMDBRadiationDataset
from model import HybridRadiationModel
device = 'cuda:0'

# ---- Notebook cell 2: top-level definitions/configuration ----
def evaluate_model(model, loader, stats, device, feature_to_permute=None, feature_type=None, feature_index=None):
    """
    Evaluate model performance on a given data loader, optionally permuting a selected feature.
    
    Args:
    - model: loaded HybridRadiationModel instance.
    - loader: validation DataLoader.
    - stats: statistics used for de-normalization.
    - device: 'cuda:0' or 'cpu'.
    - feature_to_permute (str, optional): name of the feature to permute (for tqdm display).
    - feature_type (str, optional): 'planar', 'era5_vertical', 'merra2_vertical', or 'planar_modality'.
    - feature_index (int, optional): index of the feature to permute. If None, permute the entire modality.
    """
    model.eval()
    all_pred_sw, all_true_sw = [], []
    all_pred_lw, all_true_lw = [], []
    
    # Load the de-normalization statistics
    target_mean = torch.tensor(stats['targets'][0], device=device, dtype=torch.float32)
    target_std = torch.tensor(stats['targets'][1], device=device, dtype=torch.float32)
    sw_target_mean, lw_target_mean = target_mean[0], target_mean[1]
    sw_target_std, lw_target_std = target_std[0], target_std[1]

    planar_mean = torch.tensor(stats['planar'][0], device=device, dtype=torch.float32)
    planar_std = torch.tensor(stats['planar'][1], device=device, dtype=torch.float32)

    with torch.no_grad():
        for batch in tqdm(loader, desc=f"Evaluating {feature_to_permute or 'baseline'}", leave=False):
            # Deep-copy the batch to avoid modifying the original data
            # batch_copy = copy.deepcopy(batch)
            
            # --- 1. Standard preprocessing (from P6_model_test.ipynb) ---
            # The original unnormalized planar data are needed to compute sst_k and cos_SZA
            ori_batch_planar = batch["planar"].to(device).float() * planar_std + planar_mean
            
            sst_k = (ori_batch_planar[:, 5] + 273.15).to(device)
            
            # cos_SZA is the 14th planar feature
            ori_SZA = ori_batch_planar[:, 2].to(device)
            # These are the normalization constants for cos_SZA
            cos_SZA = (torch.cos(ori_SZA * math.pi / 180.0) - 0.7852452) / 0.14707759 
            
            # --- 2. Prepare the final model inputs ---
            final_era5 = batch["era5_vertical"].to(device).float().clone()
            final_merra2 = batch["merra2_vertical"].to(device).float().clone()
            
            # Base planar features (13 values)
            base_planar = batch["planar"].to(device).float().clone()
            # Combine them into a 14-feature tensor
            final_planar = torch.cat([ori_SZA.unsqueeze(1), batch["planar"][:, 5:7].to(device), batch["planar"][:, 8:].to(device), cos_SZA.unsqueeze(1)], dim=1) 
            # Skip longitude, latitude, RZA, VZA, and Clear Fraction
            final_planar = final_planar.float()
            
            final_sst_k = sst_k.float()
            
            # --- 3. Permutation step (if requested) ---
            if feature_to_permute:
                B = final_era5.size(0)
                perm = torch.randperm(B, device=device)
                
                if feature_type == 'planar':
                    # Permute one of the 14 planar features (index 0-13)
                    final_planar[:, feature_index] = final_planar[perm, feature_index]
                
                elif feature_type == 'era5_vertical':
                    if feature_index is not None:
                        # Permute one ERA5 vertical feature (index 0-3)
                        final_era5[:, :, feature_index] = final_era5[perm, :, feature_index]
                    else:
                        # Permute the entire ERA5 modality
                        final_era5 = final_era5[perm]
                
                elif feature_type == 'merra2_vertical':
                    if feature_index is not None:
                        # Permute one MERRA-2 vertical feature (index 0-6)
                        final_merra2[:, :, feature_index] = final_merra2[perm, :, feature_index]
                    else:
                        # Permute the entire MERRA-2 modality
                        final_merra2 = final_merra2[perm]
                
                elif feature_type == 'planar_modality':
                    # Permute the entire planar modality
                    final_planar = final_planar[perm]

            # --- 4. Forward pass ---
            outputs = model(
                era5_data=final_era5,
                merra2_data=final_merra2,
                planar_feats=final_planar, 
                sst_k=final_sst_k
            )
            
            # --- 5. Store outputs for metric calculation ---
            pred_sw_norm = outputs[0].flatten().cpu()
            # The LW output is already a delta in physical units
            pred_lw_unnorm = outputs[1].flatten().cpu()
            
            # De-normalize SW
            pred_sw_unnorm = pred_sw_norm * sw_target_std.cpu() + sw_target_mean.cpu()
            
            # Read the true targets and de-normalize them
            true_targets_norm = batch["targets"].cpu()
            true_sw_unnorm = true_targets_norm[:, 0] * sw_target_std.cpu() + sw_target_mean.cpu()
            true_lw_unnorm = true_targets_norm[:, 1] * lw_target_std.cpu() + lw_target_mean.cpu()
            
            all_pred_sw.append(pred_sw_unnorm)
            all_true_sw.append(true_sw_unnorm)
            all_pred_lw.append(pred_lw_unnorm)
            all_true_lw.append(true_lw_unnorm)

    # --- 6. Compute metrics ---
    all_pred_sw = torch.cat(all_pred_sw).numpy()
    all_true_sw = torch.cat(all_true_sw).numpy()
    all_pred_lw = torch.cat(all_pred_lw).numpy()
    all_true_lw = torch.cat(all_true_lw).numpy()
    
    results = {
        'rmse_sw': np.sqrt(mean_squared_error(all_true_sw, all_pred_sw)),
        'r2_sw': r2_score(all_true_sw, all_pred_sw),
        'rmse_lw': np.sqrt(mean_squared_error(all_true_lw, all_pred_lw)),
        'r2_lw': r2_score(all_true_lw, all_pred_lw)
    }
    return results

# ---- Notebook cell 3: top-level definitions/configuration ----
def load_validation_data(stats_path, lmdb_path_2019, lmdb_path_2020, valid_indices_path):
    """Load and prepare the validation dataset."""
    
    # 1. Load statistics
    print("Loading statistics...")
    with open(stats_path, 'rb') as f:
        stats = pickle.load(f)
    
    # 2. Create the transform
    transform = NormalizationTransform(stats)
    
    # 3. Load the raw datasets
    print("Loading LMDB datasets (2019 & 2020)...")
    dataset_2019 = LMDBRadiationDataset(lmdb_path=lmdb_path_2019, transform=transform)
    dataset_2020 = LMDBRadiationDataset(lmdb_path=lmdb_path_2020, transform=transform)
    full_dataset = ConcatDataset([dataset_2019, dataset_2020])
    
    # 4. Load validation indices
    print("加载验证集索引...")
    with open(valid_indices_path, 'rb') as f:
        valid_indices = pickle.load(f)
    
    # 5. 创建验证集子集
    valid_dataset = Subset(full_dataset, valid_indices)
    print(f"验证集大小: {len(valid_dataset)} 个样本")
    
    # 6. Create the data loader
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=256, # 使用稍大的批量以加快评估速度
        shuffle=False, # 评估时不需要打乱
        num_workers=8,
        collate_fn=VerticalDataCollator(),
        pin_memory=True
    )
    
    return valid_loader, stats

# ---- Notebook cell 4: top-level definitions/configuration ----
device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
base_path = "/work10/boyang/LW_Clear_Sky_ML_Program/"
stats_path = os.path.join(base_path, 'train_data/dataset_clear_stats.pkl')
lmdb_path = '/work10/boyang/LW_Clear_Sky_ML_Program/train_data/dataset_2018_clear.lmdb'
valid_indices_path = os.path.join(base_path, "train_data/valid_indices.pkl")
model_path = os.path.join(base_path, "/work10/boyang/LW_Clear_Sky_ML_Program/model/model_dropout_decay_without_location/model_epoch_150.pth")
train_loader = create_lmdb_dataloader(
    lmdb_path,
    batch_size=256,
    num_workers=8
)
dataset = train_loader.dataset
stats_path = '/work10/boyang/LW_Clear_Sky_ML_Program/train_data/dataset_clear_stats.pkl'
transform = NormalizationTransform(stats)
train_loader_transformed = create_lmdb_dataloader(
    lmdb_path,
    batch_size=256,
    num_workers=8, 
    transform=transform,
)
dataset_transformed = train_loader_transformed.dataset
valid_loader = DataLoader(
    dataset=dataset_transformed, 
    batch_size=256,
    shuffle=False, 
    num_workers=8,
    collate_fn=VerticalDataCollator() 
)
model = HybridRadiationModel(device).to(device)
baseline_scores = evaluate_model(model, valid_loader, stats, device)

if RUN_AS_SCRIPT:
    print(f"使用设备: {device}")
    print("加载验证数据...")
    if os.path.exists(stats_path):
        print("Loading saved statistics...")
        with open(stats_path, 'rb') as f:
            stats = pickle.load(f)
    else:
        print("Computing new statistics...")
        train_loader = create_lmdb_dataloader(
            lmdb_path,
            batch_size=128,
            num_workers=8
        )
        stats = compute_dataset_statistics(train_loader)
        # Save statistics for later reuse
        with open(stats_path, 'wb') as f:
            pickle.dump(stats, f)
        print("Statistics saved")
    print("加载模型...")
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    print("计算基线分数...")
    print(f"基线分数: SW RMSE={baseline_scores['rmse_sw']:.4f}, LW RMSE={baseline_scores['rmse_lw']:.4f}")

# ---- Notebook cell 5: top-level definitions/configuration ----
importances = {}
planar_feature_names = [
    "SZA_SSF","SST", "AOD", 
    "wind_U", "wind_V", "Solar_SSF", "Hour", "DayOfYear", "cos_SZA"
]
era5_feature_names = ['ERA5_t', 'ERA5_q', 'ERA5_o3', 'ERA5_r']
merra2_feature_names = ['Dust_1', 'Dust_2', 'Dust_3', 'Dust_4', 'Dust_5', 'Hydrophilic Black Carbon', 'Hydrophobic Black Carbon']
scores = evaluate_model(model, valid_loader, stats, device, 
                        feature_to_permute='ERA5_All', feature_type='era5_vertical')
importances['ERA5_All'] = {
    'rmse_sw_drop': scores['rmse_sw'] - baseline_scores['rmse_sw'],
    'rmse_lw_drop': scores['rmse_lw'] - baseline_scores['rmse_lw'],
}
scores = evaluate_model(model, valid_loader, stats, device, 
                        feature_to_permute='MERRA2_All', feature_type='merra2_vertical')
importances['MERRA2_All'] = {
    'rmse_sw_drop': scores['rmse_sw'] - baseline_scores['rmse_sw'],
    'rmse_lw_drop': scores['rmse_lw'] - baseline_scores['rmse_lw'],
}
scores = evaluate_model(model, valid_loader, stats, device, 
                        feature_to_permute='Planar_All', feature_type='planar_modality')
importances['Planar_All'] = {
    'rmse_sw_drop': scores['rmse_sw'] - baseline_scores['rmse_sw'],
    'rmse_lw_drop': scores['rmse_lw'] - baseline_scores['rmse_lw'],
}
results_df = pd.DataFrame.from_dict(importances, orient='index')

if RUN_AS_SCRIPT:
    print("\n--- 开始置换平面特征 ---")
    for i, name in enumerate(planar_feature_names):
        scores = evaluate_model(model, valid_loader, stats, device, 
                                feature_to_permute=name, feature_type='planar', feature_index=i)
        importances[name] = {
            'rmse_sw_drop': scores['rmse_sw'] - baseline_scores['rmse_sw'],
            'rmse_lw_drop': scores['rmse_lw'] - baseline_scores['rmse_lw'],
        }
    print("\n--- 开始置换 ERA5 垂直特征 ---")
    for i, name in enumerate(era5_feature_names):
        scores = evaluate_model(model, valid_loader, stats, device, 
                                feature_to_permute=name, feature_type='era5_vertical', feature_index=i)
        importances[name] = {
            'rmse_sw_drop': scores['rmse_sw'] - baseline_scores['rmse_sw'],
            'rmse_lw_drop': scores['rmse_lw'] - baseline_scores['rmse_lw'],
        }
    print("\n--- 开始置换 MERRA2 垂直特征 ---")
    for i, name in enumerate(merra2_feature_names):
        scores = evaluate_model(model, valid_loader, stats, device, 
                                feature_to_permute=name, feature_type='merra2_vertical', feature_index=i)
        importances[name] = {
            'rmse_sw_drop': scores['rmse_sw'] - baseline_scores['rmse_sw'],
            'rmse_lw_drop': scores['rmse_lw'] - baseline_scores['rmse_lw'],
        }
    print("\n--- 开始置换整个模态 ---")
    results_df.to_csv('feature_importance_results.csv')
    print("特征重要性结果已保存到 feature_importance_results.csv")

# ---- Notebook cell 6: top-level definitions/configuration ----
# No top-level definitions extracted from this cell.

if RUN_AS_SCRIPT:
    results_df

# ---- Notebook cell 7: top-level definitions/configuration ----
results_df = pd.read_csv('feature_importance_results.csv', index_col=0)
results_df = results_df.rename(index={'ERA5_r': 'Relative humidity', 'ERA5_q': 'Specific humidity', 'ERA5_t': 'Temperature', 'ERA5_o3': 'Ozone'})
results_df_lw = results_df.sort_values(by='rmse_lw_drop', ascending=False)
results_df_sw = results_df.sort_values(by='rmse_sw_drop', ascending=False)
single_features_df = results_df.drop(['ERA5_All', 'MERRA2_All', 'Planar_All'])

if RUN_AS_SCRIPT:
    print("\n--- 特征重要性 (按 LW RMSE 下降排序) ---")
    print(results_df_lw)
    print("\n--- 特征重要性 (按 SW RMSE 下降排序) ---")
    print(results_df_sw)
    plt.figure(figsize=(15, 10))
    single_features_df['rmse_lw_drop'].sort_values().plot(kind='barh')
    plt.title('feature_importance (LW)')
    plt.xlabel('RMSE increase (higher means more important)')
    plt.tight_layout()
    plt.savefig('feature_importance_lw.png')
    print("长波重要性图表已保存到 feature_importance_lw.png")
    plt.figure(figsize=(15, 10))
    single_features_df['rmse_sw_drop'].sort_values().plot(kind='barh')
    plt.title('feature_importance (SW)')
    plt.xlabel('RMSE increase (higher means more important)')
    plt.tight_layout()
    plt.savefig('feature_importance_sw.png')
    print("短波重要性图表已保存到 feature_importance_sw.png")

# ---- Notebook cell 8: top-level definitions/configuration ----
import matplotlib.pyplot as plt
fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(20, 10))
sw_sorted = single_features_df['rmse_sw_drop'].sort_values()
lw_sorted = single_features_df['rmse_lw_drop'].sort_values()

if RUN_AS_SCRIPT:
    sw_sorted.plot(kind='barh', ax=axes[0], color='#ff7f0e')
    axes[0].set_title('Feature Importance (SW)', fontsize=16)
    axes[0].set_xlabel('RMSE increase (higher means more important)', fontsize=12)
    axes[0].tick_params(axis='y', labelsize=12)
    axes[0].grid(axis='x', linestyle='--', alpha=0.7)
    lw_sorted.plot(kind='barh', ax=axes[1], color='#1f77b4')
    axes[1].set_title('Feature Importance (LW)', fontsize=16)
    axes[1].set_xlabel('RMSE increase (higher means more important)', fontsize=12)
    axes[1].tick_params(axis='y', labelsize=12)
    axes[1].grid(axis='x', linestyle='--', alpha=0.7)
    fig.suptitle('Feature Importance Verification', fontsize=20, y=0.98)
    plt.tight_layout()
    plt.subplots_adjust(top=0.93)
    plt.savefig('feature_importance_verification.png', dpi=300)
    plt.show()
    print("图表已保存为 feature_importance_verification.png")

# ---- Notebook cell 9: top-level definitions/configuration ----
import pandas as pd
import matplotlib.pyplot as plt
results_df = pd.read_csv('feature_importance_results.csv', index_col=0)
results_df = results_df.rename(index={
    'ERA5_r': 'Relative humidity', 
    'ERA5_q': 'Specific humidity', 
    'ERA5_t': 'Temperature', 
    'ERA5_o3': 'Ozone'
})
single_features_df = results_df.drop(['ERA5_All', 'MERRA2_All', 'Planar_All'], errors='ignore')
lw_sum = single_features_df['rmse_lw_drop'].clip(lower=0).sum()
sw_sum = single_features_df['rmse_sw_drop'].clip(lower=0).sum()
single_features_df['rmse_lw_pct'] = (single_features_df['rmse_lw_drop'].clip(lower=0) / lw_sum) * 100
single_features_df['rmse_sw_pct'] = (single_features_df['rmse_sw_drop'].clip(lower=0) / sw_sum) * 100
results_df_lw = single_features_df.sort_values(by='rmse_lw_pct', ascending=False)
results_df_sw = single_features_df.sort_values(by='rmse_sw_pct', ascending=False)

if RUN_AS_SCRIPT:
    print("\n--- 特征重要性 (按 LW 贡献度百分比排序) ---")
    print(results_df_lw[['rmse_lw_drop', 'rmse_lw_pct']])
    print("\n--- 特征重要性 (按 SW 贡献度百分比排序) ---")
    print(results_df_sw[['rmse_sw_drop', 'rmse_sw_pct']])
    plt.figure(figsize=(15, 10))
    single_features_df['rmse_lw_pct'].sort_values().plot(kind='barh')
    plt.title('Feature Importance (LW) - Normalized to 100%')
    plt.xlabel('Importance Contribution (%)') # 坐标轴改名为百分比
    plt.tight_layout()
    plt.savefig('feature_importance_lw_pct.png')
    print("长波重要性百分比图表已保存到 feature_importance_lw_pct.png")
    plt.figure(figsize=(15, 10))
    single_features_df['rmse_sw_pct'].sort_values().plot(kind='barh')
    plt.title('Feature Importance (SW) - Normalized to 100%')
    plt.xlabel('Importance Contribution (%)') # 坐标轴改名为百分比
    plt.tight_layout()

# ---- Notebook cell 10: top-level definitions/configuration ----
import pandas as pd
import matplotlib.pyplot as plt
results_df = pd.read_csv('feature_importance_results.csv', index_col=0)
results_df = results_df.rename(index={
    'ERA5_r': 'Relative humidity', 
    'ERA5_q': 'Specific humidity', 
    'ERA5_t': 'Temperature', 
    'ERA5_o3': 'Ozone'
})
single_features_df = results_df.drop(['ERA5_All', 'MERRA2_All', 'Planar_All'], errors='ignore')
lw_sum = single_features_df['rmse_lw_drop'].clip(lower=0).sum()
sw_sum = single_features_df['rmse_sw_drop'].clip(lower=0).sum()
single_features_df['rmse_lw_pct'] = (single_features_df['rmse_lw_drop'].clip(lower=0) / lw_sum) * 100
single_features_df['rmse_sw_pct'] = (single_features_df['rmse_sw_drop'].clip(lower=0) / sw_sum) * 100
results_df_lw = single_features_df.sort_values(by='rmse_lw_pct', ascending=False)
results_df_sw = single_features_df.sort_values(by='rmse_sw_pct', ascending=False)
fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(20, 10))
sw_sorted = single_features_df['rmse_sw_pct'].sort_values()
lw_sorted = single_features_df['rmse_lw_pct'].sort_values()

if RUN_AS_SCRIPT:
    print("\n--- 特征重要性 (按 LW 贡献度百分比排序) ---")
    print(results_df_lw[['rmse_lw_drop', 'rmse_lw_pct']])
    print("\n--- 特征重要性 (按 SW 贡献度百分比排序) ---")
    print(results_df_sw[['rmse_sw_drop', 'rmse_sw_pct']])
    sw_sorted.plot(kind='barh', ax=axes[0], color='#ff7f0e')
    axes[0].set_title('Feature Importance (SW)', fontsize=16)
    axes[0].set_xlabel('Importance Contribution (%)', fontsize=12)
    axes[0].tick_params(axis='y', labelsize=12)
    axes[0].grid(axis='x', linestyle='--', alpha=0.7)
    lw_sorted.plot(kind='barh', ax=axes[1], color='#1f77b4')
    axes[1].set_title('Feature Importance (LW)', fontsize=16)
    axes[1].set_xlabel('Importance Contribution (%)', fontsize=12)
    axes[1].tick_params(axis='y', labelsize=12)
    axes[1].grid(axis='x', linestyle='--', alpha=0.7)
    fig.suptitle('Feature Importance Verification', fontsize=20, y=0.99)
    plt.tight_layout()
    plt.subplots_adjust(top=0.93)
    plt.show()


def main():
    """Notebook-export compatibility entrypoint."""
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
