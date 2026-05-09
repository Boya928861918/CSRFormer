#!/opt/conda/bin/python
"""
Source notebook: P6_model_test.ipynb
Purpose: Evaluate trained CSRFormer checkpoints and export test/validation predictions.
Upstream inputs: LMDB datasets, normalization statistics, and trained model checkpoints.
Downstream outputs: Prediction parquet files and evaluation artifacts.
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
from sklearn.metrics import r2_score
from sklearn.metrics import mean_squared_error
from Dataloader_level import create_dataloader, compute_dataset_statistics, NormalizationTransform, VerticalDataCollator
from LMDB_loader import create_lmdb_dataloader, LMDBRadiationDataset
from model import HybridRadiationModel
from matplotlib import pyplot as plt
import matplotlib as mpl
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER
import cartopy.crs as ccrs
device = 'cuda:0'

# ---- Notebook cell 2: top-level definitions/configuration ----
def draw_plt(x_, y_, z_, plt_name, title, lon_min, lon_max, lat_min, lat_max, vmin = None, vmax = None, cmap = 'jet', ocean_mask=None):
        proj = ccrs.PlateCarree()
        # fig, ax = plt.subplots(1,1,figsize=(28,5), subplot_kw={'projection': proj})

        plt.figure(num=None, figsize=(18, 6), dpi=80, facecolor='w', edgecolor='k')
        ax = plt.axes(projection=ccrs.PlateCarree())

        ax.coastlines(resolution='110m')    # draw coastlines
        gl=ax.gridlines(draw_labels=True,linestyle=":",linewidth=0.3 ,x_inline=False, y_inline=False,color='k')
        gl.xformatter = LONGITUDE_FORMATTER  #format the axes as longitude/latitude            
        gl.yformatter = LATITUDE_FORMATTER
        extent = [lon_min, lon_max, lat_min, lat_max]
        #         z_[ocean_mask==0] = np.nan
        print('start!')

        #set the figure font
        font = {'family' : 'serif',
                'color'  : 'darkred',
                'weight' : 'normal',
                'size'   : 16,
                }

        print(vmax)
        img = ax.pcolormesh(x_, y_, z_,cmap=cmap, vmax=vmax, vmin=vmin)
        cbar = plt.colorbar(img, ax=ax)

        print('OK!')


        plt.xticks(fontsize=8)
        plt.yticks(fontsize=8)
        plt.title(title+plt_name, fontsize=15)
        plt.show()

# ---- Notebook cell 3: top-level definitions/configuration ----
path_model = "/work10/boyang/LW_Clear_Sky_ML_Program/model/"

# ---- Notebook cell 4: top-level definitions/configuration ----
lmdb_path = '/work10/boyang/LW_Clear_Sky_ML_Program/train_data/dataset_2018_clear.lmdb'
lmdb_path = '/work10/boyang/LW_Clear_Sky_ML_Program/train_data/dataset_2018_clear_without_MODIS.lmdb'
train_loader = create_lmdb_dataloader(
    lmdb_path,
    batch_size=256,
    num_workers=8
)
dataset = train_loader.dataset

# ---- Notebook cell 5: top-level definitions/configuration ----
stats_path = '/work10/boyang/LW_Clear_Sky_ML_Program/train_data/dataset_clear_stats.pkl'
transform = NormalizationTransform(stats)

if RUN_AS_SCRIPT:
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
    stats

# ---- Notebook cell 6: top-level definitions/configuration ----
train_loader_transformed = create_lmdb_dataloader(
    lmdb_path,
    batch_size=256,
    num_workers=8, 
    transform=transform,
)
dataset_transformed = train_loader_transformed.dataset
test_loader = DataLoader(
    dataset=dataset_transformed, 
    batch_size=256,
    shuffle=False, 
    num_workers=8,
    collate_fn=VerticalDataCollator() 
)

# ---- Notebook cell 7: top-level definitions/configuration ----
def contains_nan(tensor):
    """Check whether a tensor contains NaN values"""
    return torch.isnan(tensor).any().item()
def contains_inf(tensor):
    """Check whether a tensor contains Inf values"""
    return torch.isinf(tensor).any().item()
def is_valid_batch(batch):
    """Check whether all tensors in the batch are valid (no NaN or Inf)"""
    for key in ['era5_vertical', 'merra2_vertical', 'planar', 'targets']:
        if contains_nan(batch[key]) or contains_inf(batch[key]):
            return False
    return True

# ---- Notebook cell 8: top-level definitions/configuration ----
class WeightedMSEWithAlbedoPenalty(nn.Module):
    """
    A custom loss function that includes:
    1. 1. weighted MSE loss terms for shortwave and longwave outputs.
    2. 2. a physical penalty that constrains shortwave albedo to the range [lower_bound, upper_bound].
    """
    def __init__(self, sw_weight=0.5, lw_weight=1, lambda_phys=0.2, albedo_weight=0.5,
                 albedo_lower_bound=0.01, albedo_upper_bound=0.4):
        """
        Initializer
        Args:
            sw_weight (float): Weight for the shortwave MSE term.
            lw_weight (float): Weight for the longwave MSE term.
            lambda_phys (float): Hyperparameter controlling the physical-penalty term.
            albedo_lower_bound (float): Lower albedo bound used by the physical constraint.
            albedo_upper_bound (float): Upper albedo bound used by the physical constraint.
        """
        super().__init__()
        self.mse_loss = nn.MSELoss()
        self.sw_weight = sw_weight
        self.lw_weight = lw_weight
        self.albedo_weight = albedo_weight
        self.lambda_phys = lambda_phys
        self.lower_bound = albedo_lower_bound
        self.upper_bound = albedo_upper_bound

    def forward(self, output_sw, target_sw, output_lw, target_lw, sw_in, stats):
        loss_sw = self.mse_loss(output_sw, target_sw)
        loss_lw = self.mse_loss(output_lw, target_lw)
        weighted_mse_loss = self.sw_weight * loss_sw + self.lw_weight * loss_lw
        
        safe_sw_in = torch.where(sw_in > 1e-6, sw_in, torch.tensor(1.0, device=sw_in.device))
        output_sw = output_sw * stats['targets'][1][0] + stats['targets'][0][0]
        target_sw = target_sw * stats['targets'][1][0] + stats['targets'][0][0]

        predicted_albedo = output_sw / safe_sw_in.unsqueeze(1)
        true_albedo = target_sw / safe_sw_in.unsqueeze(1)
        penalty_lower = F.relu(self.lower_bound - predicted_albedo)
        penalty_upper = F.relu(predicted_albedo - self.upper_bound)

        physical_penalty_loss = (penalty_lower + penalty_upper).mean()

        loss_albedo = self.mse_loss(predicted_albedo, true_albedo)

        total_loss = weighted_mse_loss + self.lambda_phys * physical_penalty_loss + self.albedo_weight * loss_albedo
        
        return total_loss

# ---- Notebook cell 9: top-level definitions/configuration ----
model = HybridRadiationModel(device).to(device)
valid_loss, r2_SW, r2_LW = 0.0, 0.0, 0.0
output_path = "/work10/boyang/LW_Clear_Sky_ML_Program/model_outputs_without_MODIS.parquet"
y_true, y_pred = [], []
results_list = []
n_r2 = 0
planar_columns = ["Lon_SSF", "Lat_SSF", "SZA_SSF", "RZA_SSF", "VZA_SSF", "SST", "AOD", 
                    "Clear_Frac", "wind_U", "wind_V", 
                    "Solar_SSF", "Hour", "DayOfYear"] # The input column is named date, but in practice it stores the hour
all_columns = planar_columns + ['True_SW_Flux', 'True_LW_Flux', 'Pred_SW_Flux', 'Pred_LW_Flux']
final_results_df = pd.DataFrame(np.vstack(results_list), columns=all_columns)
final_results_df = pd.read_parquet(output_path)

if RUN_AS_SCRIPT:
    model.load_state_dict(torch.load("/work10/boyang/LW_Clear_Sky_ML_Program/model/model_dropout_decay_without_location/model_epoch_150.pth"))
    model.eval()
    with torch.no_grad():
        for i, batch in tqdm(enumerate(test_loader), desc="Testing", total=len(test_loader)):
            # original_planar = batch["planar"]

            # planar_without_solar = torch.cat([

            # batch["planar"] = planar_without_solar
            ori_batch_planar = batch["planar"] * stats['planar'][1] + stats['planar'][0]
            sst_k = (ori_batch_planar[:, 5] + 273.15).to(device)
            Solar = ori_batch_planar[:, 10].to(device)
            Lon_SSF = ori_batch_planar[:, 0].to(device)
            Lat_SSF = ori_batch_planar[:, 1].to(device)

            ori_SZA = ori_batch_planar[:, 2].to(device)
            cos_SZA = (torch.cos(ori_SZA*np.pi/180) - 0.7852452) / 0.14707759
            enhanced_planar = torch.cat([ori_SZA.unsqueeze(1), batch["planar"][:, 5:7].to(device), batch["planar"][:, 8:].to(device), cos_SZA.unsqueeze(1)], dim=1) 
            # Skip longitude, latitude, RZA, VZA, and Clear Fraction
            batch["planar"] = enhanced_planar

            outputs = model(
                era5_data=batch["era5_vertical"].to(device).float(),
                merra2_data=batch["merra2_vertical"].to(device).float(),
                planar_feats=batch["planar"].to(device).float(), 
                sst_k=sst_k.float()
            )
            pred_sw_norm_np = outputs[0].flatten().cpu().numpy()
            pred_sw_unnorm_np = pred_sw_norm_np * stats['targets'][1][0] + stats['targets'][0][0]

            pred_lw_unnorm_np = outputs[1].flatten().cpu().numpy()

            true_targets_unnorm = batch["targets"].cpu() * stats['targets'][1] + stats['targets'][0]

            batch_results = np.hstack([
                ori_batch_planar.numpy(),
                true_targets_unnorm.numpy(),
                pred_sw_unnorm_np[:, np.newaxis], 
                pred_lw_unnorm_np[:, np.newaxis], 

            ]).astype(np.float32)



            # batch_planar_df = pd.DataFrame(ori_batch_planar.numpy(), columns=planar_columns)
            # batch_targets_df = pd.DataFrame(true_targets_unnorm.numpy(), columns=['True_SW_Flux', 'True_LW_Flux'])
            # batch_pred_df = pd.DataFrame(data=np.concatenate(y_pred, axis=1).T*stats['targets'][1]+stats['targets'][0], 
            # results_list.append(batch_results_df)
            results_list.append(batch_results)
    for col in final_results_df.columns:
        if 'Flux' in col or 'SSF' in col or 'SST' in col or 'AOD' in col:
             final_results_df[col] = final_results_df[col].astype(np.float32)
    final_results_df.to_parquet(output_path, index=False)
    print(f"Model output successfully saved to: {output_path}")
    print("Preview of the first five rows:")
    print(final_results_df.head())

# ---- Notebook cell 10: top-level definitions/configuration ----
# No top-level definitions extracted from this cell.

# ---- Notebook cell 11: top-level definitions/configuration ----
df_results = pd.read_parquet("/work10/boyang/LW_Clear_Sky_ML_Program/model_outputs.parquet")
df_results['True_albedo'] = df_results['True_SW_Flux']/df_results['Solar_SSF']
df_results['Pred_albedo'] = df_results['Pred_SW_Flux']/df_results['Solar_SSF']
y_LW_pred = df_results['Pred_LW_Flux'].to_numpy()
y_LW_true = df_results['True_LW_Flux'].to_numpy()

if RUN_AS_SCRIPT:
    plt.hist(y_LW_pred, bins = np.linspace(200, 400, 100), density=True, cumulative=False, histtype='step', label='true')
    plt.hist(y_LW_true, bins = np.linspace(200, 400, 100), density=True, cumulative=False, histtype='step', label='pred')
    plt.legend()
    plt.title('Clear-sky albedo probability density function plot', y=1.03, fontsize = 13)
    plt.xlabel('Clear-sky albedo')
    plt.ylabel('Frequency')

# ---- Notebook cell 12: top-level definitions/configuration ----
valid_r2 = r2_score(y_LW_pred, y_LW_true)
valid_mse = mean_squared_error(y_LW_pred,y_LW_true) ** 0.5
LW_R2 = valid_r2
LW_RMSE = valid_mse
LW_N = len(y_LW_pred)

if RUN_AS_SCRIPT:
    print(LW_RMSE)
    print(LW_R2)

# ---- Notebook cell 13: top-level definitions/configuration ----
LW_h, LW_x, LW_y, LW__ = plt.hist2d(np.squeeze(y_LW_true), np.squeeze(y_LW_pred), bins=102,range=[[-0.01,400],[-0.01,400]])
LW_h[LW_h<1] = np.nan

# ---- Notebook cell 14: top-level definitions/configuration ----
fig = plt.figure(figsize=(10,8))
ax = fig.add_subplot()
pm = ax.pcolormesh(LW_x, LW_y, np.log10(LW_h), cmap='nipy_spectral', vmin=0, vmax=6, zorder=10)
cb = fig.colorbar(pm)
tks = [0, 1, 2, 3, 4, 5, 6]

if RUN_AS_SCRIPT:
    ax.plot([-1000,1000], [-1000,1000], color='k', ls='--', zorder=20)
    ax.set_xlim([-0.01, 400.0])
    ax.set_ylim([-0.01, 400.0])
    ax.set_xlabel('Model', fontsize=18)
    ax.set_ylabel('CERES SSF', fontsize=18)
    ax.set_title('Clear-sky LW flux', fontsize=22, y=1.03)
    ax.text(0.03, 0.85, f'N = {LW_N} \nRMSE = {LW_RMSE:.3f}\nR² = {LW_R2:.2f}', fontsize=18, zorder=100)
    ax.grid(zorder=-10)
    ax.set_aspect('equal')
    cb.set_ticks(tks)
    cb.set_ticklabels([f'1e{t}' for t in tks])
    cb.set_label('Number of points in each bin', fontsize=18)

# ---- Notebook cell 15: top-level definitions/configuration ----
y_SW_pred = df_results['Pred_SW_Flux'].to_numpy()
y_SW_true = df_results['True_SW_Flux'].to_numpy()
valid_r2 = r2_score(y_SW_pred, y_SW_true)
valid_mse = mean_squared_error(y_SW_pred,y_SW_true) ** 0.5
SW_R2 = valid_r2
SW_RMSE = valid_mse
SW_N = len(y_SW_pred)
SW_h, SW_x, SW_y, SW__ = plt.hist2d(np.squeeze(y_SW_true), np.squeeze(y_SW_pred), bins=102,range=[[-0.01,400],[-0.01,400]])
SW_h[SW_h<1] = np.nan

# ---- Notebook cell 16: top-level definitions/configuration ----
fig = plt.figure(figsize=(10,8))
ax = fig.add_subplot()
pm = ax.pcolormesh(SW_x, SW_y, np.log10(SW_h), cmap='nipy_spectral', vmin=0, vmax=6, zorder=10)
cb = fig.colorbar(pm)
tks = [0, 1, 2, 3, 4, 5, 6]

if RUN_AS_SCRIPT:
    ax.plot([-1000,1000], [-1000,1000], color='k', ls='--', zorder=20)
    ax.set_xlim([-0.01, 400.0])
    ax.set_ylim([-0.01, 400.0])
    ax.set_xlabel('Model', fontsize=18)
    ax.set_ylabel('CERES SSF', fontsize=18)
    ax.set_title('Clear-sky SW flux', fontsize=22, y=1.03)
    ax.text(0.03, 0.85, f'N = {SW_N} \nRMSE = {SW_RMSE:.3f}\nR² = {SW_R2:.2f}', fontsize=18, zorder=100)
    ax.grid(zorder=-10)
    ax.set_aspect('equal')
    cb.set_ticks(tks)
    cb.set_ticklabels([f'1e{t}' for t in tks])
    cb.set_label('Number of points in each bin', fontsize=18)

# ---- Notebook cell 17: top-level definitions/configuration ----
y_SW_pred = df_results['Pred_albedo'].to_numpy()
y_SW_true = df_results['True_albedo'].to_numpy()
valid_r2 = r2_score(y_SW_pred, y_SW_true)
valid_mse = mean_squared_error(y_SW_pred,y_SW_true) ** 0.5
albedo_R2 = valid_r2
albedo_RMSE = valid_mse
albedo_N = len(y_SW_pred)
albedo_h, albedo_x, albedo_y, albedo__ = plt.hist2d(np.squeeze(y_SW_true), np.squeeze(y_SW_pred), bins=102,range=[[-0.01,1],[-0.01,1]])
albedo_h[albedo_h<1] = np.nan

# ---- Notebook cell 18: top-level definitions/configuration ----
fig = plt.figure(figsize=(10,8))
ax = fig.add_subplot()
pm = ax.pcolormesh(albedo_x, albedo_y, np.log10(albedo_h), cmap='nipy_spectral', vmin=0, vmax=6, zorder=10)
cb = fig.colorbar(pm)
tks = [0, 1, 2, 3, 4, 5, 6]

if RUN_AS_SCRIPT:
    ax.plot([-1000,1000], [-1000,1000], color='k', ls='--', zorder=20)
    ax.set_xlim([-0.01, 1])
    ax.set_ylim([-0.01, 1])
    ax.set_xlabel('Model', fontsize=18)
    ax.set_ylabel('CERES SSF', fontsize=18)
    ax.set_title('Clear-sky albedo', fontsize=22, y=1.03)
    ax.text(0.03, 0.85, f'N = {albedo_N} \nRMSE = {albedo_RMSE:.3f}\nR² = {albedo_R2:.2f}', fontsize=18, zorder=100)
    ax.grid(zorder=-10)
    ax.set_aspect('equal')
    cb.set_ticks(tks)
    cb.set_ticklabels([f'1e{t}' for t in tks])
    cb.set_label('Number of points in each bin', fontsize=18)

# ---- Notebook cell 19: top-level definitions/configuration ----
import matplotlib.pyplot as plt
import numpy as np
fig, axs = plt.subplots(1, 3, figsize=(24, 7), dpi=100)
cbar_ticks = [0, 1, 2, 3, 4, 5, 6]
cbar_labels = [f'1e{t}' for t in cbar_ticks]
ax = axs[0]
pm1 = ax.pcolormesh(SW_x, SW_y, np.log10(SW_h), cmap='nipy_spectral', vmin=0, vmax=6, zorder=10)
ax = axs[1]
pm2 = ax.pcolormesh(LW_x, LW_y, np.log10(LW_h), cmap='nipy_spectral', vmin=0, vmax=6, zorder=10)
ax = axs[2]
pm3 = ax.pcolormesh(albedo_x, albedo_y, np.log10(albedo_h), cmap='nipy_spectral', vmin=0, vmax=6, zorder=10)
cbar_ax = fig.add_axes([0.94, 0.15, 0.015, 0.7]) # [left, bottom, width, height]
cb = fig.colorbar(pm3, cax=cbar_ax) # Reuse the mapping from the last plot because vmin/vmax are identical

if RUN_AS_SCRIPT:
    ax.plot([-100, 400], [-100, 400], color='k', ls='--', zorder=20) # Adjust the diagonal line for the SW range
    ax.set_xlim([0, 400])  # Adjust this to the actual SW range if needed (for example 0-1300)
    ax.set_ylim([0, 400])
    ax.set_xlabel('Model ($W/m^2$)', fontsize=16)
    ax.set_ylabel('CERES SSF ($W/m^2$)', fontsize=16)
    ax.set_title('(a) Clear-sky SW Flux', fontsize=20, y=1.02)
    ax.text(0.05, 0.85, f'N = {SW_N} \nRMSE = {SW_RMSE:.3f}\nR² = {SW_R2:.2f}', 
            transform=ax.transAxes, fontsize=16, zorder=100,
            bbox=dict(facecolor='white', alpha=0.8, edgecolor='none')) # Add a background box to prevent overlap
    ax.grid(zorder=-10)
    ax.set_aspect('equal')
    ax.plot([-100, 1000], [-100, 1000], color='k', ls='--', zorder=20)
    ax.set_xlim([100, 400]) # Adjust this to the actual LW range if needed (typically 150-350)
    ax.set_ylim([100, 400])
    ax.set_xlabel('Model ($W/m^2$)', fontsize=16)
    ax.set_title('(b) Clear-sky LW Flux', fontsize=20, y=1.02)
    ax.text(0.05, 0.85, f'N = {LW_N} \nRMSE = {LW_RMSE:.3f}\nR² = {LW_R2:.2f}', 
            transform=ax.transAxes, fontsize=16, zorder=100,
            bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))
    ax.grid(zorder=-10)
    ax.set_aspect('equal')
    ax.plot([-100, 100], [-100, 100], color='k', ls='--', zorder=20)
    ax.set_xlim([-0.01, 1])
    ax.set_ylim([-0.01, 1])
    ax.set_xlabel('Model', fontsize=16)
    ax.set_title('(c) Clear-sky Albedo', fontsize=20, y=1.02)
    ax.text(0.05, 0.85, f'N = {albedo_N} \nRMSE = {albedo_RMSE:.3f}\nR² = {albedo_R2:.2f}', 
            transform=ax.transAxes, fontsize=16, zorder=100,
            bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))
    ax.grid(zorder=-10)
    ax.set_aspect('equal')
    plt.subplots_adjust(right=0.92, wspace=0.25) # Adjust subplot spacing
    cb.set_ticks(cbar_ticks)
    cb.set_ticklabels(cbar_labels)
    cb.set_label('Number of points in each bin', fontsize=16)
    fig.suptitle('Performance Evaluation on Test Set', fontsize=24, fontweight='bold', y=1.02)
    plt.show()

# ---- Notebook cell 20: top-level definitions/configuration ----
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from sklearn.metrics import r2_score
import warnings
file_path = "/work10/boyang/LW_Clear_Sky_ML_Program/model_outputs.parquet"
GRID_RES = 1.0  # Grid resolution in degrees; 1.0, 2.0, or 2.5 are typical choices
MIN_SAMPLES = 20  # Minimum sample count required to compute R2 for a grid cell
df = pd.read_parquet(file_path)
df['Lon_SSF'] = np.where(df['Lon_SSF'] > 180, df['Lon_SSF'] - 360, df['Lon_SSF'])
valid_solar_mask = df['Solar_SSF'] > 10.0
df_albedo = df[valid_solar_mask].copy()
df_albedo['True_Albedo'] = df_albedo['True_SW_Flux'] / df_albedo['Solar_SSF']
df_albedo['Pred_Albedo'] = df_albedo['Pred_SW_Flux'] / df_albedo['Solar_SSF']
df_albedo = df_albedo[(df_albedo['True_Albedo'] >= 0) & (df_albedo['True_Albedo'] <= 1.0)]
def calculate_spatial_r2(dataframe, true_col, pred_col, resolution, min_samples):
    """
    Compute spatial-grid R2
    """
    # Create longitude/latitude grid indices
    dataframe['lat_bin'] = (np.floor(dataframe['Lat_SSF'] / resolution) * resolution + resolution / 2).astype(np.float32)
    dataframe['lon_bin'] = (np.floor(dataframe['Lon_SSF'] / resolution) * resolution + resolution / 2).astype(np.float32)

    # Group by grid cell
    grouped = dataframe.groupby(['lat_bin', 'lon_bin'])

    results = []
    
    # Loop over each grid cell and compute R2
    # A loop is a bit slower here, but it keeps the logic clear and is acceptable for tens of thousands of grid cells.
    for (lat, lon), group in grouped:
        if len(group) < min_samples:
            continue
        
        y_true = group[true_col].values
        y_pred = group[pred_col].values
        
        # Compute R2
        try:
            r2 = r2_score(y_true, y_pred)
            # In rare cases R2 can become negative infinity; clip it for plotting if desired
            if r2 < -1: r2 = -1 
        except:
            r2 = np.nan
            
        results.append({'lat': lat, 'lon': lon, 'r2': r2, 'count': len(group)})

    return pd.DataFrame(results)
sw_r2_map = calculate_spatial_r2(df, 'True_SW_Flux', 'Pred_SW_Flux', GRID_RES, MIN_SAMPLES)
lw_r2_map = calculate_spatial_r2(df, 'True_LW_Flux', 'Pred_LW_Flux', GRID_RES, MIN_SAMPLES)
alb_r2_map = calculate_spatial_r2(df_albedo, 'True_Albedo', 'Pred_Albedo', GRID_RES, MIN_SAMPLES)
def plot_global_map(data, value_col, title, vmin=0, vmax=1, cmap='viridis'):
    """
    Plot the global distribution map
    """
    plt.figure(figsize=(12, 6))
    ax = plt.axes(projection=ccrs.PlateCarree())
    ax.add_feature(cfeature.COASTLINE, linewidth=0.8)
    ax.add_feature(cfeature.BORDERS, linestyle=':', alpha=0.5)
    
    # Convert the pivot table to a grid matrix for pcolormesh plotting (faster than scatter and fills the grid)
    # Use scatter here because the grid may contain gaps
    sc = ax.scatter(data['lon'], data['lat'], c=data[value_col], 
                    transform=ccrs.PlateCarree(), 
                    cmap=cmap, s=15, marker='s', vmin=vmin, vmax=vmax, alpha=0.9)
    
    cbar = plt.colorbar(sc, orientation='horizontal', pad=0.05, aspect=40, shrink=0.8)
    cbar.set_label('$R^2$ Score')
    
    plt.title(title, fontsize=16)
    plt.tight_layout()
    plt.show()

if RUN_AS_SCRIPT:
    warnings.filterwarnings('ignore')
    print("Loading data...")
    print("Processing data and computing albedo...")
    print("Computing the Shortwave Flux R2 distribution...")
    print("Computing the Longwave Flux R2 distribution...")
    print("Computing the Albedo R2 distribution...")
    plot_global_map(sw_r2_map, 'r2', 
                    f'Clear-Sky Shortwave Flux $R^2$ (Res: {GRID_RES}$^\circ$)', 
                    vmin=0.6, vmax=0.85, cmap='RdYlBu_r')
    plot_global_map(lw_r2_map, 'r2', 
                    f'Clear-Sky Longwave Flux $R^2$ (Res: {GRID_RES}$^\circ$)', 
                    vmin=0.8, vmax=1.0, cmap='RdYlBu_r')
    plot_global_map(alb_r2_map, 'r2', 
                    f'Clear-Sky Albedo $R^2$ (Res: {GRID_RES}$^\circ$)', 
                    vmin=0.8, vmax=1.0, cmap='RdYlBu_r')

# ---- Notebook cell 21: top-level definitions/configuration ----
def calc_r2(group):
    if len(group) < 25:
        return np.nan
    r = r2_score(group.iloc[:, 0], group.iloc[:, 1])
    return r
def func_get_annual_R2_5d(df,var_need, lat_max, lat_min, lon_max, lon_min):
    bins_lat = np.arange(lat_min, lat_max + 0.1, 5)
    bins_lon = np.arange(lon_min, lon_max + 0.1, 5)
    dim_lat=len(bins_lat)
    dim_lon=len(bins_lon)

    bins1=pd.cut(df['Lat_SSF'],bins_lat)
    bins2=pd.cut(df['Lon_SSF'],bins_lon)
    # bins3=pd.cut(df['Day'],bins_day)
    data_vector = df.groupby([bins1,bins2],observed=False)[var_need].apply(calc_r2)
    data_matrix = data_vector.unstack()
    data_year = data_matrix.values

    return data_year

# ---- Notebook cell 22: top-level definitions/configuration ----
def load_validation_set():
    """Load the validation set."""
    # 1. Load statistics
    stats_path = '/work10/boyang/LW_Clear_Sky_ML_Program/train_data/dataset_clear_stats.pkl'
    with open(stats_path, 'rb') as f:
        stats = pickle.load(f)
    
    # 2. Create the transform
    transform = NormalizationTransform(stats)
    
    # 3. Load the raw datasets
    lmdb_path_2019 = '/work10/boyang/LW_Clear_Sky_ML_Program/train_data/dataset_2019_clear.lmdb'
    lmdb_path_2020 = '/work10/boyang/LW_Clear_Sky_ML_Program/train_data/dataset_2020_clear.lmdb'
    
    dataset_2019 = LMDBRadiationDataset(lmdb_path=lmdb_path_2019, transform=transform)
    dataset_2020 = LMDBRadiationDataset(lmdb_path=lmdb_path_2020, transform=transform)
    full_dataset = ConcatDataset([dataset_2019, dataset_2020])
    
    # 4. Load validation indices
    valid_indices_path = "/work10/boyang/LW_Clear_Sky_ML_Program/train_data/valid_indices.pkl"
    with open(valid_indices_path, 'rb') as f:
        valid_indices = pickle.load(f)
    
    # 5. Create the validation subset
    valid_dataset = Subset(full_dataset, valid_indices)
    
    # 6. Create the data loader
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=128,
        shuffle=False,
        num_workers=8,
        collate_fn=VerticalDataCollator(),
        pin_memory=True
    )
    
    return valid_loader, stats

# ---- Notebook cell 23: top-level definitions/configuration ----
valid_loader, stats = load_validation_set()
model = HybridRadiationModel(device).to(device)
valid_loss, r2_SW, r2_LW = 0.0, 0.0, 0.0
validation_output_path = "/work10/boyang/LW_Clear_Sky_ML_Program/model_validation_outputs.parquet"
y_true, y_pred = [], []
results_list = []
n_r2 = 0
planar_columns = ["Lon_SSF", "Lat_SSF", "SZA_SSF", "RZA_SSF", "VZA_SSF", "SST", "AOD", 
                    "Clear_Frac", "wind_U", "wind_V", 
                    "Solar_SSF", "Hour", "DayOfYear"] # The input column is named date, but in practice it stores the hour
all_columns = planar_columns + ['True_SW_Flux', 'True_LW_Flux', 'Pred_SW_Flux', 'Pred_LW_Flux']
final_results_df = pd.DataFrame(np.vstack(results_list), columns=all_columns)
final_results_df = pd.read_parquet(validation_output_path)

if RUN_AS_SCRIPT:
    model.load_state_dict(torch.load("/work10/boyang/LW_Clear_Sky_ML_Program/model/model_dropout_decay_without_location/model_epoch_150.pth"))
    model.eval()
    with torch.no_grad():
        for i, batch in tqdm(enumerate(valid_loader), desc="Validating", total=len(valid_loader)):
            # original_planar = batch["planar"]

            # planar_without_solar = torch.cat([

            # batch["planar"] = planar_without_solar
            ori_batch_planar = batch["planar"] * stats['planar'][1] + stats['planar'][0]
            sst_k = (ori_batch_planar[:, 5] + 273.15).to(device)
            Solar = ori_batch_planar[:, 10].to(device)
            Lon_SSF = ori_batch_planar[:, 0].to(device)
            Lat_SSF = ori_batch_planar[:, 1].to(device)

            ori_SZA = ori_batch_planar[:, 2].to(device)
            cos_SZA = (torch.cos(ori_SZA*np.pi/180) - 0.7852452) / 0.14707759
            enhanced_planar = torch.cat([ori_SZA.unsqueeze(1), batch["planar"][:, 5:7].to(device), batch["planar"][:, 8:].to(device), cos_SZA.unsqueeze(1)], dim=1) 
            # Skip longitude, latitude, RZA, VZA, and Clear Fraction
            batch["planar"] = enhanced_planar

            outputs = model(
                era5_data=batch["era5_vertical"].to(device).float(),
                merra2_data=batch["merra2_vertical"].to(device).float(),
                planar_feats=batch["planar"].to(device).float(), 
                sst_k=sst_k.float()
            )
            pred_sw_norm_np = outputs[0].flatten().cpu().numpy()
            pred_sw_unnorm_np = pred_sw_norm_np * stats['targets'][1][0] + stats['targets'][0][0]

            pred_lw_unnorm_np = outputs[1].flatten().cpu().numpy()

            true_targets_unnorm = batch["targets"].cpu() * stats['targets'][1] + stats['targets'][0]

            batch_results = np.hstack([
                ori_batch_planar.numpy(),
                true_targets_unnorm.numpy(),
                pred_sw_unnorm_np[:, np.newaxis], 
                pred_lw_unnorm_np[:, np.newaxis], 

            ]).astype(np.float32)

            # batch_planar_df = pd.DataFrame(ori_batch_planar.numpy(), columns=planar_columns)
            # batch_targets_df = pd.DataFrame(true_targets_unnorm.numpy(), columns=['True_SW_Flux', 'True_LW_Flux'])
            # batch_pred_df = pd.DataFrame(data=np.concatenate(y_pred, axis=1).T*stats['targets'][1]+stats['targets'][0], 
            # results_list.append(batch_results_df)
            results_list.append(batch_results)
    for col in final_results_df.columns:
        if 'Flux' in col or 'SSF' in col or 'SST' in col or 'AOD' in col:
             final_results_df[col] = final_results_df[col].astype(np.float32)
    final_results_df.to_parquet(validation_output_path, index=False)
    print(f"Model output successfully saved to: {validation_output_path}")
    print("Preview of the first five rows:")
    print(final_results_df.head())

# ---- Notebook cell 24: top-level definitions/configuration ----
df_results = pd.read_parquet("/work10/boyang/LW_Clear_Sky_ML_Program/model_validation_outputs.parquet")
df_results['True_albedo'] = df_results['True_SW_Flux']/df_results['Solar_SSF']
df_results['Pred_albedo'] = df_results['Pred_SW_Flux']/df_results['Solar_SSF']
y_LW_pred = df_results['Pred_LW_Flux'].to_numpy()
y_LW_true = df_results['True_LW_Flux'].to_numpy()

if RUN_AS_SCRIPT:
    plt.hist(y_LW_pred, bins = np.linspace(200, 400, 100), density=True, cumulative=False, histtype='step', label='true')
    plt.hist(y_LW_true, bins = np.linspace(200, 400, 100), density=True, cumulative=False, histtype='step', label='pred')
    plt.legend()
    plt.title('Clear-sky albedo probability density function plot', y=1.03, fontsize = 13)
    plt.xlabel('Clear-sky albedo')
    plt.ylabel('Frequency')

# ---- Notebook cell 25: top-level definitions/configuration ----
# No top-level definitions extracted from this cell.

if RUN_AS_SCRIPT:
    df_results[df_results['True_albedo']>0.5]

# ---- Notebook cell 26: top-level definitions/configuration ----
valid_r2 = r2_score(y_LW_pred, y_LW_true)
valid_mse = mean_squared_error(y_LW_pred,y_LW_true) ** 0.5
LW_R2 = valid_r2
LW_RMSE = valid_mse
LW_N = len(y_LW_pred)

if RUN_AS_SCRIPT:
    print(LW_RMSE)
    print(LW_R2)

# ---- Notebook cell 27: top-level definitions/configuration ----
LW_h, LW_x, LW_y, LW__ = plt.hist2d(np.squeeze(y_LW_true), np.squeeze(y_LW_pred), bins=102,range=[[-0.01,400],[-0.01,400]])
LW_h[LW_h<1] = np.nan

# ---- Notebook cell 28: top-level definitions/configuration ----
fig = plt.figure(figsize=(10,8))
ax = fig.add_subplot()
pm = ax.pcolormesh(LW_x, LW_y, np.log10(LW_h), cmap='nipy_spectral', vmin=0, vmax=6, zorder=10)
cb = fig.colorbar(pm)
tks = [0, 1, 2, 3, 4, 5, 6]

if RUN_AS_SCRIPT:
    ax.plot([-1000,1000], [-1000,1000], color='k', ls='--', zorder=20)
    ax.set_xlim([-0.01, 400.0])
    ax.set_ylim([-0.01, 400.0])
    ax.set_xlabel('Model', fontsize=18)
    ax.set_ylabel('CERES SSF', fontsize=18)
    ax.set_title('Clear-sky LW flux', fontsize=22, y=1.03)
    ax.text(0.03, 0.85, f'N = {LW_N} \nRMSE = {LW_RMSE:.3f}\nR² = {LW_R2:.2f}', fontsize=18, zorder=100)
    ax.grid(zorder=-10)
    ax.set_aspect('equal')
    cb.set_ticks(tks)
    cb.set_ticklabels([f'1e{t}' for t in tks])
    cb.set_label('Number of points in each bin', fontsize=18)

# ---- Notebook cell 29: top-level definitions/configuration ----
y_SW_pred = df_results['Pred_SW_Flux'].to_numpy()
y_SW_true = df_results['True_SW_Flux'].to_numpy()
valid_r2 = r2_score(y_SW_pred, y_SW_true)
valid_mse = mean_squared_error(y_SW_pred,y_SW_true) ** 0.5
SW_R2 = valid_r2
SW_RMSE = valid_mse
SW_N = len(y_SW_pred)
SW_h, SW_x, SW_y, SW__ = plt.hist2d(np.squeeze(y_SW_true), np.squeeze(y_SW_pred), bins=102,range=[[-0.01,400],[-0.01,400]])
SW_h[SW_h<1] = np.nan

# ---- Notebook cell 30: top-level definitions/configuration ----
fig = plt.figure(figsize=(10,8))
ax = fig.add_subplot()
pm = ax.pcolormesh(SW_x, SW_y, np.log10(SW_h), cmap='nipy_spectral', vmin=0, vmax=6, zorder=10)
cb = fig.colorbar(pm)
tks = [0, 1, 2, 3, 4, 5, 6]

if RUN_AS_SCRIPT:
    ax.plot([-1000,1000], [-1000,1000], color='k', ls='--', zorder=20)
    ax.set_xlim([-0.01, 400.0])
    ax.set_ylim([-0.01, 400.0])
    ax.set_xlabel('Model', fontsize=18)
    ax.set_ylabel('CERES SSF', fontsize=18)
    ax.set_title('Clear-sky SW flux', fontsize=22, y=1.03)
    ax.text(0.03, 0.85, f'N = {SW_N} \nRMSE = {SW_RMSE:.3f}\nR² = {SW_R2:.2f}', fontsize=18, zorder=100)
    ax.grid(zorder=-10)
    ax.set_aspect('equal')
    cb.set_ticks(tks)
    cb.set_ticklabels([f'1e{t}' for t in tks])
    cb.set_label('Number of points in each bin', fontsize=18)

# ---- Notebook cell 31: top-level definitions/configuration ----
y_SW_pred = df_results['Pred_albedo'].to_numpy()
y_SW_true = df_results['True_albedo'].to_numpy()
valid_r2 = r2_score(y_SW_pred, y_SW_true)
valid_mse = mean_squared_error(y_SW_pred,y_SW_true) ** 0.5
albedo_R2 = valid_r2
albedo_RMSE = valid_mse
albedo_N = len(y_SW_pred)
albedo_h, albedo_x, albedo_y, albedo__ = plt.hist2d(np.squeeze(y_SW_true), np.squeeze(y_SW_pred), bins=102,range=[[-0.01,1],[-0.01,1]])
albedo_h[albedo_h<1] = np.nan

# ---- Notebook cell 32: top-level definitions/configuration ----
fig = plt.figure(figsize=(10,8))
ax = fig.add_subplot()
pm = ax.pcolormesh(albedo_x, albedo_y, np.log10(albedo_h), cmap='nipy_spectral', vmin=0, vmax=6, zorder=10)
cb = fig.colorbar(pm)
tks = [0, 1, 2, 3, 4, 5, 6]

if RUN_AS_SCRIPT:
    ax.plot([-1000,1000], [-1000,1000], color='k', ls='--', zorder=20)
    ax.set_xlim([-0.01, 1])
    ax.set_ylim([-0.01, 1])
    ax.set_xlabel('Model', fontsize=18)
    ax.set_ylabel('CERES SSF', fontsize=18)
    ax.set_title('Clear-sky albedo', fontsize=22, y=1.03)
    ax.text(0.03, 0.85, f'N = {albedo_N} \nRMSE = {albedo_RMSE:.3f}\nR² = {albedo_R2:.2f}', fontsize=18, zorder=100)
    ax.grid(zorder=-10)
    ax.set_aspect('equal')
    cb.set_ticks(tks)
    cb.set_ticklabels([f'1e{t}' for t in tks])
    cb.set_label('Number of points in each bin', fontsize=18)

# ---- Notebook cell 33: top-level definitions/configuration ----
import matplotlib.pyplot as plt
import numpy as np
fig, axs = plt.subplots(1, 3, figsize=(24, 7), dpi=100)
cbar_ticks = [0, 1, 2, 3, 4, 5, 6]
cbar_labels = [f'1e{t}' for t in cbar_ticks]
ax = axs[0]
pm1 = ax.pcolormesh(SW_x, SW_y, np.log10(SW_h), cmap='nipy_spectral', vmin=0, vmax=6, zorder=10)
ax = axs[1]
pm2 = ax.pcolormesh(LW_x, LW_y, np.log10(LW_h), cmap='nipy_spectral', vmin=0, vmax=6, zorder=10)
ax = axs[2]
pm3 = ax.pcolormesh(albedo_x, albedo_y, np.log10(albedo_h), cmap='nipy_spectral', vmin=0, vmax=6, zorder=10)
cbar_ax = fig.add_axes([0.94, 0.15, 0.015, 0.7]) # [left, bottom, width, height]
cb = fig.colorbar(pm3, cax=cbar_ax) # Reuse the mapping from the last plot because vmin/vmax are identical

if RUN_AS_SCRIPT:
    ax.plot([-100, 400], [-100, 400], color='k', ls='--', zorder=20) # Adjust the diagonal line for the SW range
    ax.set_xlim([0, 400])  # Adjust this to the actual SW range if needed (for example 0-1300)
    ax.set_ylim([0, 400])
    ax.set_xlabel('Model ($W/m^2$)', fontsize=16)
    ax.set_ylabel('CERES SSF ($W/m^2$)', fontsize=16)
    ax.set_title('(a) Clear-sky SW Flux', fontsize=20, y=1.02)
    ax.text(0.05, 0.85, f'N = {SW_N} \nRMSE = {SW_RMSE:.3f}\nR² = {SW_R2:.2f}', 
            transform=ax.transAxes, fontsize=16, zorder=100,
            bbox=dict(facecolor='white', alpha=0.8, edgecolor='none')) # Add a background box to prevent overlap
    ax.grid(zorder=-10)
    ax.set_aspect('equal')
    ax.plot([-100, 1000], [-100, 1000], color='k', ls='--', zorder=20)
    ax.set_xlim([100, 400]) # Adjust this to the actual LW range if needed (typically 150-350)
    ax.set_ylim([100, 400])
    ax.set_xlabel('Model ($W/m^2$)', fontsize=16)
    ax.set_title('(b) Clear-sky LW Flux', fontsize=20, y=1.02)
    ax.text(0.05, 0.85, f'N = {LW_N} \nRMSE = {LW_RMSE:.3f}\nR² = {LW_R2:.2f}', 
            transform=ax.transAxes, fontsize=16, zorder=100,
            bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))
    ax.grid(zorder=-10)
    ax.set_aspect('equal')
    ax.plot([-100, 100], [-100, 100], color='k', ls='--', zorder=20)
    ax.set_xlim([-0.01, 1])
    ax.set_ylim([-0.01, 1])
    ax.set_xlabel('Model', fontsize=16)
    ax.set_title('(c) Clear-sky Albedo', fontsize=20, y=1.02)
    ax.text(0.05, 0.85, f'N = {albedo_N} \nRMSE = {albedo_RMSE:.3f}\nR² = {albedo_R2:.2f}', 
            transform=ax.transAxes, fontsize=16, zorder=100,
            bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))
    ax.grid(zorder=-10)
    ax.set_aspect('equal')
    plt.subplots_adjust(right=0.92, wspace=0.25) # Adjust subplot spacing
    cb.set_ticks(cbar_ticks)
    cb.set_ticklabels(cbar_labels)
    cb.set_label('Number of points in each bin', fontsize=16)
    fig.suptitle('Performance Evaluation on Validation Set', fontsize=24, fontweight='bold', y=1.02)
    plt.show()

# ---- Notebook cell 34: top-level definitions/configuration ----
class Attention(nn.Module):
    def __init__(self, dim):
        self.dim = dim
        self.q = nn.Linear(dim, dim, bias = False)
        self.k = nn.Linear(dim, dim, bias = False)
        self.v = nn.Linear(dim, dim, bias = False)
    
    def forward(self):
        batch_size, seq_len, dim = x.shape
        Q = self.q(x)
        K = self.k(x)
        V = self.v(x)

        dots = torch.matmul(Q, K.transpose(1, 2)) / math.sqrt(dim)
        attention = nn.softmax(dots, dim=1)
        context = torch.matmul(attention, v)

        return context


def main():
    """Notebook-export compatibility entrypoint."""
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
