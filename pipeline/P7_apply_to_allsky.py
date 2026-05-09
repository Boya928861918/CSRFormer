#!/opt/conda/bin/python
"""
Source notebook: P7_apply_to_allsky.ipynb
Purpose: Apply the trained model to all-sky samples and export prediction products.
Upstream inputs: All-sky inputs, LMDB or matched feature data, and trained model checkpoints.
Downstream outputs: All-sky prediction parquet/NetCDF products and diagnostic plots.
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
import matplotlib as mpl
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER
import cartopy.crs as ccrs
from sklearn.metrics import r2_score
from sklearn.metrics import mean_squared_error
from Dataloader_level import create_dataloader, compute_dataset_statistics, NormalizationTransform, VerticalDataCollator
from LMDB_loader import create_lmdb_dataloader, LMDBRadiationDataset
from model import HybridRadiationModel
device = 'cuda:2'

# ---- Notebook cell 2: top-level definitions/configuration ----
def func_get_annual_var(df,var_need, lat_max, lat_min, lon_max, lon_min):
    bins_lat=np.linspace(lat_min+0.25, lat_max-0.25, 4*int(lat_max-lat_min)+1)
    dim_lat=len(bins_lat)
    bins_lon=np.linspace(lon_min+0.25, lon_max-0.25, 4*int(lon_max-lon_min)+1)
    dim_lon=len(bins_lon)

    bins1=pd.cut(df['Lat_SSF'],bins_lat)
    bins2=pd.cut(df['Lon_SSF'],bins_lon)
    # bins3=pd.cut(df['Day'],bins_day)
    data_vector = df.groupby([bins1,bins2],observed=False)[var_need].mean().values
    data_year = data_vector.reshape(dim_lat-1,dim_lon-1)

    return data_year
def func_get_annual_var_1d(df,var_need, lat_max, lat_min, lon_max, lon_min):
    bins_lat=np.linspace(lat_min, lat_max, int(lat_max-lat_min+1))
    dim_lat=len(bins_lat)
    bins_lon=np.linspace(lon_min, lon_max, int(lon_max-lon_min+1))
    dim_lon=len(bins_lon)

    bins1=pd.cut(df['Lat_SSF'],bins_lat)
    bins2=pd.cut(df['Lon_SSF'],bins_lon)
    # bins3=pd.cut(df['Day'],bins_day)
    data_vector = df.groupby([bins1,bins2],observed=False)[var_need].mean().values
    data_year = data_vector.reshape(dim_lat-1,dim_lon-1)

    return data_year

# ---- Notebook cell 3: top-level definitions/configuration ----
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

# ---- Notebook cell 4: top-level definitions/configuration ----
path_model = "/work10/boyang/LW_Clear_Sky_ML_Program/model/"

# ---- Notebook cell 5: top-level definitions/configuration ----
lmdb_path = '/work10/boyang/LW_Clear_Sky_ML_Program/train_data/dataset_2020_all.lmdb'
train_loader = create_lmdb_dataloader(
    lmdb_path,
    batch_size=256,
    num_workers=8
)
dataset = train_loader.dataset

# ---- Notebook cell 6: top-level definitions/configuration ----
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

# ---- Notebook cell 7: top-level definitions/configuration ----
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

# ---- Notebook cell 8: top-level definitions/configuration ----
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

# ---- Notebook cell 9: top-level definitions/configuration ----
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

# ---- Notebook cell 10: top-level definitions/configuration ----
model = HybridRadiationModel(device).to(device)
valid_loss, r2_SW, r2_LW = 0.0, 0.0, 0.0
output_path = "/work10/boyang/LW_Clear_Sky_ML_Program/output/model_allsky_outputs_2020.parquet"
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
    model.load_state_dict(torch.load("/work10/boyang/LW_Clear_Sky_ML_Program/model/model_dropout_decay_without_location/model_epoch_25.pth"))
    model.eval()
    with torch.no_grad():
        for i, batch in tqdm(enumerate(test_loader), desc="Testing", total=len(test_loader)):
            # original_planar = batch["planar"]

            # planar_without_solar = torch.cat([

            # batch["planar"] = planar_without_solar
            ori_batch_planar = batch["planar"] * stats['planar'][1] + stats['planar'][0]
            sst_k = (ori_batch_planar[:, 5] + 273.15).to(device)
            Solar = ori_batch_planar[:, 10].to(device)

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

# ---- Notebook cell 11: top-level definitions/configuration ----
df_results = pd.read_parquet("/work10/boyang/LW_Clear_Sky_ML_Program/output/model_allsky_outputs_2020.parquet")
df_results['True_albedo'] = df_results['True_SW_Flux']/df_results['Solar_SSF']
df_results['Pred_albedo'] = df_results['Pred_SW_Flux']/df_results['Solar_SSF']

# ---- Notebook cell 14: top-level definitions/configuration ----
df_results_day = df_results[df_results['DayOfYear']==7]
df_results_day = df_results_day[df_results_day['Clear_Frac']>99.9]
lat_min = int(df_results_day['Lat_SSF'].min())
lat_max = int(df_results_day['Lat_SSF'].max())
lon_min = int(df_results_day['Lon_SSF'].min())
lon_max = int(df_results_day['Lon_SSF'].max())
x_025, y_025 = np.meshgrid(np.linspace(lon_min+0.25, lon_max-0.25, 4*int(lon_max-lon_min)+1), np.linspace(lat_min+0.25, lat_max-0.25, 4*int(lat_max-lat_min)+1))
Pred_LW_Flux = func_get_annual_var(df_results_day,'Pred_LW_Flux', lat_max, lat_min, lon_max, lon_min)
AOD = func_get_annual_var(df_results_day,'AOD', lat_max, lat_min, lon_max, lon_min)
CF = 100-func_get_annual_var(df_results_day,'Clear_Frac', lat_max, lat_min, lon_max, lon_min)
SST = func_get_annual_var(df_results_day,'SST', lat_max, lat_min, lon_max, lon_min)
Pred_SW_Flux = func_get_annual_var(df_results_day,'Pred_SW_Flux', lat_max, lat_min, lon_max, lon_min)
True_SW_Flux = func_get_annual_var(df_results_day,'True_SW_Flux', lat_max, lat_min, lon_max, lon_min)
Pred_albedo = func_get_annual_var(df_results_day,'Pred_albedo', lat_max, lat_min, lon_max, lon_min)
SZA = func_get_annual_var(df_results_day,'SZA_SSF', lat_max, lat_min, lon_max, lon_min)
VZA = func_get_annual_var(df_results_day,'VZA_SSF', lat_max, lat_min, lon_max, lon_min)
RZA = func_get_annual_var(df_results_day,'RZA_SSF', lat_max, lat_min, lon_max, lon_min)

if RUN_AS_SCRIPT:
    draw_plt(x_025, y_025, Pred_SW_Flux, 'Pred_SW_Flux', '2018 ', lon_min, lon_max, lat_min, lat_max, vmin=70, vmax=120, cmap = 'jet', ocean_mask=None)
    draw_plt(x_025, y_025, True_SW_Flux, 'True_SW_Flux', '2018 ', lon_min, lon_max, lat_min, lat_max, vmin=70, vmax=120, cmap = 'jet', ocean_mask=None)
    draw_plt(x_025, y_025, SZA, 'SZA_SSF', '2018 ', lon_min, lon_max, lat_min, lat_max, vmin = None, vmax = None, cmap = 'jet', ocean_mask=None)
    draw_plt(x_025, y_025, VZA, 'VZA_SSF', '2018 ', lon_min, lon_max, lat_min, lat_max, vmin = None, vmax = None, cmap = 'jet', ocean_mask=None)
    draw_plt(x_025, y_025, RZA, 'RZA_SSF', '2018 ', lon_min, lon_max, lat_min, lat_max, vmin = None, vmax = None, cmap = 'jet', ocean_mask=None)
    draw_plt(x_025, y_025, Pred_albedo, 'Pred_albedo', '2018 ', lon_min, lon_max, lat_min, lat_max, vmin = 0.02, vmax = 0.2, cmap = 'jet', ocean_mask=None)

# ---- Notebook cell 15: top-level definitions/configuration ----
ds_test = xr.open_dataset("/work10/boyang/LW_Clear_Sky_ML_Program/output_nc_daily/2018/allsky_fluxes_20180104.nc")

# ---- Notebook cell 16: top-level definitions/configuration ----
# No top-level definitions extracted from this cell.

if RUN_AS_SCRIPT:
    ds_test


def main():
    """Notebook-export compatibility entrypoint."""
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
