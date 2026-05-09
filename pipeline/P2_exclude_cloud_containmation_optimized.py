#!/opt/conda/bin/python
"""
Source notebook: P2_exclude_cloud_containmation_optimized.ipynb
Purpose: Filter CERES samples to reduce cloud contamination and align quality flags.
Upstream inputs: CERES footprint parquet files and auxiliary MODIS cloud information.
Downstream outputs: Filtered CERES parquet files with cloud-screening updates.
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
import math
from datetime import datetime, timedelta
from pathlib import Path
import numpy as np
import os
import re
import pandas as pd
import xarray as xr
import h5py
from concurrent.futures import ThreadPoolExecutor, as_completed
import multiprocessing
import pickle
from tqdm import tqdm
from matplotlib import pyplot as plt
import matplotlib as mpl
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER
import cartopy.crs as ccrs
from geotiepoints import modis5kmto1km

# ---- Notebook cell 2: top-level definitions/configuration ----
def day_to_date(day_number, year):
    # Compute the date
    start_date = datetime(year=year, month=1, day=1)  # Specify the start date
    delta = timedelta(days=int(day_number) - 1)  # Convert the day number to a timedelta
    result_date = start_date + delta

    # Format the date as an '01-01' string
    formatted_date = result_date.strftime('%m%d')
    return formatted_date
def MODIS_time_into_CERES_time(time_, year):
    date = day_to_date(time_[4:7], year)
    return time_[0:4]+date+time_[8:10]
def time_spllit(date_str):
    # Parse the date string into a datetime object
    date = datetime.strptime(date_str, "%Y%m%d%H")

    # Extract the day-of-year value and format it as "DDD"
    year_str = date.strftime("%Y")
    day_number_str = date.strftime("%j")
    date_str = date.strftime("%m%d")
    return day_number_str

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

# ---- Notebook cell 5: top-level definitions/configuration ----
def bits_stripping(bit_start,bit_count,value):
        bitmask=pow(2,bit_start+bit_count)-1
        return np.right_shift(np.bitwise_and(value,bitmask),bit_start)
def func_read_sunglint(cloud_mask_var):
    # cloud_mask_var = ds_MOD['Cloud_Mask_1km']
    cm_byte0 = cloud_mask_var[:, :, 0]
    cm_byte0_uint = cm_byte0.astype(np.uint8)
    sunglint_flag = (cm_byte0_uint >> 4) & 1
    return sunglint_flag
def MYD06_HDF_to_df(data_name, path_MYD06):
    
    try:
        ds = xr.open_dataset(path_MYD06+data_name, engine='netcdf4')
    except:
        return data_name
    lon_match = ds.Longitude.values
    lat_match = ds.Latitude.values
    lat_5km = np.insert(lat_match, 270, values=(lat_match[:,269] - lat_match[:,268])+lat_match[:,269], axis=1)
    lon_5km = np.insert(lon_match, 270, values=(lon_match[:,269] - lon_match[:,268])+lon_match[:,269], axis=1)
    lons_1km, lats_1km = modis5kmto1km(lon_5km, lat_5km)
    lon = lons_1km.flatten()[:,np.newaxis]
    lat = lats_1km.flatten()[:,np.newaxis]

    sunglint_flag = func_read_sunglint(ds['Cloud_Mask_1km'])
    sunglint_flag = sunglint_flag.values.flatten()[:,np.newaxis]

    mask = np.array(ds['Cloud_Mask_1km'].values)
    phase = np.array(ds['Cloud_Phase_Optical_Properties'].values).flatten()[:,np.newaxis]
    cloud_mask_flag = bits_stripping(1,2,mask[:,:,0].astype(np.int16)).flatten()[:,np.newaxis]
    data_temp = np.hstack((cloud_mask_flag, phase, sunglint_flag, lon, lat))
    data_list = ['cloud_mask', 'cloud_phase', 'sunglint_flag', 'Lon_SSF', 'Lat_SSF']
    df_result = pd.DataFrame(data_temp, columns=data_list)
    
    df_result['cloud_mask_confident'] = df_result['cloud_mask'].apply(lambda x: 0 if x != 0 else 1)
    df_result['cloud_mask_confident_probably'] = df_result['cloud_mask'].apply(lambda x: 0 if x != 0 and x != 1 else 1)
    df_result['cloud_mask_phase'] = df_result['cloud_phase'].apply(lambda x: 0 if x == 1 else 1)
    del ds
    return df_result

# ---- Notebook cell 6: top-level definitions/configuration ----
from scipy.spatial import cKDTree
from sklearn.neighbors import BallTree
from scipy.interpolate import griddata  # Import griddata
def match_modis_to_ceres(df_ceres, df_modis, search_radius_km = 20.0):
    if df_ceres.empty:
        df_ceres['modis_is_cloudy'] = pd.NA
        return df_ceres
    df_modis = df_modis.dropna(subset=['Lat_SSF', 'Lon_SSF', 'cloud_mask_confident_probably', 'sunglint_flag'])
    modis_coords = df_modis[['Lat_SSF', 'Lon_SSF']].values
    ceres_coords = df_ceres[['Lat_SSF', 'Lon_SSF']].values

    modis_coords_rad = np.deg2rad(modis_coords)
    ceres_coords_rad = np.deg2rad(ceres_coords)

    modis_cloud_values = df_modis['cloud_mask_confident_probably'].values
    modis_sunglint_values = df_modis['sunglint_flag'].values

    # modis_tree = cKDTree(modis_coords)
    modis_tree = BallTree(modis_coords_rad, metric='haversine')

    EARTH_RADIUS_KM = 6371.0
    search_radius_rad = search_radius_km / EARTH_RADIUS_KM
    
    neighbor_indices_list = modis_tree.query_radius(ceres_coords_rad, r=search_radius_rad)

    ceres_cloudy_flags = []

    for indices in neighbor_indices_list:
        if indices.size == 0:
            ceres_cloudy_flags.append(np.nan) # Mark as NaN
        else:
            # 'indices' contains the MODIS-neighbor indices for the current CERES footprint
            # Retrieve the cloud-mask values of all neighbors (1=cloudy, 0=clear)
            neighbor_masks = modis_cloud_values[indices]
            if np.any(neighbor_masks == 1):
                ceres_cloudy_flags.append(True)
            else:
                ceres_cloudy_flags.append(False)
                
    df_ceres['modis_is_cloudy'] = ceres_cloudy_flags

    points = df_modis[['Lat_SSF', 'Lon_SSF']].values  # Coordinates of known points (x, y)
    values = df_modis['sunglint_flag'].values         # Values at the known points
    target_points = df_ceres[['Lat_SSF', 'Lon_SSF']].values # Coordinates of target points (xi, yi)

    if len(points) > 0:
        sunglint_interpolated = griddata(points, values, target_points, method='nearest')
        df_ceres['sunglint_flag_nearest'] = sunglint_interpolated
    else:
        df_ceres['sunglint_flag_nearest'] = np.nan

    return df_ceres

# ---- Notebook cell 7: top-level definitions/configuration ----
import warnings
MODIS_FILE_INDEX = {}
def build_modis_file_index(year):
    month_list = ['0103', '0406', '0709', '1012']
    modis_file_index = {}
    for month_select in month_list:
        path_mod = r'/work7/caoyang/AA_data_MYD06_Global_long_term/{}/{}_{}/'.format(year, year, month_select)
        if not os.path.isdir(path_mod):
            continue
        for txt in os.listdir(path_mod):
            modis_time_key = txt[10:20]
            modis_file_index.setdefault(modis_time_key, []).append((path_mod, txt))
    return modis_file_index
def add_cloud_info_to_ceres(item):
    match = re.search(r'(\d{10})(?=\.[^.]+$)', item)
    if match is None:
        print(f"Warning: could not parse YYYYMMDDHH from filename {item}; skipping this file.")
        return
    ceres_timestamp = match.group(1)
    year = ceres_timestamp[:4]
    day = int(time_spllit(ceres_timestamp))
    hour = ceres_timestamp[8:10]
    MODIS_time = '{}{:03d}.{}'.format(year, day, hour)
    df_SSF = pd.read_parquet(path_SSF+item)
    if 'sunglint_flag_nearest' in df_SSF.columns:
        print(f"File {item} already contains sunglint information; skipping.")
        return

    matched_mod_files = MODIS_FILE_INDEX.get(MODIS_time, [])
    df_mod_list = []
    for path_mod, item_mod in matched_mod_files:
        df_MOD = MYD06_HDF_to_df(item_mod, path_mod)
        if isinstance(df_MOD, pd.DataFrame):
            df_mod_list.append(df_MOD)
    if not df_mod_list:
        print(f"Warning: no matching MODIS data found for CERES file {item}; skipping this file.")
        return
    df_MOD_store = pd.concat(df_mod_list, ignore_index=True)
    df_MOD_store['Lon_SSF'] = np.where(df_MOD_store['Lon_SSF'] < 0, df_MOD_store['Lon_SSF'] + 360, df_MOD_store['Lon_SSF'])

    df_SSF['Lon_SSF'] = np.where(df_SSF['Lon_SSF'] < 0, df_SSF['Lon_SSF'] + 360, df_SSF['Lon_SSF'])
    df_SSF = match_modis_to_ceres(df_SSF, df_MOD_store, search_radius_km = 20)
    df_SSF.to_parquet(path_SSF+item, index=False)
    del df_SSF, df_MOD_store

if RUN_AS_SCRIPT:
    warnings.filterwarnings("ignore", category=RuntimeWarning, 
                            message="invalid value encountered in arcsin")
    warnings.filterwarnings("ignore", category=RuntimeWarning, 
                            message="invalid value encountered in arccos")
    warnings.filterwarnings("ignore", message="Engine 'gini' loading failed")

# ---- Notebook cell 8: top-level definitions/configuration ----
# No top-level definitions extracted from this cell.

if RUN_AS_SCRIPT:
    for year in range(2017, 2018):
        path_SSF = r'/work10/boyang/LW_Clear_Sky_ML_Program/train_data/CERES/hour/{}/'.format(year)
        aa_SSF = [txt for txt in os.listdir(path_SSF) ]
        aa_SSF.sort()
        MODIS_FILE_INDEX = build_modis_file_index(year)
        process_count = min(16, max(1, (os.cpu_count() or 1) // 2))
        print(f"Year {year}: indexed {len(MODIS_FILE_INDEX)} MODIS time keys.")
        print(f"Year {year}: processing {len(aa_SSF)} CERES files with {process_count} processes.")

        with multiprocessing.Pool(processes=process_count) as pool:
            pool.map(add_cloud_info_to_ceres, aa_SSF)

# ---- Notebook cell 9: top-level definitions/configuration ----
varname = "Q"
def plot_hour_lev_diff_3panels(diff_dict, varname, region_name, local_time_label, savefig=True, fig_name=None):
    converted = {}
    vmax_all = 0.0

    for title, da in diff_dict.items():
        da_plot = convert_units_for_plot(da, varname)
        da_plot = da_plot.transpose("hour", "lev")
        converted[title] = da_plot

        data = da_plot.transpose("lev", "hour").values
        vmax_this = np.nanmax(np.abs(data))
        if np.isfinite(vmax_this):
            vmax_all = max(vmax_all, vmax_this)

    if vmax_all == 0:
        vmax_all = 1e-6
    levels = np.linspace(-vmax_all, vmax_all, 21)

    fig, axes = plt.subplots(1, 3, figsize=(16, 6), constrained_layout=True)

    cf = None
    for i, (title, da_plot) in enumerate(converted.items()):
        ax = axes[i]

        hours = da_plot["hour"].values
        lev = da_plot["lev"].values
        data = da_plot.transpose("lev", "hour").values

        cf = ax.contourf(
            hours, lev, data,
            levels=levels,
            cmap="RdBu_r",
            extend="both"
        )

        ax.contour(
            hours, lev, data,
            levels=[0],
            colors="k",
            linewidths=0.8,
            linestyles="--"
        )

        ax.set_ylim(1000, 0)
        ax.set_xlim(0, 23)
        ax.set_xticks(np.arange(0, 24, 3))
        ax.set_xlabel(local_time_label, fontsize=16)
        ax.tick_params(axis="both", labelsize=12)
        ax.set_title(title, fontsize=18)

        if i == 0:
            ax.set_ylabel("Pressure level (hPa)", fontsize=16)

    cbar = plt.colorbar(cf, ax=axes, pad=0.02)
    plot_units = list(converted.values())[0].attrs.get("plot_units", "")
    if plot_units:
        cbar.set_label(f"{varname} difference ({plot_units})", fontsize=16)
    else:
        cbar.set_label(f"{varname} difference", fontsize=16)
    cbar.ax.tick_params(labelsize=11)

    if fig_name is not None and savefig:
        plt.savefig(fig_name, dpi=220, bbox_inches="tight")
        print(f"Saved: {fig_name}")

    plt.show()
ctrl_hour_lev = regional_mean_hour_lev(
    ds_all["ctrl"], varname,
    lat_min, lat_max, lon_min, lon_max
)
diff_local_dict = {}

if RUN_AS_SCRIPT:
    for title, run_name in [
        ("Global forcing", "sens_global"),
        ("Land forcing", "sens_land"),
        ("Ocean forcing", "sens_ocean"),
    ]:
        test_hour_lev = regional_mean_hour_lev(
            ds_all[run_name], varname,
            lat_min, lat_max, lon_min, lon_max
        )
        diff_hour_lev = test_hour_lev - ctrl_hour_lev
        diff_hour_lev_local = shift_to_local_time(diff_hour_lev, utc_offset=utc_offset)
        diff_local_dict[title] = diff_hour_lev_local
    plot_hour_lev_diff_3panels(
        diff_local_dict,
        varname=varname,
        region_name=region_name,
        local_time_label=local_time_label,
        savefig=True,
        fig_name=f"{region_name}_{varname}_hour_lev_diff_localtime_global_land_ocean_20000101_20000131.png"
    )

# ---- Notebook cell 10: top-level definitions/configuration ----
varname = "Q"
def plot_hour_lev_diff_3panels(diff_dict, varname, region_name, local_time_label, savefig=True, fig_name=None):
    converted = {}
    vmax_all = 0.0

    for title, da in diff_dict.items():
        da_plot = convert_units_for_plot(da, varname)
        da_plot = da_plot.transpose("hour", "lev")
        converted[title] = da_plot

        data = da_plot.transpose("lev", "hour").values
        vmax_this = np.nanmax(np.abs(data))
        if np.isfinite(vmax_this):
            vmax_all = max(vmax_all, vmax_this)

    if vmax_all == 0:
        vmax_all = 1e-6
    levels = np.linspace(-vmax_all, vmax_all, 21)

    fig, axes = plt.subplots(1, 3, figsize=(16, 6), constrained_layout=True)

    cf = None
    for i, (title, da_plot) in enumerate(converted.items()):
        ax = axes[i]

        hours = da_plot["hour"].values
        lev = da_plot["lev"].values
        data = da_plot.transpose("lev", "hour").values

        cf = ax.contourf(
            hours, lev, data,
            levels=levels,
            cmap="RdBu_r",
            extend="both"
        )

        ax.contour(
            hours, lev, data,
            levels=[0],
            colors="k",
            linewidths=0.8,
            linestyles="--"
        )

        ax.set_ylim(1000, 0)
        ax.set_xlim(0, 23)
        ax.set_xticks(np.arange(0, 24, 3))
        ax.set_xlabel(local_time_label, fontsize=16)
        ax.tick_params(axis="both", labelsize=12)
        ax.set_title(title, fontsize=18)

        if i == 0:
            ax.set_ylabel("Pressure level (hPa)", fontsize=16)

    cbar = plt.colorbar(cf, ax=axes, pad=0.02)
    plot_units = list(converted.values())[0].attrs.get("plot_units", "")
    if plot_units:
        cbar.set_label(f"{varname} difference ({plot_units})", fontsize=16)
    else:
        cbar.set_label(f"{varname} difference", fontsize=16)
    cbar.ax.tick_params(labelsize=11)

    if fig_name is not None and savefig:
        plt.savefig(fig_name, dpi=220, bbox_inches="tight")
        print(f"Saved: {fig_name}")

    plt.show()
ctrl_hour_lev = regional_mean_hour_lev(
    ds_all["ctrl"], varname,
    lat_min, lat_max, lon_min, lon_max
)
diff_local_dict = {}

if RUN_AS_SCRIPT:
    for title, run_name in [
        ("Global forcing", "sens_global"),
        ("Land forcing", "sens_land"),
        ("Ocean forcing", "sens_ocean"),
    ]:
        test_hour_lev = regional_mean_hour_lev(
            ds_all[run_name], varname,
            lat_min, lat_max, lon_min, lon_max
        )
        diff_hour_lev = test_hour_lev - ctrl_hour_lev
        diff_hour_lev_local = shift_to_local_time(diff_hour_lev, utc_offset=utc_offset)
        diff_local_dict[title] = diff_hour_lev_local
    plot_hour_lev_diff_3panels(
        diff_local_dict,
        varname=varname,
        region_name=region_name,
        local_time_label=local_time_label,
        savefig=True,
        fig_name=f"{region_name}_{varname}_hour_lev_diff_localtime_global_land_ocean_20000101_20000131.png"
    )

# ---- Notebook cell 11: top-level definitions/configuration ----
varname = "Q"
def plot_hour_lev_diff_3panels(diff_dict, varname, region_name, local_time_label, savefig=True, fig_name=None):
    converted = {}
    vmax_all = 0.0

    for title, da in diff_dict.items():
        da_plot = convert_units_for_plot(da, varname)
        da_plot = da_plot.transpose("hour", "lev")
        converted[title] = da_plot

        data = da_plot.transpose("lev", "hour").values
        vmax_this = np.nanmax(np.abs(data))
        if np.isfinite(vmax_this):
            vmax_all = max(vmax_all, vmax_this)

    if vmax_all == 0:
        vmax_all = 1e-6
    levels = np.linspace(-vmax_all, vmax_all, 21)

    fig, axes = plt.subplots(1, 3, figsize=(16, 6), constrained_layout=True)

    cf = None
    for i, (title, da_plot) in enumerate(converted.items()):
        ax = axes[i]

        hours = da_plot["hour"].values
        lev = da_plot["lev"].values
        data = da_plot.transpose("lev", "hour").values

        cf = ax.contourf(
            hours, lev, data,
            levels=levels,
            cmap="RdBu_r",
            extend="both"
        )

        ax.contour(
            hours, lev, data,
            levels=[0],
            colors="k",
            linewidths=0.8,
            linestyles="--"
        )

        ax.set_ylim(1000, 0)
        ax.set_xlim(0, 23)
        ax.set_xticks(np.arange(0, 24, 3))
        ax.set_xlabel(local_time_label, fontsize=16)
        ax.tick_params(axis="both", labelsize=12)
        ax.set_title(title, fontsize=18)

        if i == 0:
            ax.set_ylabel("Pressure level (hPa)", fontsize=16)

    cbar = plt.colorbar(cf, ax=axes, pad=0.02)
    plot_units = list(converted.values())[0].attrs.get("plot_units", "")
    if plot_units:
        cbar.set_label(f"{varname} difference ({plot_units})", fontsize=16)
    else:
        cbar.set_label(f"{varname} difference", fontsize=16)
    cbar.ax.tick_params(labelsize=11)

    if fig_name is not None and savefig:
        plt.savefig(fig_name, dpi=220, bbox_inches="tight")
        print(f"Saved: {fig_name}")

    plt.show()
ctrl_hour_lev = regional_mean_hour_lev(
    ds_all["ctrl"], varname,
    lat_min, lat_max, lon_min, lon_max
)
diff_local_dict = {}

if RUN_AS_SCRIPT:
    for title, run_name in [
        ("Global forcing", "sens_global"),
        ("Land forcing", "sens_land"),
        ("Ocean forcing", "sens_ocean"),
    ]:
        test_hour_lev = regional_mean_hour_lev(
            ds_all[run_name], varname,
            lat_min, lat_max, lon_min, lon_max
        )
        diff_hour_lev = test_hour_lev - ctrl_hour_lev
        diff_hour_lev_local = shift_to_local_time(diff_hour_lev, utc_offset=utc_offset)
        diff_local_dict[title] = diff_hour_lev_local
    plot_hour_lev_diff_3panels(
        diff_local_dict,
        varname=varname,
        region_name=region_name,
        local_time_label=local_time_label,
        savefig=True,
        fig_name=f"{region_name}_{varname}_hour_lev_diff_localtime_global_land_ocean_20000101_20000131.png"
    )

# ---- Notebook cell 12: top-level definitions/configuration ----
varname = "Q"
def plot_hour_lev_diff_3panels(diff_dict, varname, region_name, local_time_label, savefig=True, fig_name=None):
    converted = {}
    vmax_all = 0.0

    for title, da in diff_dict.items():
        da_plot = convert_units_for_plot(da, varname)
        da_plot = da_plot.transpose("hour", "lev")
        converted[title] = da_plot

        data = da_plot.transpose("lev", "hour").values
        vmax_this = np.nanmax(np.abs(data))
        if np.isfinite(vmax_this):
            vmax_all = max(vmax_all, vmax_this)

    if vmax_all == 0:
        vmax_all = 1e-6
    levels = np.linspace(-vmax_all, vmax_all, 21)

    fig, axes = plt.subplots(1, 3, figsize=(16, 6), constrained_layout=True)

    cf = None
    for i, (title, da_plot) in enumerate(converted.items()):
        ax = axes[i]

        hours = da_plot["hour"].values
        lev = da_plot["lev"].values
        data = da_plot.transpose("lev", "hour").values

        cf = ax.contourf(
            hours, lev, data,
            levels=levels,
            cmap="RdBu_r",
            extend="both"
        )

        ax.contour(
            hours, lev, data,
            levels=[0],
            colors="k",
            linewidths=0.8,
            linestyles="--"
        )

        ax.set_ylim(1000, 0)
        ax.set_xlim(0, 23)
        ax.set_xticks(np.arange(0, 24, 3))
        ax.set_xlabel(local_time_label, fontsize=16)
        ax.tick_params(axis="both", labelsize=12)
        ax.set_title(title, fontsize=18)

        if i == 0:
            ax.set_ylabel("Pressure level (hPa)", fontsize=16)

    cbar = plt.colorbar(cf, ax=axes, pad=0.02)
    plot_units = list(converted.values())[0].attrs.get("plot_units", "")
    if plot_units:
        cbar.set_label(f"{varname} difference ({plot_units})", fontsize=16)
    else:
        cbar.set_label(f"{varname} difference", fontsize=16)
    cbar.ax.tick_params(labelsize=11)

    if fig_name is not None and savefig:
        plt.savefig(fig_name, dpi=220, bbox_inches="tight")
        print(f"Saved: {fig_name}")

    plt.show()
ctrl_hour_lev = regional_mean_hour_lev(
    ds_all["ctrl"], varname,
    lat_min, lat_max, lon_min, lon_max
)
diff_local_dict = {}

if RUN_AS_SCRIPT:
    for title, run_name in [
        ("Global forcing", "sens_global"),
        ("Land forcing", "sens_land"),
        ("Ocean forcing", "sens_ocean"),
    ]:
        test_hour_lev = regional_mean_hour_lev(
            ds_all[run_name], varname,
            lat_min, lat_max, lon_min, lon_max
        )
        diff_hour_lev = test_hour_lev - ctrl_hour_lev
        diff_hour_lev_local = shift_to_local_time(diff_hour_lev, utc_offset=utc_offset)
        diff_local_dict[title] = diff_hour_lev_local
    plot_hour_lev_diff_3panels(
        diff_local_dict,
        varname=varname,
        region_name=region_name,
        local_time_label=local_time_label,
        savefig=True,
        fig_name=f"{region_name}_{varname}_hour_lev_diff_localtime_global_land_ocean_20000101_20000131.png"
    )

# ---- Notebook cell 13: top-level definitions/configuration ----
varname = "Q"
def plot_hour_lev_diff_3panels(diff_dict, varname, region_name, local_time_label, savefig=True, fig_name=None):
    converted = {}
    vmax_all = 0.0

    for title, da in diff_dict.items():
        da_plot = convert_units_for_plot(da, varname)
        da_plot = da_plot.transpose("hour", "lev")
        converted[title] = da_plot

        data = da_plot.transpose("lev", "hour").values
        vmax_this = np.nanmax(np.abs(data))
        if np.isfinite(vmax_this):
            vmax_all = max(vmax_all, vmax_this)

    if vmax_all == 0:
        vmax_all = 1e-6
    levels = np.linspace(-vmax_all, vmax_all, 21)

    fig, axes = plt.subplots(1, 3, figsize=(16, 6), constrained_layout=True)

    cf = None
    for i, (title, da_plot) in enumerate(converted.items()):
        ax = axes[i]

        hours = da_plot["hour"].values
        lev = da_plot["lev"].values
        data = da_plot.transpose("lev", "hour").values

        cf = ax.contourf(
            hours, lev, data,
            levels=levels,
            cmap="RdBu_r",
            extend="both"
        )

        ax.contour(
            hours, lev, data,
            levels=[0],
            colors="k",
            linewidths=0.8,
            linestyles="--"
        )

        ax.set_ylim(1000, 0)
        ax.set_xlim(0, 23)
        ax.set_xticks(np.arange(0, 24, 3))
        ax.set_xlabel(local_time_label, fontsize=16)
        ax.tick_params(axis="both", labelsize=12)
        ax.set_title(title, fontsize=18)

        if i == 0:
            ax.set_ylabel("Pressure level (hPa)", fontsize=16)

    cbar = plt.colorbar(cf, ax=axes, pad=0.02)
    plot_units = list(converted.values())[0].attrs.get("plot_units", "")
    if plot_units:
        cbar.set_label(f"{varname} difference ({plot_units})", fontsize=16)
    else:
        cbar.set_label(f"{varname} difference", fontsize=16)
    cbar.ax.tick_params(labelsize=11)

    if fig_name is not None and savefig:
        plt.savefig(fig_name, dpi=220, bbox_inches="tight")
        print(f"Saved: {fig_name}")

    plt.show()
ctrl_hour_lev = regional_mean_hour_lev(
    ds_all["ctrl"], varname,
    lat_min, lat_max, lon_min, lon_max
)
diff_local_dict = {}

if RUN_AS_SCRIPT:
    for title, run_name in [
        ("Global forcing", "sens_global"),
        ("Land forcing", "sens_land"),
        ("Ocean forcing", "sens_ocean"),
    ]:
        test_hour_lev = regional_mean_hour_lev(
            ds_all[run_name], varname,
            lat_min, lat_max, lon_min, lon_max
        )
        diff_hour_lev = test_hour_lev - ctrl_hour_lev
        diff_hour_lev_local = shift_to_local_time(diff_hour_lev, utc_offset=utc_offset)
        diff_local_dict[title] = diff_hour_lev_local
    plot_hour_lev_diff_3panels(
        diff_local_dict,
        varname=varname,
        region_name=region_name,
        local_time_label=local_time_label,
        savefig=True,
        fig_name=f"{region_name}_{varname}_hour_lev_diff_localtime_global_land_ocean_20000101_20000131.png"
    )

# ---- Notebook cell 14: top-level definitions/configuration ----
varname = "Q"
def plot_hour_lev_diff_3panels(diff_dict, varname, region_name, local_time_label, savefig=True, fig_name=None):
    converted = {}
    vmax_all = 0.0

    for title, da in diff_dict.items():
        da_plot = convert_units_for_plot(da, varname)
        da_plot = da_plot.transpose("hour", "lev")
        converted[title] = da_plot

        data = da_plot.transpose("lev", "hour").values
        vmax_this = np.nanmax(np.abs(data))
        if np.isfinite(vmax_this):
            vmax_all = max(vmax_all, vmax_this)

    if vmax_all == 0:
        vmax_all = 1e-6
    levels = np.linspace(-vmax_all, vmax_all, 21)

    fig, axes = plt.subplots(1, 3, figsize=(16, 6), constrained_layout=True)

    cf = None
    for i, (title, da_plot) in enumerate(converted.items()):
        ax = axes[i]

        hours = da_plot["hour"].values
        lev = da_plot["lev"].values
        data = da_plot.transpose("lev", "hour").values

        cf = ax.contourf(
            hours, lev, data,
            levels=levels,
            cmap="RdBu_r",
            extend="both"
        )

        ax.contour(
            hours, lev, data,
            levels=[0],
            colors="k",
            linewidths=0.8,
            linestyles="--"
        )

        ax.set_ylim(1000, 0)
        ax.set_xlim(0, 23)
        ax.set_xticks(np.arange(0, 24, 3))
        ax.set_xlabel(local_time_label, fontsize=16)
        ax.tick_params(axis="both", labelsize=12)
        ax.set_title(title, fontsize=18)

        if i == 0:
            ax.set_ylabel("Pressure level (hPa)", fontsize=16)

    cbar = plt.colorbar(cf, ax=axes, pad=0.02)
    plot_units = list(converted.values())[0].attrs.get("plot_units", "")
    if plot_units:
        cbar.set_label(f"{varname} difference ({plot_units})", fontsize=16)
    else:
        cbar.set_label(f"{varname} difference", fontsize=16)
    cbar.ax.tick_params(labelsize=11)

    if fig_name is not None and savefig:
        plt.savefig(fig_name, dpi=220, bbox_inches="tight")
        print(f"Saved: {fig_name}")

    plt.show()
ctrl_hour_lev = regional_mean_hour_lev(
    ds_all["ctrl"], varname,
    lat_min, lat_max, lon_min, lon_max
)
diff_local_dict = {}

if RUN_AS_SCRIPT:
    for title, run_name in [
        ("Global forcing", "sens_global"),
        ("Land forcing", "sens_land"),
        ("Ocean forcing", "sens_ocean"),
    ]:
        test_hour_lev = regional_mean_hour_lev(
            ds_all[run_name], varname,
            lat_min, lat_max, lon_min, lon_max
        )
        diff_hour_lev = test_hour_lev - ctrl_hour_lev
        diff_hour_lev_local = shift_to_local_time(diff_hour_lev, utc_offset=utc_offset)
        diff_local_dict[title] = diff_hour_lev_local
    plot_hour_lev_diff_3panels(
        diff_local_dict,
        varname=varname,
        region_name=region_name,
        local_time_label=local_time_label,
        savefig=True,
        fig_name=f"{region_name}_{varname}_hour_lev_diff_localtime_global_land_ocean_20000101_20000131.png"
    )

# ---- Notebook cell 15: top-level definitions/configuration ----
varname = "Q"
def plot_hour_lev_diff_3panels(diff_dict, varname, region_name, local_time_label, savefig=True, fig_name=None):
    converted = {}
    vmax_all = 0.0

    for title, da in diff_dict.items():
        da_plot = convert_units_for_plot(da, varname)
        da_plot = da_plot.transpose("hour", "lev")
        converted[title] = da_plot

        data = da_plot.transpose("lev", "hour").values
        vmax_this = np.nanmax(np.abs(data))
        if np.isfinite(vmax_this):
            vmax_all = max(vmax_all, vmax_this)

    if vmax_all == 0:
        vmax_all = 1e-6
    levels = np.linspace(-vmax_all, vmax_all, 21)

    fig, axes = plt.subplots(1, 3, figsize=(16, 6), constrained_layout=True)

    cf = None
    for i, (title, da_plot) in enumerate(converted.items()):
        ax = axes[i]

        hours = da_plot["hour"].values
        lev = da_plot["lev"].values
        data = da_plot.transpose("lev", "hour").values

        cf = ax.contourf(
            hours, lev, data,
            levels=levels,
            cmap="RdBu_r",
            extend="both"
        )

        ax.contour(
            hours, lev, data,
            levels=[0],
            colors="k",
            linewidths=0.8,
            linestyles="--"
        )

        ax.set_ylim(1000, 0)
        ax.set_xlim(0, 23)
        ax.set_xticks(np.arange(0, 24, 3))
        ax.set_xlabel(local_time_label, fontsize=16)
        ax.tick_params(axis="both", labelsize=12)
        ax.set_title(title, fontsize=18)

        if i == 0:
            ax.set_ylabel("Pressure level (hPa)", fontsize=16)

    cbar = plt.colorbar(cf, ax=axes, pad=0.02)
    plot_units = list(converted.values())[0].attrs.get("plot_units", "")
    if plot_units:
        cbar.set_label(f"{varname} difference ({plot_units})", fontsize=16)
    else:
        cbar.set_label(f"{varname} difference", fontsize=16)
    cbar.ax.tick_params(labelsize=11)

    if fig_name is not None and savefig:
        plt.savefig(fig_name, dpi=220, bbox_inches="tight")
        print(f"Saved: {fig_name}")

    plt.show()
ctrl_hour_lev = regional_mean_hour_lev(
    ds_all["ctrl"], varname,
    lat_min, lat_max, lon_min, lon_max
)
diff_local_dict = {}

if RUN_AS_SCRIPT:
    for title, run_name in [
        ("Global forcing", "sens_global"),
        ("Land forcing", "sens_land"),
        ("Ocean forcing", "sens_ocean"),
    ]:
        test_hour_lev = regional_mean_hour_lev(
            ds_all[run_name], varname,
            lat_min, lat_max, lon_min, lon_max
        )
        diff_hour_lev = test_hour_lev - ctrl_hour_lev
        diff_hour_lev_local = shift_to_local_time(diff_hour_lev, utc_offset=utc_offset)
        diff_local_dict[title] = diff_hour_lev_local
    plot_hour_lev_diff_3panels(
        diff_local_dict,
        varname=varname,
        region_name=region_name,
        local_time_label=local_time_label,
        savefig=True,
        fig_name=f"{region_name}_{varname}_hour_lev_diff_localtime_global_land_ocean_20000101_20000131.png"
    )

# ---- Notebook cell 16: top-level definitions/configuration ----
varname = "Q"
def plot_hour_lev_diff_3panels(diff_dict, varname, region_name, local_time_label, savefig=True, fig_name=None):
    converted = {}
    vmax_all = 0.0

    for title, da in diff_dict.items():
        da_plot = convert_units_for_plot(da, varname)
        da_plot = da_plot.transpose("hour", "lev")
        converted[title] = da_plot

        data = da_plot.transpose("lev", "hour").values
        vmax_this = np.nanmax(np.abs(data))
        if np.isfinite(vmax_this):
            vmax_all = max(vmax_all, vmax_this)

    if vmax_all == 0:
        vmax_all = 1e-6
    levels = np.linspace(-vmax_all, vmax_all, 21)

    fig, axes = plt.subplots(1, 3, figsize=(16, 6), constrained_layout=True)

    cf = None
    for i, (title, da_plot) in enumerate(converted.items()):
        ax = axes[i]

        hours = da_plot["hour"].values
        lev = da_plot["lev"].values
        data = da_plot.transpose("lev", "hour").values

        cf = ax.contourf(
            hours, lev, data,
            levels=levels,
            cmap="RdBu_r",
            extend="both"
        )

        ax.contour(
            hours, lev, data,
            levels=[0],
            colors="k",
            linewidths=0.8,
            linestyles="--"
        )

        ax.set_ylim(1000, 0)
        ax.set_xlim(0, 23)
        ax.set_xticks(np.arange(0, 24, 3))
        ax.set_xlabel(local_time_label, fontsize=16)
        ax.tick_params(axis="both", labelsize=12)
        ax.set_title(title, fontsize=18)

        if i == 0:
            ax.set_ylabel("Pressure level (hPa)", fontsize=16)

    cbar = plt.colorbar(cf, ax=axes, pad=0.02)
    plot_units = list(converted.values())[0].attrs.get("plot_units", "")
    if plot_units:
        cbar.set_label(f"{varname} difference ({plot_units})", fontsize=16)
    else:
        cbar.set_label(f"{varname} difference", fontsize=16)
    cbar.ax.tick_params(labelsize=11)

    if fig_name is not None and savefig:
        plt.savefig(fig_name, dpi=220, bbox_inches="tight")
        print(f"Saved: {fig_name}")

    plt.show()
ctrl_hour_lev = regional_mean_hour_lev(
    ds_all["ctrl"], varname,
    lat_min, lat_max, lon_min, lon_max
)
diff_local_dict = {}

if RUN_AS_SCRIPT:
    for title, run_name in [
        ("Global forcing", "sens_global"),
        ("Land forcing", "sens_land"),
        ("Ocean forcing", "sens_ocean"),
    ]:
        test_hour_lev = regional_mean_hour_lev(
            ds_all[run_name], varname,
            lat_min, lat_max, lon_min, lon_max
        )
        diff_hour_lev = test_hour_lev - ctrl_hour_lev
        diff_hour_lev_local = shift_to_local_time(diff_hour_lev, utc_offset=utc_offset)
        diff_local_dict[title] = diff_hour_lev_local
    plot_hour_lev_diff_3panels(
        diff_local_dict,
        varname=varname,
        region_name=region_name,
        local_time_label=local_time_label,
        savefig=True,
        fig_name=f"{region_name}_{varname}_hour_lev_diff_localtime_global_land_ocean_20000101_20000131.png"
    )

# ---- Notebook cell 17: top-level definitions/configuration ----
varname = "Q"
def plot_hour_lev_diff_3panels(diff_dict, varname, region_name, local_time_label, savefig=True, fig_name=None):
    converted = {}
    vmax_all = 0.0

    for title, da in diff_dict.items():
        da_plot = convert_units_for_plot(da, varname)
        da_plot = da_plot.transpose("hour", "lev")
        converted[title] = da_plot

        data = da_plot.transpose("lev", "hour").values
        vmax_this = np.nanmax(np.abs(data))
        if np.isfinite(vmax_this):
            vmax_all = max(vmax_all, vmax_this)

    if vmax_all == 0:
        vmax_all = 1e-6
    levels = np.linspace(-vmax_all, vmax_all, 21)

    fig, axes = plt.subplots(1, 3, figsize=(16, 6), constrained_layout=True)

    cf = None
    for i, (title, da_plot) in enumerate(converted.items()):
        ax = axes[i]

        hours = da_plot["hour"].values
        lev = da_plot["lev"].values
        data = da_plot.transpose("lev", "hour").values

        cf = ax.contourf(
            hours, lev, data,
            levels=levels,
            cmap="RdBu_r",
            extend="both"
        )

        ax.contour(
            hours, lev, data,
            levels=[0],
            colors="k",
            linewidths=0.8,
            linestyles="--"
        )

        ax.set_ylim(1000, 0)
        ax.set_xlim(0, 23)
        ax.set_xticks(np.arange(0, 24, 3))
        ax.set_xlabel(local_time_label, fontsize=16)
        ax.tick_params(axis="both", labelsize=12)
        ax.set_title(title, fontsize=18)

        if i == 0:
            ax.set_ylabel("Pressure level (hPa)", fontsize=16)

    cbar = plt.colorbar(cf, ax=axes, pad=0.02)
    plot_units = list(converted.values())[0].attrs.get("plot_units", "")
    if plot_units:
        cbar.set_label(f"{varname} difference ({plot_units})", fontsize=16)
    else:
        cbar.set_label(f"{varname} difference", fontsize=16)
    cbar.ax.tick_params(labelsize=11)

    if fig_name is not None and savefig:
        plt.savefig(fig_name, dpi=220, bbox_inches="tight")
        print(f"Saved: {fig_name}")

    plt.show()
ctrl_hour_lev = regional_mean_hour_lev(
    ds_all["ctrl"], varname,
    lat_min, lat_max, lon_min, lon_max
)
diff_local_dict = {}

if RUN_AS_SCRIPT:
    for title, run_name in [
        ("Global forcing", "sens_global"),
        ("Land forcing", "sens_land"),
        ("Ocean forcing", "sens_ocean"),
    ]:
        test_hour_lev = regional_mean_hour_lev(
            ds_all[run_name], varname,
            lat_min, lat_max, lon_min, lon_max
        )
        diff_hour_lev = test_hour_lev - ctrl_hour_lev
        diff_hour_lev_local = shift_to_local_time(diff_hour_lev, utc_offset=utc_offset)
        diff_local_dict[title] = diff_hour_lev_local
    plot_hour_lev_diff_3panels(
        diff_local_dict,
        varname=varname,
        region_name=region_name,
        local_time_label=local_time_label,
        savefig=True,
        fig_name=f"{region_name}_{varname}_hour_lev_diff_localtime_global_land_ocean_20000101_20000131.png"
    )

# ---- Notebook cell 18: top-level definitions/configuration ----
varname = "Q"
def plot_hour_lev_diff_3panels(diff_dict, varname, region_name, local_time_label, savefig=True, fig_name=None):
    converted = {}
    vmax_all = 0.0

    for title, da in diff_dict.items():
        da_plot = convert_units_for_plot(da, varname)
        da_plot = da_plot.transpose("hour", "lev")
        converted[title] = da_plot

        data = da_plot.transpose("lev", "hour").values
        vmax_this = np.nanmax(np.abs(data))
        if np.isfinite(vmax_this):
            vmax_all = max(vmax_all, vmax_this)

    if vmax_all == 0:
        vmax_all = 1e-6
    levels = np.linspace(-vmax_all, vmax_all, 21)

    fig, axes = plt.subplots(1, 3, figsize=(16, 6), constrained_layout=True)

    cf = None
    for i, (title, da_plot) in enumerate(converted.items()):
        ax = axes[i]

        hours = da_plot["hour"].values
        lev = da_plot["lev"].values
        data = da_plot.transpose("lev", "hour").values

        cf = ax.contourf(
            hours, lev, data,
            levels=levels,
            cmap="RdBu_r",
            extend="both"
        )

        ax.contour(
            hours, lev, data,
            levels=[0],
            colors="k",
            linewidths=0.8,
            linestyles="--"
        )

        ax.set_ylim(1000, 0)
        ax.set_xlim(0, 23)
        ax.set_xticks(np.arange(0, 24, 3))
        ax.set_xlabel(local_time_label, fontsize=16)
        ax.tick_params(axis="both", labelsize=12)
        ax.set_title(title, fontsize=18)

        if i == 0:
            ax.set_ylabel("Pressure level (hPa)", fontsize=16)

    cbar = plt.colorbar(cf, ax=axes, pad=0.02)
    plot_units = list(converted.values())[0].attrs.get("plot_units", "")
    if plot_units:
        cbar.set_label(f"{varname} difference ({plot_units})", fontsize=16)
    else:
        cbar.set_label(f"{varname} difference", fontsize=16)
    cbar.ax.tick_params(labelsize=11)

    if fig_name is not None and savefig:
        plt.savefig(fig_name, dpi=220, bbox_inches="tight")
        print(f"Saved: {fig_name}")

    plt.show()
ctrl_hour_lev = regional_mean_hour_lev(
    ds_all["ctrl"], varname,
    lat_min, lat_max, lon_min, lon_max
)
diff_local_dict = {}

if RUN_AS_SCRIPT:
    for title, run_name in [
        ("Global forcing", "sens_global"),
        ("Land forcing", "sens_land"),
        ("Ocean forcing", "sens_ocean"),
    ]:
        test_hour_lev = regional_mean_hour_lev(
            ds_all[run_name], varname,
            lat_min, lat_max, lon_min, lon_max
        )
        diff_hour_lev = test_hour_lev - ctrl_hour_lev
        diff_hour_lev_local = shift_to_local_time(diff_hour_lev, utc_offset=utc_offset)
        diff_local_dict[title] = diff_hour_lev_local
    plot_hour_lev_diff_3panels(
        diff_local_dict,
        varname=varname,
        region_name=region_name,
        local_time_label=local_time_label,
        savefig=True,
        fig_name=f"{region_name}_{varname}_hour_lev_diff_localtime_global_land_ocean_20000101_20000131.png"
    )

# ---- Notebook cell 19: top-level definitions/configuration ----
varname = "Q"
def plot_hour_lev_diff_3panels(diff_dict, varname, region_name, local_time_label, savefig=True, fig_name=None):
    converted = {}
    vmax_all = 0.0

    for title, da in diff_dict.items():
        da_plot = convert_units_for_plot(da, varname)
        da_plot = da_plot.transpose("hour", "lev")
        converted[title] = da_plot

        data = da_plot.transpose("lev", "hour").values
        vmax_this = np.nanmax(np.abs(data))
        if np.isfinite(vmax_this):
            vmax_all = max(vmax_all, vmax_this)

    if vmax_all == 0:
        vmax_all = 1e-6
    levels = np.linspace(-vmax_all, vmax_all, 21)

    fig, axes = plt.subplots(1, 3, figsize=(16, 6), constrained_layout=True)

    cf = None
    for i, (title, da_plot) in enumerate(converted.items()):
        ax = axes[i]

        hours = da_plot["hour"].values
        lev = da_plot["lev"].values
        data = da_plot.transpose("lev", "hour").values

        cf = ax.contourf(
            hours, lev, data,
            levels=levels,
            cmap="RdBu_r",
            extend="both"
        )

        ax.contour(
            hours, lev, data,
            levels=[0],
            colors="k",
            linewidths=0.8,
            linestyles="--"
        )

        ax.set_ylim(1000, 0)
        ax.set_xlim(0, 23)
        ax.set_xticks(np.arange(0, 24, 3))
        ax.set_xlabel(local_time_label, fontsize=16)
        ax.tick_params(axis="both", labelsize=12)
        ax.set_title(title, fontsize=18)

        if i == 0:
            ax.set_ylabel("Pressure level (hPa)", fontsize=16)

    cbar = plt.colorbar(cf, ax=axes, pad=0.02)
    plot_units = list(converted.values())[0].attrs.get("plot_units", "")
    if plot_units:
        cbar.set_label(f"{varname} difference ({plot_units})", fontsize=16)
    else:
        cbar.set_label(f"{varname} difference", fontsize=16)
    cbar.ax.tick_params(labelsize=11)

    if fig_name is not None and savefig:
        plt.savefig(fig_name, dpi=220, bbox_inches="tight")
        print(f"Saved: {fig_name}")

    plt.show()
ctrl_hour_lev = regional_mean_hour_lev(
    ds_all["ctrl"], varname,
    lat_min, lat_max, lon_min, lon_max
)
diff_local_dict = {}

if RUN_AS_SCRIPT:
    for title, run_name in [
        ("Global forcing", "sens_global"),
        ("Land forcing", "sens_land"),
        ("Ocean forcing", "sens_ocean"),
    ]:
        test_hour_lev = regional_mean_hour_lev(
            ds_all[run_name], varname,
            lat_min, lat_max, lon_min, lon_max
        )
        diff_hour_lev = test_hour_lev - ctrl_hour_lev
        diff_hour_lev_local = shift_to_local_time(diff_hour_lev, utc_offset=utc_offset)
        diff_local_dict[title] = diff_hour_lev_local
    plot_hour_lev_diff_3panels(
        diff_local_dict,
        varname=varname,
        region_name=region_name,
        local_time_label=local_time_label,
        savefig=True,
        fig_name=f"{region_name}_{varname}_hour_lev_diff_localtime_global_land_ocean_20000101_20000131.png"
    )

# ---- Notebook cell 20: top-level definitions/configuration ----
varname = "Q"
def plot_hour_lev_diff_3panels(diff_dict, varname, region_name, local_time_label, savefig=True, fig_name=None):
    converted = {}
    vmax_all = 0.0

    for title, da in diff_dict.items():
        da_plot = convert_units_for_plot(da, varname)
        da_plot = da_plot.transpose("hour", "lev")
        converted[title] = da_plot

        data = da_plot.transpose("lev", "hour").values
        vmax_this = np.nanmax(np.abs(data))
        if np.isfinite(vmax_this):
            vmax_all = max(vmax_all, vmax_this)

    if vmax_all == 0:
        vmax_all = 1e-6
    levels = np.linspace(-vmax_all, vmax_all, 21)

    fig, axes = plt.subplots(1, 3, figsize=(16, 6), constrained_layout=True)

    cf = None
    for i, (title, da_plot) in enumerate(converted.items()):
        ax = axes[i]

        hours = da_plot["hour"].values
        lev = da_plot["lev"].values
        data = da_plot.transpose("lev", "hour").values

        cf = ax.contourf(
            hours, lev, data,
            levels=levels,
            cmap="RdBu_r",
            extend="both"
        )

        ax.contour(
            hours, lev, data,
            levels=[0],
            colors="k",
            linewidths=0.8,
            linestyles="--"
        )

        ax.set_ylim(1000, 0)
        ax.set_xlim(0, 23)
        ax.set_xticks(np.arange(0, 24, 3))
        ax.set_xlabel(local_time_label, fontsize=16)
        ax.tick_params(axis="both", labelsize=12)
        ax.set_title(title, fontsize=18)

        if i == 0:
            ax.set_ylabel("Pressure level (hPa)", fontsize=16)

    cbar = plt.colorbar(cf, ax=axes, pad=0.02)
    plot_units = list(converted.values())[0].attrs.get("plot_units", "")
    if plot_units:
        cbar.set_label(f"{varname} difference ({plot_units})", fontsize=16)
    else:
        cbar.set_label(f"{varname} difference", fontsize=16)
    cbar.ax.tick_params(labelsize=11)

    if fig_name is not None and savefig:
        plt.savefig(fig_name, dpi=220, bbox_inches="tight")
        print(f"Saved: {fig_name}")

    plt.show()
ctrl_hour_lev = regional_mean_hour_lev(
    ds_all["ctrl"], varname,
    lat_min, lat_max, lon_min, lon_max
)
diff_local_dict = {}

if RUN_AS_SCRIPT:
    for title, run_name in [
        ("Global forcing", "sens_global"),
        ("Land forcing", "sens_land"),
        ("Ocean forcing", "sens_ocean"),
    ]:
        test_hour_lev = regional_mean_hour_lev(
            ds_all[run_name], varname,
            lat_min, lat_max, lon_min, lon_max
        )
        diff_hour_lev = test_hour_lev - ctrl_hour_lev
        diff_hour_lev_local = shift_to_local_time(diff_hour_lev, utc_offset=utc_offset)
        diff_local_dict[title] = diff_hour_lev_local
    plot_hour_lev_diff_3panels(
        diff_local_dict,
        varname=varname,
        region_name=region_name,
        local_time_label=local_time_label,
        savefig=True,
        fig_name=f"{region_name}_{varname}_hour_lev_diff_localtime_global_land_ocean_20000101_20000131.png"
    )

# ---- Notebook cell 21: top-level definitions/configuration ----
varname = "Q"
def plot_hour_lev_diff_3panels(diff_dict, varname, region_name, local_time_label, savefig=True, fig_name=None):
    converted = {}
    vmax_all = 0.0

    for title, da in diff_dict.items():
        da_plot = convert_units_for_plot(da, varname)
        da_plot = da_plot.transpose("hour", "lev")
        converted[title] = da_plot

        data = da_plot.transpose("lev", "hour").values
        vmax_this = np.nanmax(np.abs(data))
        if np.isfinite(vmax_this):
            vmax_all = max(vmax_all, vmax_this)

    if vmax_all == 0:
        vmax_all = 1e-6
    levels = np.linspace(-vmax_all, vmax_all, 21)

    fig, axes = plt.subplots(1, 3, figsize=(16, 6), constrained_layout=True)

    cf = None
    for i, (title, da_plot) in enumerate(converted.items()):
        ax = axes[i]

        hours = da_plot["hour"].values
        lev = da_plot["lev"].values
        data = da_plot.transpose("lev", "hour").values

        cf = ax.contourf(
            hours, lev, data,
            levels=levels,
            cmap="RdBu_r",
            extend="both"
        )

        ax.contour(
            hours, lev, data,
            levels=[0],
            colors="k",
            linewidths=0.8,
            linestyles="--"
        )

        ax.set_ylim(1000, 0)
        ax.set_xlim(0, 23)
        ax.set_xticks(np.arange(0, 24, 3))
        ax.set_xlabel(local_time_label, fontsize=16)
        ax.tick_params(axis="both", labelsize=12)
        ax.set_title(title, fontsize=18)

        if i == 0:
            ax.set_ylabel("Pressure level (hPa)", fontsize=16)

    cbar = plt.colorbar(cf, ax=axes, pad=0.02)
    plot_units = list(converted.values())[0].attrs.get("plot_units", "")
    if plot_units:
        cbar.set_label(f"{varname} difference ({plot_units})", fontsize=16)
    else:
        cbar.set_label(f"{varname} difference", fontsize=16)
    cbar.ax.tick_params(labelsize=11)

    if fig_name is not None and savefig:
        plt.savefig(fig_name, dpi=220, bbox_inches="tight")
        print(f"Saved: {fig_name}")

    plt.show()
ctrl_hour_lev = regional_mean_hour_lev(
    ds_all["ctrl"], varname,
    lat_min, lat_max, lon_min, lon_max
)
diff_local_dict = {}

if RUN_AS_SCRIPT:
    for title, run_name in [
        ("Global forcing", "sens_global"),
        ("Land forcing", "sens_land"),
        ("Ocean forcing", "sens_ocean"),
    ]:
        test_hour_lev = regional_mean_hour_lev(
            ds_all[run_name], varname,
            lat_min, lat_max, lon_min, lon_max
        )
        diff_hour_lev = test_hour_lev - ctrl_hour_lev
        diff_hour_lev_local = shift_to_local_time(diff_hour_lev, utc_offset=utc_offset)
        diff_local_dict[title] = diff_hour_lev_local
    plot_hour_lev_diff_3panels(
        diff_local_dict,
        varname=varname,
        region_name=region_name,
        local_time_label=local_time_label,
        savefig=True,
        fig_name=f"{region_name}_{varname}_hour_lev_diff_localtime_global_land_ocean_20000101_20000131.png"
    )

# ---- Notebook cell 22: top-level definitions/configuration ----
varname = "Q"
def plot_hour_lev_diff_3panels(diff_dict, varname, region_name, local_time_label, savefig=True, fig_name=None):
    converted = {}
    vmax_all = 0.0

    for title, da in diff_dict.items():
        da_plot = convert_units_for_plot(da, varname)
        da_plot = da_plot.transpose("hour", "lev")
        converted[title] = da_plot

        data = da_plot.transpose("lev", "hour").values
        vmax_this = np.nanmax(np.abs(data))
        if np.isfinite(vmax_this):
            vmax_all = max(vmax_all, vmax_this)

    if vmax_all == 0:
        vmax_all = 1e-6
    levels = np.linspace(-vmax_all, vmax_all, 21)

    fig, axes = plt.subplots(1, 3, figsize=(16, 6), constrained_layout=True)

    cf = None
    for i, (title, da_plot) in enumerate(converted.items()):
        ax = axes[i]

        hours = da_plot["hour"].values
        lev = da_plot["lev"].values
        data = da_plot.transpose("lev", "hour").values

        cf = ax.contourf(
            hours, lev, data,
            levels=levels,
            cmap="RdBu_r",
            extend="both"
        )

        ax.contour(
            hours, lev, data,
            levels=[0],
            colors="k",
            linewidths=0.8,
            linestyles="--"
        )

        ax.set_ylim(1000, 0)
        ax.set_xlim(0, 23)
        ax.set_xticks(np.arange(0, 24, 3))
        ax.set_xlabel(local_time_label, fontsize=16)
        ax.tick_params(axis="both", labelsize=12)
        ax.set_title(title, fontsize=18)

        if i == 0:
            ax.set_ylabel("Pressure level (hPa)", fontsize=16)

    cbar = plt.colorbar(cf, ax=axes, pad=0.02)
    plot_units = list(converted.values())[0].attrs.get("plot_units", "")
    if plot_units:
        cbar.set_label(f"{varname} difference ({plot_units})", fontsize=16)
    else:
        cbar.set_label(f"{varname} difference", fontsize=16)
    cbar.ax.tick_params(labelsize=11)

    if fig_name is not None and savefig:
        plt.savefig(fig_name, dpi=220, bbox_inches="tight")
        print(f"Saved: {fig_name}")

    plt.show()
ctrl_hour_lev = regional_mean_hour_lev(
    ds_all["ctrl"], varname,
    lat_min, lat_max, lon_min, lon_max
)
diff_local_dict = {}

if RUN_AS_SCRIPT:
    for title, run_name in [
        ("Global forcing", "sens_global"),
        ("Land forcing", "sens_land"),
        ("Ocean forcing", "sens_ocean"),
    ]:
        test_hour_lev = regional_mean_hour_lev(
            ds_all[run_name], varname,
            lat_min, lat_max, lon_min, lon_max
        )
        diff_hour_lev = test_hour_lev - ctrl_hour_lev
        diff_hour_lev_local = shift_to_local_time(diff_hour_lev, utc_offset=utc_offset)
        diff_local_dict[title] = diff_hour_lev_local
    plot_hour_lev_diff_3panels(
        diff_local_dict,
        varname=varname,
        region_name=region_name,
        local_time_label=local_time_label,
        savefig=True,
        fig_name=f"{region_name}_{varname}_hour_lev_diff_localtime_global_land_ocean_20000101_20000131.png"
    )

# ---- Notebook cell 23: top-level definitions/configuration ----
# No top-level definitions extracted from this cell.

if RUN_AS_SCRIPT:
    df_test.columns

# ---- Notebook cell 24: top-level definitions/configuration ----
df_test = pd.read_parquet(path_SSF+aa_SSF[3])
lon_min = df_test['Lon_SSF'].min()
lon_max = df_test['Lon_SSF'].max()
lat_min = df_test['Lat_SSF'].min()
lat_max = df_test['Lat_SSF'].max()
lon, lat = np.meshgrid(np.linspace(lon_min+0.25, lon_max-0.25, 4*int(lon_max-lon_min)+1), np.linspace(lat_min+0.25, lat_max-0.25, 4*int(lat_max-lat_min)+1))
day = df_test['DayOfYear'].values[0]
sunglint_flag_nearest = func_get_annual_var(df_test,'sunglint_flag_nearest', lat_max, lat_min, lon_max, lon_min)
SW_flux = func_get_annual_var(df_test,'TOA_SSF', lat_max, lat_min, lon_max, lon_min)

if RUN_AS_SCRIPT:
    draw_plt(lon, lat, sunglint_flag_nearest, 'sunglint_flag_nearest_2019', 'date: {}'.format(day), lon_min, lon_max, lat_min, lat_max)
    draw_plt(lon, lat, SW_flux, 'SW_flux_2019', 'date: {}'.format(day), lon_min, lon_max, lat_min, lat_max, vmin=0, vmax=200, cmap='jet')


def main():
    """Notebook-export compatibility entrypoint."""
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
