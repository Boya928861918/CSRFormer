#!/opt/conda/bin/python
"""
Source notebook: P1_CERES_slice.ipynb
Purpose: Slice CERES SSF source files and export footprint-level parquet subsets.
Upstream inputs: CERES SSF source files under the configured raw-data directories.
Downstream outputs: Hourly or grouped parquet outputs used by later preprocessing stages.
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
from pyhdf.SD import SD, SDC
import numpy as np
import pprint
import os
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import pprint
from global_land_mask import globe
import pandas as pd
import xarray as xr
from scipy.interpolate import NearestNDInterpolator # nearest-neighbor interpolation
import datetime
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER
from scipy.interpolate import griddata
from tqdm import tqdm
import multiprocessing

# ---- Notebook cell 2: top-level definitions/configuration ----
path_SSF = r'/work10/share/CERES/SSF/SW_and_LW/2021/'
path_save = r'/work10/boyang/LW_Clear_Sky_ML_Program/train_data/CERES_SSF_SW_AND_LW/all/2021/'
path_save_water = r'/work10/boyang/LW_Clear_Sky_ML_Program/train_data/CERES_SSF_SW_AND_LW/water/2021/'
aa_SSF = [txt for txt in os.listdir(path_SSF) if ((txt.endswith('.nc')))]

if RUN_AS_SCRIPT:
    if not os.path.exists(path_save):
        os.makedirs(path_save)
    if not os.path.exists(path_save_water):
        os.makedirs(path_save_water)

# ---- Notebook cell 3: top-level definitions/configuration ----
ds_test = xr.open_dataset(path_SSF+aa_SSF[0], engine='netcdf4')

if RUN_AS_SCRIPT:
    ds_test

# ---- Notebook cell 4: top-level definitions/configuration ----
# No top-level definitions extracted from this cell.

if RUN_AS_SCRIPT:
    ds_test.Longitude_of_CERES_FOV_at_surface.values.max()

# ---- Notebook cell 5: top-level definitions/configuration ----
def func_filter_clear_sky_ocean(Clear_Frac,Lat_SSF,Lon_SSF):
    ocean_clr = np.full((Clear_Frac.shape[0],),False)
    for ii in range(Lat_SSF.shape[0]):
        if Clear_Frac[ii,]>90:
            if ~globe.is_land(Lat_SSF[ii,],Lon_SSF[ii,]):
                ocean_clr[ii,] = True
# get data
    return ocean_clr

# ---- Notebook cell 6: top-level definitions/configuration ----
def func_read_clr_var(data_temp,valid_range_0,valid_range_1):
# read the data
    data_temp = data_temp+0.0
    data_temp[data_temp>valid_range_1] = np.nan
    data_temp[data_temp<valid_range_0] = np.nan
    data_need = data_temp[:,np.newaxis]
# get data
    return data_need

# ---- Notebook cell 7: top-level definitions/configuration ----
def func_read_CERES_SSF(data_name):
    data_SSF_ = xr.open_dataset(path_SSF+data_name, engine='netcdf4', chunks={'time': 'auto'})
    time_array = data_SSF_.time.values   
    date_only_array = np.datetime_as_string(time_array, unit='h')[:,np.newaxis]

    Clear_Frac = data_SSF_.Clear_layer_overlap_percent_coverages.values[:,0][:,np.newaxis]
    Lat_SSF = data_SSF_.Colatitude_of_CERES_FOV_at_surface.values
    Lat_SSF = 90.0 - Lat_SSF
    Lat_SSF = func_read_clr_var(Lat_SSF, -90, 90)
    Lon_SSF = data_SSF_.Longitude_of_CERES_FOV_at_surface.values
    Lon_SSF[Lon_SSF>180] = Lon_SSF[Lon_SSF>180] - 360
    Lon_SSF = func_read_clr_var(Lon_SSF, -180, 180)

    Surface_type_index = data_SSF_.Surface_type_index.values[:,0]
    Surface_type_index = func_read_clr_var(Surface_type_index,1,20)
    Surface_type_percent = data_SSF_.Surface_type_percent_coverage.values[:,0]
    Surface_type_percent = func_read_clr_var(Surface_type_percent,0,100)

    ocean_clr = func_filter_clear_sky_ocean(Clear_Frac,Lat_SSF,Lon_SSF)[:,np.newaxis]

    SZA_SSF = data_SSF_.CERES_solar_zenith_at_surface.values
    SZA_SSF = func_read_clr_var(SZA_SSF,0,180)
    VZA_SSF = data_SSF_.CERES_viewing_zenith_at_surface.values
    VZA_SSF = func_read_clr_var(VZA_SSF,0,90)
    RZA_SSF = data_SSF_.CERES_relative_azimuth_at_surface.values
    RZA_SSF = func_read_clr_var(RZA_SSF,0,360)

    RH_Col = data_SSF_.Column_averaged_relative_humidity.values
    RH_Col = func_read_clr_var(RH_Col,0,100)
    wind_U = data_SSF_.Surface_wind___U_vector.values
    wind_U = func_read_clr_var(wind_U,-100,100)
    wind_V = data_SSF_.Surface_wind___V_vector.values
    wind_V = func_read_clr_var(wind_V,-100,100)
    surface_temp = data_SSF_.Surface_skin_temperature.values
    surface_temp = func_read_clr_var(surface_temp, 175, 375)
    surface_albedo = data_SSF_.CERES_broadband_surface_albedo.values
    surface_albedo = func_read_clr_var(surface_albedo,0,1)

    TOA_SSF = data_SSF_.CERES_SW_TOA_flux___upwards.values
    TOA_SSF = func_read_clr_var(TOA_SSF,0,1400)
    Solar_SSF = data_SSF_.TOA_Incoming_Solar_Radiation.values
    Solar_SSF = func_read_clr_var(Solar_SSF,0,1400)
    LW_upward_SSF = data_SSF_.CERES_LW_TOA_flux___upwards.values
    LW_upward_SSF = func_read_clr_var(LW_upward_SSF,0,500)

    COD_SSF_1 = data_SSF_.Mean_visible_optical_depth_for_cloud_layer.values[:, 0]
    COD_SSF_1 = func_read_clr_var(COD_SSF_1,0,50)
    COD_SSF_2 = data_SSF_.Mean_visible_optical_depth_for_cloud_layer.values[:, 1]
    COD_SSF_2 = func_read_clr_var(COD_SSF_2,0,50)

    CTP_SSF_1 = data_SSF_.Mean_cloud_top_pressure_for_cloud_layer.values[:, 0]
    CTP_SSF_1 = func_read_clr_var(CTP_SSF_1,100,1100)
    CTP_SSF_2 = data_SSF_.Mean_cloud_top_pressure_for_cloud_layer.values[:, 1]
    CTP_SSF_2 = func_read_clr_var(CTP_SSF_2,100,1100)

    CTT_SSF_1 = data_SSF_.Mean_cloud_top_temperature_for_cloud_layer.values[:, 0]
    CTT_SSF_1 = func_read_clr_var(CTT_SSF_1,100,350)
    CTT_SSF_2 = data_SSF_.Mean_cloud_top_temperature_for_cloud_layer.values[:, 1]
    CTT_SSF_2 = func_read_clr_var(CTT_SSF_2,100,350)
    
    CBP_SSF_1 = data_SSF_.Mean_cloud_base_pressure_for_cloud_layer.values[:, 0]
    CBP_SSF_1 = func_read_clr_var(CBP_SSF_1,100,1100)
    CBP_SSF_2 = data_SSF_.Mean_cloud_base_pressure_for_cloud_layer.values[:, 1]
    CBP_SSF_2 = func_read_clr_var(CBP_SSF_2,100,1100)
    
    CBT_SSF_1 = data_SSF_.Mean_cloud_base_temperature_for_cloud_layer.values[:, 0]
    CBT_SSF_1 = func_read_clr_var(CBT_SSF_1,100,350)
    CBT_SSF_2 = data_SSF_.Mean_cloud_base_temperature_for_cloud_layer.values[:, 1]
    CBT_SSF_2 = func_read_clr_var(CBT_SSF_2,100,350)
    
    LWP_SSF_1 = data_SSF_.Mean_liquid_water_path_for_cloud_layer__3_7_.values[:, 0]
    LWP_SSF_1 = func_read_clr_var(LWP_SSF_1,0,10000)
    LWP_SSF_2 = data_SSF_.Mean_liquid_water_path_for_cloud_layer__3_7_.values[:, 1]
    LWP_SSF_2 = func_read_clr_var(LWP_SSF_2,0,10000)
    
    IWP_SSF_1 = data_SSF_.Mean_ice_water_path_for_cloud_layer__3_7_.values[:, 0]
    IWP_SSF_1 = func_read_clr_var(IWP_SSF_1,0,10000)
    IWP_SSF_2 = data_SSF_.Mean_ice_water_path_for_cloud_layer__3_7_.values[:, 1]
    IWP_SSF_2 = func_read_clr_var(IWP_SSF_2,0,10000)
    
    CER_SSF_37_1 = data_SSF_.Mean_water_particle_radius_for_cloud_layer__3_7_.values[:, 0]
    CER_SSF_37_1 = func_read_clr_var(CER_SSF_37_1,0,40)
    CER_SSF_37_2 = data_SSF_.Mean_water_particle_radius_for_cloud_layer__3_7_.values[:, 1]
    CER_SSF_37_2 = func_read_clr_var(CER_SSF_37_2,0,40)
    
    CER_SSF_12_1 = data_SSF_.Mean_water_particle_radius_for_cloud_layer__1_2_.values[:, 0]
    CER_SSF_12_1 = func_read_clr_var(CER_SSF_12_1,0,40)
    CER_SSF_12_2 = data_SSF_.Mean_water_particle_radius_for_cloud_layer__1_2_.values[:, 1]
    CER_SSF_12_2 = func_read_clr_var(CER_SSF_12_2,0,40)

    CER_SSF_21_1 = data_SSF_.Mean_water_particle_radius_for_cloud_layer__2_1_.values[:, 0]
    CER_SSF_21_1 = func_read_clr_var(CER_SSF_21_1,0,40)
    CER_SSF_21_2 = data_SSF_.Mean_water_particle_radius_for_cloud_layer__2_1_.values[:, 1]
    CER_SSF_21_2 = func_read_clr_var(CER_SSF_21_2,0,40)

    data_SSF_.close()
    del data_SSF_
    data_need_ = np.concatenate((Lat_SSF, Lon_SSF, SZA_SSF,VZA_SSF,RZA_SSF,RH_Col,wind_U,wind_V, surface_temp, surface_albedo, TOA_SSF,Solar_SSF,LW_upward_SSF, 
                                 COD_SSF_1, COD_SSF_2, CTP_SSF_1, CTP_SSF_2, CTT_SSF_1, CTT_SSF_2, CBP_SSF_1, CBP_SSF_2, CBT_SSF_1, CBT_SSF_2, 
                                 LWP_SSF_1, LWP_SSF_2, IWP_SSF_1, IWP_SSF_2,
                                 CER_SSF_37_1, CER_SSF_37_2, CER_SSF_12_1, CER_SSF_12_2, CER_SSF_21_1, CER_SSF_21_2,        
                                 date_only_array, ocean_clr, Surface_type_index, Surface_type_percent, Clear_Frac),axis=1)
    data_list = ['Lat_SSF', 'Lon_SSF', 'SZA_SSF','VZA_SSF','RZA_SSF','RH_Col','wind_U','wind_V','surface_temp', 'surface_albedo', 
                 'TOA_SSF','Solar_SSF','LW_upward_SSF',
                 'COD_SSF_1', 'COD_SSF_2', 'CTP_SSF_1', 'CTP_SSF_2', 'CTT_SSF_1', 'CTT_SSF_2','CBP_SSF_1', 'CBP_SSF_2', 'CBT_SSF_1', 'CBT_SSF_2', 
                 'LWP_SSF_1', 'LWP_SSF_2', 'IWP_SSF_1', 'IWP_SSF_2',
                 'CER_SSF_37_1', 'CER_SSF_37_2', 'CER_SSF_12_1', 'CER_SSF_12_2', 'CER_SSF_21_1','CER_SSF_21_2',
                 'date', 'ocean_clr', 'Surface_type_index', 'Surface_type_percent', 'Clear_Frac']
    
    df = pd.DataFrame(data_need_, columns=data_list)
    df = df.replace("nan",np.nan)
    # df = df[df['ocean_clr']=='True']
    
    df['Surface_type_percent'] = df['Surface_type_percent'].astype(float)
    df['Surface_type_index'] = df['Surface_type_index'].astype(float)
    df_water = df[df['Surface_type_index']==17.0]
    df_water = df_water[df_water['Surface_type_percent']>95]
    
    df = df.dropna(subset=['Solar_SSF'])
    df_water = df_water.dropna(subset=['Solar_SSF'])
    del data_need_
    return df, df_water

# ---- Notebook cell 8: top-level definitions/configuration ----
def func_CERES_into_group(data_name):

    df, df_water = func_read_CERES_SSF(data_name)
    grouped = df.groupby('date')
    grouped_water = df_water.groupby('date')
    for group_name, group_data in grouped:
        year = group_name[0:4]
        month = group_name[5:7]
        day = group_name[8:10]
        hour = group_name[11:13]
        date = year+month+day+hour
        file_name = 'CERES_SSF_Aqua-XTRK_'+date+'.parquet'
        #clear
        
        #all
        group_data.to_parquet(path_save+file_name)

        del group_data, group_name

    for group_name, group_data in grouped_water:
        year = group_name[0:4]
        month = group_name[5:7]
        day = group_name[8:10]
        hour = group_name[11:13]
        date = year+month+day+hour
        file_name = 'CERES_SSF_Aqua-XTRK_'+date+'.parquet'
        #clear
        
        #all
        group_data.to_parquet(path_save_water+file_name)

        del group_data, group_name
    del df, grouped, df_water, grouped_water
    return 0

# ---- Notebook cell 9: top-level definitions/configuration ----
# No top-level definitions extracted from this cell.

# ---- Notebook cell 10: top-level definitions/configuration ----
data_SSF_ = xr.open_dataset(path_SSF+aa_SSF[0], engine='netcdf4')

# ---- Notebook cell 11: top-level definitions/configuration ----
# No top-level definitions extracted from this cell.

if RUN_AS_SCRIPT:
    data_SSF_

# ---- Notebook cell 12: top-level definitions/configuration ----
pool = multiprocessing.Pool(processes=12)

if RUN_AS_SCRIPT:
    with tqdm(total=len(aa_SSF)) as pbar:
        for result in pool.imap_unordered(func_CERES_into_group, aa_SSF):
            if result and "Error" in result:
                print(result)
            pbar.update()
    pool.close()
    pool.join()
    print("All tasks finished.")

# ---- Notebook cell 13: top-level definitions/configuration ----
def draw_plt(x_, y_, z_, plt_name, title, ocean_mask=None):
        proj = ccrs.PlateCarree()
        # fig, ax = plt.subplots(1,1,figsize=(28,5), subplot_kw={'projection': proj})

        plt.figure(num=None, figsize=(18, 10), dpi=80, facecolor='w', edgecolor='k')
        ax = plt.axes(projection=ccrs.PlateCarree())

        ax.coastlines(resolution='110m')    # draw coastlines
        gl=ax.gridlines(draw_labels=True,linestyle=":",linewidth=0.3 ,x_inline=False, y_inline=False,color='k')
        gl.xformatter = LONGITUDE_FORMATTER  #format the axes as longitude/latitude            
        gl.yformatter = LATITUDE_FORMATTER
        # extent = [int(lon_min), int(lon_max), int(lat_min), int(lat_max)]
        if isinstance(ocean_mask, np.ndarray) and ocean_mask.size > 0:
                z_[ocean_mask==0] = np.nan
        print('start!')

        #set the figure font
        font = {'family' : 'serif',
                'color'  : 'darkred',
                'weight' : 'normal',
                'size'   : 16,
                }

        cmap =  ['black','red','mediumblue','deepskyblue','darkorange']
        if plt_name == 'COD':
                img = ax.pcolormesh(x_, y_, z_,cmap='jet', vmin=np.log10(2), vmax=np.log10(75))

                cbar = plt.colorbar(img, ax=ax)

                cbar.set_label('COD',fontdict=font)
                cbar.set_ticks([np.log10(2), np.log10(5), np.log10(10), np.log10(25), np.log10(40), np.log10(60),np.log10(75)])
                cbar.set_ticklabels(( '2','5','10', '25','40','60', '75'))
        elif plt_name == 'CRE':
                img = ax.pcolormesh(x_, y_, z_,cmap='jet', vmin=0, vmax=600)
                cbar = plt.colorbar(img, ax=ax)
        elif plt_name == 'cloud albedo':
                img = ax.pcolormesh(x_, y_, z_,cmap='jet', vmin=0.1, vmax=0.8)
                cbar = plt.colorbar(img, ax=ax)
        elif plt_name == 'CTT':
                img = ax.pcolormesh(x_, y_, z_,cmap='jet', vmin=200, vmax=300)
                cbar = plt.colorbar(img, ax=ax)
        else:
                img = ax.pcolormesh(x_, y_, z_,cmap='jet')
                cbar = plt.colorbar(img, ax=ax)

        print('OK!')


        plt.xticks(fontsize=8)
        plt.yticks(fontsize=8)
        plt.title(title+plt_name, fontsize=15)
        plt.show()

# ---- Notebook cell 14: top-level definitions/configuration ----
def func_get_annual_var(df,var_need, lat_max, lat_min, lon_max, lon_min):
    bins_lat=np.linspace(lat_min+0.25, lat_max-0.25, 4*int(lat_max-lat_min+1))
    dim_lat=len(bins_lat)
    bins_lon=np.linspace(lon_min+0.25, lon_max-0.25, 4*int(lon_max-lon_min+1))
    dim_lon=len(bins_lon)

    bins1=pd.cut(df_test['Lat_SSF'],bins_lat)
    bins2=pd.cut(df_test['Lon_SSF'],bins_lon)
    # bins3=pd.cut(df['Day'],bins_day)
    data_vector = df.groupby([bins1,bins2])[var_need].mean().values
    data_year = data_vector.reshape(dim_lat-1,dim_lon-1)

    return data_year

# ---- Notebook cell 15: top-level definitions/configuration ----
data_list = ['Lat_SSF', 'Lon_SSF', 'SZA_SSF','VZA_SSF','RZA_SSF','RH_Col','wind_U','wind_V','TOA_SSF','Solar_SSF','date', 'ocean_clr', 'Surface_type_index', 'Surface_type_percent']
df_test = df_test_.copy()
lon_match = df_test['Lon_SSF'].to_numpy().astype(float)
lat_match = df_test['Lat_SSF'].to_numpy().astype(float)
lon_min = np.floor(np.nanmin(lon_match))
lon_max = np.ceil(np.nanmax(lon_match))
lon_0 = (lon_min+lon_max)/2
lat_min = np.floor(np.nanmin(lat_match))
lat_max = np.ceil(np.nanmax(lat_match))
lats = np.linspace(lat_min+0.25, lat_max-0.25, 4*int(lat_max-lat_min))
lons = np.linspace(lon_min+0.25, lon_max-0.25, 4*int(lon_max-lon_min))
x, y = np.meshgrid(np.linspace(lon_min, lon_max, 4*int(lon_max-lon_min+1)), np.linspace(lat_min, lat_max, 4*int(lat_max-lat_min+1)))
z = func_get_annual_var(df_test,data_list[8], lat_max, lat_min, lon_max, lon_min)

if RUN_AS_SCRIPT:
    draw_plt(x, y ,z, 'Solar_SSF', 'CERES 0.25degree 2003.01-12-19 clear')

# ---- Notebook cell 16: top-level definitions/configuration ----
# No top-level definitions extracted from this cell.

if RUN_AS_SCRIPT:
    aa_hour[6]

# ---- Notebook cell 17: top-level definitions/configuration ----
# No top-level definitions extracted from this cell.

if RUN_AS_SCRIPT:
    df_test


def main():
    """Notebook-export compatibility entrypoint."""
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
