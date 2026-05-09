#!/opt/conda/bin/python
"""
Source notebook: P3_CERES_Reanalysis_match.ipynb
Purpose: Match CERES footprints with ERA5, MERRA-2, and SST products.
Upstream inputs: CERES parquet files plus ERA5, MERRA-2, and SST inputs.
Downstream outputs: Matched parquet and NetCDF files used to build training datasets.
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
import warnings

if RUN_AS_SCRIPT:
    warnings.filterwarnings('ignore')

# ---- Notebook cell 3: top-level definitions/configuration ----
def create_save_dir(path_save):
    if not os.path.exists(path_save):
        os.makedirs(path_save)
    return None

# ---- Notebook cell 4: top-level definitions/configuration ----
year = 2021
path_SSF = r'/work10/boyang/LW_Clear_Sky_ML_Program/train_data/CERES_SSF_SW_AND_LW/water/{}/'.format(year)
path_MERRA2_AOD = r'/work9/caoyang/MERRA2_AOD_Daily/'
path_MERRA2_aerosol = r'/work10/boyang/MERRA2_profile/hourly_1H/{}/'.format(year)
path_ERA5_upper = r'/work10/share/ERA5/pressure_levels/upper_500hPa/hourly/{}/'.format(year)
path_ERA5_below = r'/work10/share/ERA5/ERA5_jhliu/pressure_levels/{}/'.format(year)
path_ERA5 = r'/work10/share/ERA5/ERA5_jhliu/single_levels/{}/'.format(year)
path_SST = r'/work9/caoyang/SST/'
path_save = r'/work10/boyang/LW_Clear_Sky_ML_Program/train_data/CERES/hour/{}/'.format(year)
path_save_ERA5 = r'/work10/boyang/LW_Clear_Sky_ML_Program/train_data/ERA5/hour/{}/'.format(year)
path_save_MERRA2 = r'/work10/boyang/LW_Clear_Sky_ML_Program/train_data/MERRA2/hour/{}/'.format(year)
aa_SSF = [txt for txt in os.listdir(path_SSF) if txt.endswith('.parquet')]
aa_SST = [txt for txt in os.listdir(path_SST) if txt.endswith('.nc')]
aa_AOD = [txt for txt in os.listdir(path_MERRA2_AOD) if txt.endswith('.nc4')]
aa_ERA = [txt for txt in os.listdir(path_ERA5) if txt.endswith('.nc')]
aa_MERRA2_aerosol = [txt for txt in os.listdir(path_MERRA2_aerosol) if txt.endswith('.nc4')]

if RUN_AS_SCRIPT:
    create_save_dir(path_save)
    create_save_dir(path_save_ERA5)
    create_save_dir(path_save_MERRA2)
    aa_MERRA2_aerosol.sort(), aa_SSF.sort()

# ---- Notebook cell 5: top-level definitions/configuration ----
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
def func_get_annual_var(df,var_need, lat_max, lat_min, lon_max, lon_min):
    bins_lat=np.linspace(lat_min+0.25, lat_max-0.25, 4*int(lat_max-lat_min+1))
    dim_lat=len(bins_lat)
    bins_lon=np.linspace(lon_min+0.25, lon_max-0.25, 4*int(lon_max-lon_min+1))
    dim_lon=len(bins_lon)

    bins1=pd.cut(df['Lat_SSF'],bins_lat)
    bins2=pd.cut(df['Lon_SSF'],bins_lon)
    # bins3=pd.cut(df['Day'],bins_day)
    data_vector = df.groupby([bins1,bins2])[var_need].mean().values
    data_year = data_vector.reshape(dim_lat-1,dim_lon-1)

    return data_year

# ---- Notebook cell 6: top-level definitions/configuration ----
def func3(year, month, day):
    date = datetime.date(year, month, day)
    return date.strftime('%j') # %j gives the day of year as a decimal number

# ---- Notebook cell 7: top-level definitions/configuration ----
fname_SST = aa_SST[0]
ds_SST = xr.open_dataset(path_SST+fname_SST)
SST_year = ds_SST["sst"].data
SST_year[(SST_year<-1.8) | (SST_year>35.8)] = np.nan
lat_SST = ds_SST["lat"].data #[-89.875       89.875]
lon_SST = ds_SST["lon"].data # [0.125       359.875]

# ---- Notebook cell 8: top-level definitions/configuration ----
def func_colocate_SST(SST_year,lat_SST,lon_SST,file_name,Lat_clr,Lon_clr):
    year_sst = int(file_name[-18:-14])
    mm_sst = int(file_name[-14:-12])
    dd_sst = int(file_name[-12:-10])

    lons0, lats0 = np.meshgrid(lon_SST, lat_SST)
    lons_re0 = np.squeeze(lons0.reshape(1,-1))
    lats_re0 = np.squeeze(lats0.reshape(1,-1))
    
    day_num = int(func3(year_sst, mm_sst, dd_sst))
    
    SST_temp = SST_year[day_num-1,:,:]
    SST_temp_re = np.squeeze(SST_temp.reshape(1,-1))
    
    Lon_clr_ = Lon_clr.copy()
    
    Lon_clr_[Lon_clr_<0] = Lon_clr_[Lon_clr_<0].copy() + 360
    # Create the interpolator
    interp_SST = NearestNDInterpolator(list(zip(lats_re0,lons_re0)),SST_temp_re)
    # nearest-neighbor interpolation
    SST_col = interp_SST(np.squeeze(Lat_clr),np.squeeze(Lon_clr_))
    SST_col = SST_col[np.newaxis, :].T
# get data
    return SST_col

# ---- Notebook cell 9: top-level definitions/configuration ----
file_name = path_SSF+aa_SSF[0]
MERRA2_head = 'MERRA2_400.inst3_2d_gas_Nx.'
fname_AOD_0 = path_MERRA2_AOD + MERRA2_head + file_name[-18:-10] + '.nc4'
ds0 = xr.open_dataset(fname_AOD_0)
lat_vec = ds0["lat"].data
lon_vec = ds0["lon"].data
lons, lats = np.meshgrid(lon_vec, lat_vec)
lons_re = np.squeeze(lons.reshape(1,-1))
lats_re = np.squeeze(lats.reshape(1,-1))
AOD_temp0 = ds0["AODANA"].data

if RUN_AS_SCRIPT:
    print(file_name,AOD_temp0.shape)
    print(lons.shape,lats.shape)

# ---- Notebook cell 10: top-level definitions/configuration ----
time = np.datetime64(file_name[-18:-14]) +  np.timedelta64(int(file_name[-14:-12])-1, 'M') + np.timedelta64(int(file_name[-12:-10]), 'D') + np.timedelta64(int(file_name[-10:-8]), 'h')

if RUN_AS_SCRIPT:
    print(file_name[-18:-10])
    time

# ---- Notebook cell 11: top-level definitions/configuration ----
def func_read_MERRA2_AOD(path_MERRA2,file_name,lats_temp,lons_temp,lats_re,lons_re):
    
    # AOD_clr = np.full((Lat_clr.shape[0],),np.nan)
    
    Lat_clr = lats_temp.copy()
    Lon_clr = lons_temp.copy()

    Lon_clr[Lon_clr>180] = Lon_clr[Lon_clr>180].copy() - 360

    # AOD_clr = np.full((Lat_clr.shape[0],),np.nan)
    if int(file_name[-18:-14]) < 2011:
        MERRA2_head = 'MERRA2_300.inst3_2d_gas_Nx.'
    else:
        MERRA2_head = 'MERRA2_400.inst3_2d_gas_Nx.'
    aa_MERRA2 = [txt for txt in os.listdir(path_MERRA2) if (txt.endswith('.nc4')) & (txt[-12:-4].endswith(file_name[-18:-10]))]
    fname_AOD_0 = path_MERRA2 + aa_MERRA2[0]
    time = np.datetime64(file_name[-18:-14]) +  np.timedelta64(int(file_name[-14:-12])-1, 'M') + np.timedelta64(int(file_name[-12:-10]), 'D') 
    ts = pd.to_datetime(str(time)) 
    time1 = ts.strftime('%Y%m%d')
    aa_MERRA2__ = [txt for txt in os.listdir(path_MERRA2) if (txt.endswith('.nc4')) & (txt[-12:-4].endswith(time1))]
    fname_AOD_1 = path_MERRA2 + aa_MERRA2__[0] # the next day
    
    HH_SSF = int(file_name[-10:-8])
    hh_SSF = HH_SSF/3.0
    
    if hh_SSF<=7:
        ds0 = xr.open_dataset(fname_AOD_0)
        AOD_temp0 = ds0["AODANA"].data
        ind_00 = int(np.floor(hh_SSF))
        ind_01 = int(np.ceil(hh_SSF))
        
        
        if ind_00 == ind_01:
            weight_00 = 1
            weight_01 = 0
        else:
            weight_00 = (ind_01 - hh_SSF)/(ind_01 - ind_00)
            weight_01 = (hh_SSF - ind_00)/(ind_01 - ind_00)

        AOD_inter = np.squeeze(AOD_temp0[ind_00,:,:])*weight_00 + np.squeeze(AOD_temp0[ind_01,:,:])*weight_01
        AOD_MODIS_re = np.squeeze(AOD_inter.reshape(1,-1))
        interp_AOD = NearestNDInterpolator(list(zip(lats_re,lons_re)),AOD_MODIS_re)
        AOD_col = interp_AOD(np.squeeze(Lat_clr),np.squeeze(Lon_clr))
        AOD_clr = AOD_col[np.newaxis, :].T
        del ds0

    else:
        ds0 = xr.open_dataset(fname_AOD_0)
        ds1 = xr.open_dataset(fname_AOD_1)
        AOD_temp0 = ds0["AODANA"].data
        AOD_temp1 = ds1["AODANA"].data
        ind_00 = 7
        ind_01 = 0
        weight_00 = (8 - hh_SSF)/(8 - 7)
        weight_01 = (hh_SSF - 7)/(8 - 7) 
        AOD_inter = np.squeeze(AOD_temp0[ind_00,:,:])*weight_00 + np.squeeze(AOD_temp1[ind_01,:,:])*weight_01
        AOD_MODIS_re = np.squeeze(AOD_inter.reshape(1,-1))
        interp_AOD = NearestNDInterpolator(list(zip(lats_re,lons_re)),AOD_MODIS_re)
        AOD_col = interp_AOD(np.squeeze(Lat_clr),np.squeeze(Lon_clr))
        AOD_clr = AOD_col[np.newaxis, :].T
        del ds0, ds1
        
# get data
    return AOD_clr

# ---- Notebook cell 12: top-level definitions/configuration ----
def time_spllit(date_str):
    # Parse the date string into a datetime object
    date_ = datetime.datetime.strptime(date_str, "%Y%m%d%H")

    # Extract the day-of-year value and format it as "DDD"
    year_str = date_.strftime("%Y")
    day_number_str = date_.strftime("%j")
    date_str = date_.strftime("%m%d")
    hour_str = date_.strftime('%H')
    return year_str, day_number_str, date_str, hour_str

# ---- Notebook cell 13: top-level definitions/configuration ----
# No top-level definitions extracted from this cell.

# ---- Notebook cell 14: top-level definitions/configuration ----
def all_data_stack(SSF_name):
    save_name = 'CERES_SST_AOD_' + SSF_name[-18:-8] + '.parquet'
    SSF_year, SSF_day, SSF_date ,SSF_hour = time_spllit(SSF_name[-18:-8])
    df_SSF = pd.read_parquet(path_SSF+SSF_name)
    Lat_SSF = df_SSF['Lat_SSF'].to_numpy().astype(float)
    Lon_SSF = df_SSF['Lon_SSF'].to_numpy().astype(float)

    # lon_match = df_SSF['Lon_SSF'].to_numpy()
    # lat_match = df_SSF['Lat_SSF'].to_numpy()

    # lon_min = np.floor(np.nanmin(lon_match))
    # lon_max = np.ceil(np.nanmax(lon_match))

    # lon_0 = (lon_min+lon_max)/2

    # lat_min = np.floor(np.nanmin(lat_match))
    # lat_max = np.ceil(np.nanmax(lat_match))
    # lats = np.linspace(lat_min+0.25, lat_max-0.25, 4*int(lat_max-lat_min))
    # lons = np.linspace(lon_min+0.25, lon_max-0.25, 4*int(lon_max-lon_min))
    # x, y = np.meshgrid(np.linspace(lon_min, lon_max, 4*int(lon_max-lon_min+1)), np.linspace(lat_min, lat_max, 4*int(lat_max-lat_min+1)))
    # z = func_get_annual_var(df_SSF,'TOA_SSF', lat_max, lat_min, lon_max, lon_min)
    # # SST = func_get_annual_var(df_SSF,'SST', lat_max, lat_min, lon_max, lon_min)
    # # AOD = func_get_annual_var(df_SSF,'AOD', lat_max, lat_min, lon_max, lon_min)
    # # draw_plt(x, y ,SST, 'SST', 'CERES 0.25degree 2003.01-07-03 clear')
    # # draw_plt(x, y ,AOD, 'AOD', 'CERES 0.25degree 2003.01-07-03 clear')



    if len(Lon_SSF)<2:
        return 0
    SST_col = func_colocate_SST(SST_year,lat_SST,lon_SST,SSF_name,Lat_SSF,Lon_SSF)
    AOD_clr = func_read_MERRA2_AOD(path_MERRA2_AOD,SSF_name,Lat_SSF,Lon_SSF,lats_re,lons_re)
    df_SSF['SST'] = SST_col
    df_SSF['AOD'] = AOD_clr
    day = np.full(AOD_clr.shape, int(SSF_day))
    hour = np.full(AOD_clr.shape, int(SSF_hour))
    df_SSF['DayOfYear'] = day
    df_SSF['Hour'] = hour
    df_SSF = df_SSF.dropna(subset=['Solar_SSF'])
    # z = func_get_annual_var(df_SSF,'TOA_SSF', lat_max, lat_min, lon_max, lon_min)
    # # SST = func_get_annual_var(df_SSF,'SST', lat_max, lat_min, lon_max, lon_min)
    # # AOD = func_get_annual_var(df_SSF,'AOD', lat_max, lat_min, lon_max, lon_min)
    # # draw_plt(x, y ,SST, 'SST', 'CERES 0.25degree 2003.01-07-03 clear')
    # # draw_plt(x, y ,AOD, 'AOD', 'CERES 0.25degree 2003.01-07-03 clear')

    
    df_SSF.to_parquet(path_save+save_name)
    del df_SSF, SST_col, AOD_clr
    return 0

# ---- Notebook cell 15: top-level definitions/configuration ----
year = 2021
aa_SSF = [txt for txt in os.listdir(path_SSF) if txt.endswith('.parquet')& (txt[-18:-14] == str(year))]
aa_SST = [txt for txt in os.listdir(path_SST) if txt.endswith('.nc')& (txt[-7:-3] == str(year))]
ds_SST = xr.open_dataset(path_SST+aa_SST[0])
SST_year = ds_SST["sst"].data
SST_year[(SST_year<-1.8) | (SST_year>35.8)] = np.nan
lat_SST = ds_SST["lat"].data #[-89.875       89.875]
lon_SST = ds_SST["lon"].data # [0.125       359.875]

if RUN_AS_SCRIPT:
    all_data_stack(aa_SSF[0])

# ---- Notebook cell 16: top-level definitions/configuration ----
aa_SSF = [txt for txt in os.listdir(path_save) if txt.endswith('.parquet')]

if RUN_AS_SCRIPT:
    len(aa_SSF)

# ---- Notebook cell 17: top-level definitions/configuration ----
SST_head = r'sst.day.mean.'

if RUN_AS_SCRIPT:
    for year in (range(2021, 2022)):
        aa_SSF = [txt for txt in os.listdir(path_SSF) if txt.endswith('.parquet')& (txt[-18:-14] == str(year))]
        fname_SST = SST_head + str(year) + '.nc'
        ds_SST = xr.open_dataset(path_SST+fname_SST)
        SST_year = ds_SST["sst"].data
        SST_year[(SST_year<-1.8) | (SST_year>35.8)] = np.nan 

        lat_SST = ds_SST["lat"].data #[-89.875       89.875]
        lon_SST = ds_SST["lon"].data # [0.125       359.875]
        print(year,':')
        pool = multiprocessing.Pool(processes=128)
        out = pool.map(all_data_stack, aa_SSF)
        pool.close()
        pool.join()

# ---- Notebook cell 18: top-level definitions/configuration ----
def func_ERA5_intorpolate(SSF_name):
    import gc

    variables = ['t', 'q', 'o3', 'r']
    ds_ERA5_upper = None
    ds_ERA5_below = None
    ds_ERA5_profile = None
    ds_interpolated = None

    SSF_year, SSF_month, SSF_day, SSF_hour = SSF_name[-14:-10], SSF_name[-10:-8], SSF_name[-8:-6], SSF_name[-6:-4]
    ERA5_pressure_header = 'ERA5_pressure_levels_'
    ERA5_upper_name = ERA5_pressure_header + SSF_year + '_' + SSF_month + '_' + SSF_day + '_' + SSF_hour + '.nc'
    ERA5_below_name = ERA5_pressure_header + SSF_year + '_' + SSF_month + '_' + SSF_day + '.nc'
    output_path = path_save_ERA5 + ERA5_upper_name

    if os.path.exists(output_path):
        return 'Skipped'

    try:
        ds_ERA5_upper = xr.open_dataset(
            path_ERA5_upper + ERA5_upper_name,
            cache=False
        )[variables]
        ds_ERA5_below = xr.open_dataset(
            path_ERA5_below + ERA5_below_name,
            cache=False
        )[variables]
    except FileNotFoundError:
        return f'Missing: {ERA5_upper_name} or {ERA5_below_name}'

    try:
        ds_ERA5_upper = ds_ERA5_upper.assign_coords(
            longitude=((ds_ERA5_upper.longitude + 180) % 360 - 180)
        ).sortby('longitude')
        if 'valid_time' in ds_ERA5_upper.coords:
            ds_ERA5_upper = ds_ERA5_upper.rename({'valid_time': 'time'})

        ds_ERA5_below = ds_ERA5_below.sel(time=ds_ERA5_upper.time.values)
        if 'level' in ds_ERA5_below.dims:
            ds_ERA5_below = ds_ERA5_below.rename({'level': 'pressure_level'})
        ds_ERA5_below = ds_ERA5_below.sortby('pressure_level')

        ds_ERA5_profile = xr.concat([ds_ERA5_below, ds_ERA5_upper], dim='pressure_level')
        ds_ERA5_profile = ds_ERA5_profile.sortby('pressure_level', ascending=False)

        df_SSF = pd.read_csv(path_SSF + SSF_name, usecols=['Lon_SSF', 'Lat_SSF'])
        if len(df_SSF) < 2:
            return 'Skipped'

        ssf_lons = df_SSF['Lon_SSF'].to_numpy(dtype=np.float32, copy=False)
        ssf_lats = df_SSF['Lat_SSF'].to_numpy(dtype=np.float32, copy=False)
        lon_grid = ds_MERRA2_aerosol['lon'].values
        lat_grid = ds_MERRA2_aerosol['lat'].values
        if np.nanmin(lon_grid) >= 0:
            ssf_lons = np.where(ssf_lons < 0, ssf_lons + 360, ssf_lons)
        target_points = np.column_stack((ssf_lats, ssf_lons))
        pressure_levels = ds_ERA5_profile.pressure_level.values

        interpolated_data = {}
        for var in variables:
            interp_array = np.empty((len(ssf_lons), len(pressure_levels)), dtype=np.float32)
            var_attrs = ds_ERA5_profile[var].attrs.copy()

            for i, level in enumerate(pressure_levels):
                single_level = ds_ERA5_profile[var].sel(pressure_level=level)
                interp_values = single_level.interp(
                    longitude=lon_points,
                    latitude=lat_points,
                    method='linear',
                    kwargs={'fill_value': None}
                ).fillna(
                    single_level.interp(
                        longitude=lon_points,
                        latitude=lat_points,
                        method='nearest'
                    )
                ).squeeze().values
                interp_array[:, i] = np.asarray(interp_values, dtype=np.float32)

            interpolated_data[var] = (['point', 'pressure_level'], interp_array, var_attrs)

        ds_interpolated = xr.Dataset(
            interpolated_data,
            coords={
                'point': np.arange(len(ssf_lons)),
                'pressure_level': pressure_levels,
                'longitude': ('point', ssf_lons),
                'latitude': ('point', ssf_lats)
            },
            attrs=ds_ERA5_profile.attrs
        )

        encoding = {var: {'zlib': True, 'complevel': 1} for var in variables}
        ds_interpolated.to_netcdf(output_path, mode='w', format='NETCDF4', encoding=encoding)
        return 'OK'
    except Exception as e:
        return f'Error: {SSF_name} - {e}'
    finally:
        for ds in (ds_ERA5_upper, ds_ERA5_below, ds_ERA5_profile, ds_interpolated):
            if ds is not None:
                try:
                    ds.close()
                except Exception:
                    pass
        gc.collect()

# ---- Notebook cell 19: top-level definitions/configuration ----
import dask

if RUN_AS_SCRIPT:
    dask.config.set(scheduler='single-threaded')

# ---- Notebook cell 20: top-level definitions/configuration ----
pending_aa_SSF = []
era5_workers = min(12, max(4, multiprocessing.cpu_count() // 8))
status_counts = {'OK': 0, 'Skipped': 0, 'Missing': 0, 'Error': 0}

if RUN_AS_SCRIPT:
    for ssf_name in aa_SSF:
        ssf_year, ssf_month, ssf_day, ssf_hour = ssf_name[-14:-10], ssf_name[-10:-8], ssf_name[-8:-6], ssf_name[-6:-4]
        era5_output_name = f'ERA5_pressure_levels_{ssf_year}_{ssf_month}_{ssf_day}_{ssf_hour}.nc'
        if not os.path.exists(path_save_ERA5 + era5_output_name):
            pending_aa_SSF.append(ssf_name)
    print(f'Number of pending ERA5 files: {len(pending_aa_SSF)} / {len(aa_SSF)}')
    print(f'Using {era5_workers} worker processes, maxtasksperchild=1')
    with multiprocessing.Pool(processes=era5_workers, maxtasksperchild=1) as pool:
        with tqdm(total=len(pending_aa_SSF)) as pbar:
            for result in pool.imap_unordered(func_ERA5_intorpolate, pending_aa_SSF, chunksize=1):
                if result is None:
                    status = 'Skipped'
                elif result.startswith('Error:'):
                    status = 'Error'
                    print(result)
                elif result.startswith('Missing:'):
                    status = 'Missing'
                else:
                    status = result
                status_counts[status] += 1
                pbar.update()
                pbar.set_postfix(status_counts)
    status_counts

# ---- Notebook cell 21: top-level definitions/configuration ----
def func_MERRA2_aerosol_interpolate(SSF_name):
    import gc

    ds_MERRA2_aerosol = None
    ds_interpolated = None

    try:
        SSF_year, SSF_month, SSF_day, SSF_hour = SSF_name[-18:-14], SSF_name[-14:-12], SSF_name[-12:-10], SSF_name[-10:-8]
        MERRA_name_head = 'MERRA2_400.inst3_3d_aer_Nv.'
        potential_filenames = [
            f'MERRA2_400.inst3_3d_aer_Nv.{SSF_year}{SSF_month}{SSF_day}.nc4',
            f'MERRA2_401.inst3_3d_aer_Nv.{SSF_year}{SSF_month}{SSF_day}.nc4'
        ]

        merra2_path = None
        for fname in potential_filenames:
            path_to_check = os.path.join(path_MERRA2_aerosol, fname)
            if os.path.exists(path_to_check):
                merra2_path = path_to_check
                break

        if not merra2_path:
            return f"Skipped (file not found): for date {SSF_year}{SSF_month}{SSF_day}"

        output_path = path_save_MERRA2 + MERRA_name_head + SSF_year + SSF_month + SSF_day + SSF_hour + '.nc4'
        if os.path.exists(output_path):
            return 'Skipped'

        hour_idx = int(SSF_hour)
        ds_MERRA2_aerosol = xr.open_dataset(
            merra2_path,
            cache=False,
            decode_times=False
        )
        ds_MERRA2_aerosol = ds_MERRA2_aerosol.isel(time=hour_idx)

        df_SSF = pd.read_parquet(path_SSF + SSF_name, columns=['Lon_SSF', 'Lat_SSF'])
        if len(df_SSF) < 2:
            return 'Skipped'

        ssf_lons = df_SSF['Lon_SSF'].to_numpy(dtype=np.float32, copy=False)
        ssf_lats = df_SSF['Lat_SSF'].to_numpy(dtype=np.float32, copy=False)
        lon_grid = ds_MERRA2_aerosol['lon'].values.astype(np.float64, copy=False)
        lat_grid = ds_MERRA2_aerosol['lat'].values.astype(np.float64, copy=False)
        if np.nanmin(lon_grid) >= 0:
            ssf_lons = np.where(ssf_lons < 0, ssf_lons + 360, ssf_lons)

        def nearest_index(grid, points):
            idx = np.searchsorted(grid, points)
            idx = np.clip(idx, 1, len(grid) - 1)
            left = idx - 1
            right = idx
            choose_right = np.abs(grid[right] - points) < np.abs(points - grid[left])
            return np.where(choose_right, right, left)

        lat_nearest_idx = nearest_index(lat_grid, ssf_lats)
        lon_nearest_idx = nearest_index(lon_grid, ssf_lons)
        lat_upper_idx = np.searchsorted(lat_grid, ssf_lats, side='right')
        lon_upper_idx = np.searchsorted(lon_grid, ssf_lons, side='right')
        lat_upper_idx = np.clip(lat_upper_idx, 1, len(lat_grid) - 1)
        lon_upper_idx = np.clip(lon_upper_idx, 1, len(lon_grid) - 1)
        lat_lower_idx = lat_upper_idx - 1
        lon_lower_idx = lon_upper_idx - 1
        lat0 = lat_grid[lat_lower_idx]
        lat1 = lat_grid[lat_upper_idx]
        lon0 = lon_grid[lon_lower_idx]
        lon1 = lon_grid[lon_upper_idx]
        lat_span = np.where(lat1 != lat0, lat1 - lat0, 1.0)
        lon_span = np.where(lon1 != lon0, lon1 - lon0, 1.0)
        lat_weight = (ssf_lats - lat0) / lat_span
        lon_weight = (ssf_lons - lon0) / lon_span
        inside_mask = (
            (ssf_lats >= lat_grid[0]) & (ssf_lats <= lat_grid[-1]) &
            (ssf_lons >= lon_grid[0]) & (ssf_lons <= lon_grid[-1])
        )

        interpolated_data = {}
        variables = ['BCPHILIC', 'BCPHOBIC', 'DU001', 'DU002', 'DU003', 'DU004', 'DU005']
        for var in variables:
            interp_array = np.empty((len(ssf_lons), len(ds_MERRA2_aerosol.lev)), dtype=np.float32)
            var_attrs = ds_MERRA2_aerosol[var].attrs.copy()

            for i, level in enumerate(ds_MERRA2_aerosol.lev.values):
                single_level = ds_MERRA2_aerosol[var].sel(lev=level).values.astype(np.float64, copy=False)
                v00 = single_level[lat_lower_idx, lon_lower_idx]
                v01 = single_level[lat_lower_idx, lon_upper_idx]
                v10 = single_level[lat_upper_idx, lon_lower_idx]
                v11 = single_level[lat_upper_idx, lon_upper_idx]
                interp_values = (
                    (1 - lat_weight) * (1 - lon_weight) * v00 +
                    (1 - lat_weight) * lon_weight * v01 +
                    lat_weight * (1 - lon_weight) * v10 +
                    lat_weight * lon_weight * v11
                )
                nearest_values = single_level[lat_nearest_idx, lon_nearest_idx]
                fallback_mask = (~inside_mask) | np.isnan(interp_values)
                if np.any(fallback_mask):
                    interp_values[fallback_mask] = nearest_values[fallback_mask]
                interp_array[:, i] = np.asarray(interp_values, dtype=np.float32)

            interpolated_data[var] = (['point', 'lev'], interp_array, var_attrs)

        ds_interpolated = xr.Dataset(
            interpolated_data,
            coords={
                'point': np.arange(len(ssf_lons)),
                'lev': ds_MERRA2_aerosol.lev.values,
                'longitude': ('point', ssf_lons),
                'latitude': ('point', ssf_lats)
            },
            attrs=ds_MERRA2_aerosol.attrs
        )

        ds_interpolated.to_netcdf(output_path, mode='w', format='NETCDF4')
        return 'OK'
    except Exception as e:
        return f'Error: {SSF_name} - {e}'
    finally:
        for ds in (ds_MERRA2_aerosol, ds_interpolated):
            if ds is not None:
                try:
                    ds.close()
                except Exception:
                    pass
        gc.collect()

# ---- Notebook cell 22: top-level definitions/configuration ----
pool = multiprocessing.Pool(processes=32)

if RUN_AS_SCRIPT:
    with tqdm(total=len(aa_SSF)) as pbar:
        for result in pool.imap_unordered(func_MERRA2_aerosol_interpolate, aa_SSF):
            if result and ("Error" in result or "Skipped" in result):
                pass
            pbar.update()
    pool.close()
    pool.join()

# ---- Notebook cell 24: top-level definitions/configuration ----
# No top-level definitions extracted from this cell.

# ---- Notebook cell 25: top-level definitions/configuration ----
# No top-level definitions extracted from this cell.

# ---- Notebook cell 26: top-level definitions/configuration ----
# No top-level definitions extracted from this cell.

# ---- Notebook cell 27: top-level definitions/configuration ----
path_ERA5_plevel2021 = r'/work10/share/ERA5/pressure_levels/upper_500hPa/hourly/plevel2021/'
path_save_ERA5_plevel2021 = r'/work10/boyang/LW_Clear_Sky_ML_Program/train_data/ERA5/hour/2021/'
def check_era5_plevel2021_completeness(era5_daily_root=path_ERA5_plevel2021):
    era5_files = sorted([
        txt for txt in os.listdir(era5_daily_root)
        if txt.startswith('Era5_plevel.') and txt.endswith('.nc')
    ])
    available_days = {txt.split('.')[1] for txt in era5_files}

    start_day = pd.Timestamp('2021-01-01')
    end_day = pd.Timestamp('2021-12-31')
    expected_days = {
        ts.strftime('%Y%m%d')
        for ts in pd.date_range(start_day, end_day, freq='D')
    }
    missing_days = sorted(expected_days - available_days)

    summary = {
        'file_count': len(era5_files),
        'expected_days': len(expected_days),
        'missing_days': missing_days,
        'first_file': era5_files[0] if era5_files else None,
        'last_file': era5_files[-1] if era5_files else None,
    }
    print(summary)
    return summary
plevel2021_summary = check_era5_plevel2021_completeness()

if RUN_AS_SCRIPT:
    create_save_dir(path_save_ERA5_plevel2021)

# ---- Notebook cell 28: top-level definitions/configuration ----
def func_ERA5_intorpolate_plevel2021(SSF_name):
    import gc

    variables = ['q', 't', 'o3', 'r']
    ds_ERA5_daily = None
    ds_ERA5_hour = None
    ds_interpolated = None

    ssf_time_key = os.path.splitext(SSF_name)[0][-10:]
    SSF_year, SSF_month, SSF_day, SSF_hour = ssf_time_key[:4], ssf_time_key[4:6], ssf_time_key[6:8], ssf_time_key[8:10]
    era5_day_key = f'{SSF_year}{SSF_month}{SSF_day}'
    era5_daily_name = f'Era5_plevel.{era5_day_key}.nc'
    output_name = f'ERA5_plevel2021_{SSF_year}_{SSF_month}_{SSF_day}_{SSF_hour}.nc'
    output_path = path_save_ERA5_plevel2021 + output_name

    if os.path.exists(output_path):
        return 'Skipped'

    era5_daily_path = path_ERA5_plevel2021 + era5_daily_name
    if not os.path.exists(era5_daily_path):
        return f'Missing: {era5_daily_name}'

    try:
        ds_ERA5_daily = xr.open_dataset(era5_daily_path, cache=False)[variables]
        ds_ERA5_daily = ds_ERA5_daily.assign_coords(
            longitude=((ds_ERA5_daily.longitude + 180) % 360 - 180)
        ).sortby('longitude')
        ds_ERA5_daily = ds_ERA5_daily.sortby('latitude')
        if 'level' in ds_ERA5_daily.dims:
            ds_ERA5_daily = ds_ERA5_daily.rename({'level': 'pressure_level'})

        target_time = pd.Timestamp(f'{SSF_year}-{SSF_month}-{SSF_day} {SSF_hour}:00:00')
        ds_ERA5_hour = ds_ERA5_daily.sel(time=target_time)

        df_SSF = pd.read_parquet(path_SSF + SSF_name, columns=['Lon_SSF', 'Lat_SSF'])
        if len(df_SSF) < 2:
            return 'Skipped'

        ssf_lons = df_SSF['Lon_SSF'].to_numpy(dtype=np.float32, copy=False)
        ssf_lats = df_SSF['Lat_SSF'].to_numpy(dtype=np.float32, copy=False)
        lon_points = xr.DataArray(ssf_lons, dims='point')
        lat_points = xr.DataArray(ssf_lats, dims='point')
        pressure_levels = ds_ERA5_hour.pressure_level.values

        interpolated_data = {}
        for var in variables:
            interp_array = np.empty((len(ssf_lons), len(pressure_levels)), dtype=np.float32)
            var_attrs = ds_ERA5_hour[var].attrs.copy()

            for i, level in enumerate(pressure_levels):
                single_level = ds_ERA5_hour[var].sel(pressure_level=level)
                interp_values = single_level.interp(
                    longitude=lon_points,
                    latitude=lat_points,
                    method='linear',
                    kwargs={'fill_value': None}
                ).fillna(
                    single_level.interp(
                        longitude=lon_points,
                        latitude=lat_points,
                        method='nearest'
                    )
                ).values
                interp_array[:, i] = np.asarray(interp_values, dtype=np.float32)

            interpolated_data[var] = (['point', 'pressure_level'], interp_array, var_attrs)

        ds_interpolated = xr.Dataset(
            interpolated_data,
            coords={
                'point': np.arange(len(ssf_lons)),
                'pressure_level': pressure_levels,
                'longitude': ('point', ssf_lons),
                'latitude': ('point', ssf_lats)
            },
            attrs=ds_ERA5_hour.attrs
        )

        encoding = {var: {'zlib': True, 'complevel': 1} for var in variables}
        ds_interpolated.to_netcdf(output_path, mode='w', format='NETCDF4', encoding=encoding)
        return 'OK'
    except KeyError as e:
        return f'Error: {SSF_name} - missing variable or coordinate {e}'
    except Exception as e:
        return f'Error: {SSF_name} - {e}'
    finally:
        for ds in (ds_ERA5_daily, ds_ERA5_hour, ds_interpolated):
            if ds is not None:
                try:
                    ds.close()
                except Exception:
                    pass
        gc.collect()

# ---- Notebook cell 29: top-level definitions/configuration ----
def build_pending_era5_plevel2021_tasks(ssf_names):
    pending = []
    missing_daily = {}

    for ssf_name in ssf_names:
        ssf_time_key = os.path.splitext(ssf_name)[0][-10:]
        ssf_year, ssf_month, ssf_day, ssf_hour = ssf_time_key[:4], ssf_time_key[4:6], ssf_time_key[6:8], ssf_time_key[8:10]
        era5_day_key = f'{ssf_year}{ssf_month}{ssf_day}'
        era5_daily_name = f'Era5_plevel.{era5_day_key}.nc'
        output_name = f'ERA5_plevel2021_{ssf_year}_{ssf_month}_{ssf_day}_{ssf_hour}.nc'

        if not os.path.exists(path_ERA5_plevel2021 + era5_daily_name):
            missing_daily[era5_day_key] = missing_daily.get(era5_day_key, 0) + 1
            continue
        if os.path.exists(path_save_ERA5_plevel2021 + output_name):
            continue
        pending.append(ssf_name)

    print(f'Number of pending 2021 plevel SSF files: {len(pending)}')
    print(f'Number of missing ERA5 daily files: {len(missing_daily)}')
    if missing_daily:
        print('Missing examples:', sorted(missing_daily.items())[:5])
    return pending, missing_daily
year = 2021
path_SSF = r'/work10/boyang/LW_Clear_Sky_ML_Program/train_data/CERES_SSF_SW_AND_LW/water/{}/'.format(year)
aa_SSF = sorted([txt for txt in os.listdir(path_SSF) if txt.endswith('.parquet')])
pending_aa_SSF_2021, missing_daily_2021 = build_pending_era5_plevel2021_tasks(aa_SSF)

# ---- Notebook cell 30: top-level definitions/configuration ----
from collections import Counter, defaultdict
def summarize_era5_plevel2021_results(results, label='ERA5 plevel2021', max_examples=10):
    status_counter = Counter()
    normalized_results = []

    for item in results:
        if isinstance(item, tuple) and len(item) == 2:
            ssf_name, result = item
        else:
            ssf_name, result = None, item

        normalized_results.append((ssf_name, result))

        if result == 'OK':
            status_counter['OK'] += 1
        elif result == 'Skipped':
            status_counter['Skipped'] += 1
        elif isinstance(result, str) and result.startswith('Missing:'):
            status_counter['Missing'] += 1
        else:
            status_counter['Error'] += 1

    print(f'{label} summary:', dict(status_counter))
    failed = [item for item in normalized_results if item[1] != 'OK']
    if failed:
        print('Non-OK examples:')
        for item in failed[:max_examples]:
            print(item)
    return status_counter, normalized_results
def interpolate_era5_hour_to_points(ds_ERA5_hour, ssf_lons, ssf_lats, variables):
    lon_points = xr.DataArray(ssf_lons, dims='point')
    lat_points = xr.DataArray(ssf_lats, dims='point')
    pressure_levels = ds_ERA5_hour.pressure_level.values
    interpolated_data = {}

    for var in variables:
        interp_array = np.empty((len(ssf_lons), len(pressure_levels)), dtype=np.float32)
        var_attrs = ds_ERA5_hour[var].attrs.copy()

        for i, level in enumerate(pressure_levels):
            single_level = ds_ERA5_hour[var].sel(pressure_level=level)
            interp_values = single_level.interp(
                longitude=lon_points,
                latitude=lat_points,
                method='linear',
                kwargs={'fill_value': None}
            ).fillna(
                single_level.interp(
                    longitude=lon_points,
                    latitude=lat_points,
                    method='nearest'
                )
            ).values
            interp_array[:, i] = np.asarray(interp_values, dtype=np.float32)

        interpolated_data[var] = (['point', 'pressure_level'], interp_array, var_attrs)

    return xr.Dataset(
        interpolated_data,
        coords={
            'point': np.arange(len(ssf_lons)),
            'pressure_level': pressure_levels,
            'longitude': ('point', ssf_lons),
            'latitude': ('point', ssf_lats)
        },
        attrs=ds_ERA5_hour.attrs
    )
def func_ERA5_intorpolate_plevel2021_group(day_and_ssf_names):
    import gc

    era5_day_key, ssf_names = day_and_ssf_names
    variables = ['q', 't', 'o3', 'r']
    results = []
    ds_ERA5_daily = None

    era5_daily_name = f'Era5_plevel.{era5_day_key}.nc'
    era5_daily_path = path_ERA5_plevel2021 + era5_daily_name
    if not os.path.exists(era5_daily_path):
        return [(ssf_name, f'Missing: {era5_daily_name}') for ssf_name in ssf_names]

    try:
        ds_ERA5_daily = xr.open_dataset(era5_daily_path, cache=False)[variables]
        ds_ERA5_daily = ds_ERA5_daily.assign_coords(
            longitude=((ds_ERA5_daily.longitude + 180) % 360 - 180)
        ).sortby('longitude')
        ds_ERA5_daily = ds_ERA5_daily.sortby('latitude')
        if 'level' in ds_ERA5_daily.dims:
            ds_ERA5_daily = ds_ERA5_daily.rename({'level': 'pressure_level'})

        for ssf_name in ssf_names:
            ds_ERA5_hour = None
            ds_interpolated = None
            try:
                ssf_time_key = os.path.splitext(ssf_name)[0][-10:]
                SSF_year, SSF_month, SSF_day, SSF_hour = ssf_time_key[:4], ssf_time_key[4:6], ssf_time_key[6:8], ssf_time_key[8:10]
                output_name = f'ERA5_plevel2021_{SSF_year}_{SSF_month}_{SSF_day}_{SSF_hour}.nc'
                output_path = path_save_ERA5_plevel2021 + output_name

                if os.path.exists(output_path):
                    results.append((ssf_name, 'Skipped'))
                    continue

                target_time = pd.Timestamp(f'{SSF_year}-{SSF_month}-{SSF_day} {SSF_hour}:00:00')
                ds_ERA5_hour = ds_ERA5_daily.sel(time=target_time)

                df_SSF = pd.read_parquet(path_SSF + ssf_name, columns=['Lon_SSF', 'Lat_SSF'])
                if len(df_SSF) < 2:
                    results.append((ssf_name, 'Skipped'))
                    continue

                ssf_lons = df_SSF['Lon_SSF'].to_numpy(dtype=np.float32, copy=False)
                ssf_lats = df_SSF['Lat_SSF'].to_numpy(dtype=np.float32, copy=False)
                ds_interpolated = interpolate_era5_hour_to_points(ds_ERA5_hour, ssf_lons, ssf_lats, variables)

                encoding = {var: {'zlib': True, 'complevel': 1} for var in variables}
                ds_interpolated.to_netcdf(output_path, mode='w', format='NETCDF4', encoding=encoding)
                results.append((ssf_name, 'OK'))
            except KeyError as e:
                results.append((ssf_name, f'Error: {ssf_name} - missing variable or coordinate {e}'))
            except Exception as e:
                results.append((ssf_name, f'Error: {ssf_name} - {e}'))
            finally:
                for ds in (ds_ERA5_hour, ds_interpolated):
                    if ds is not None:
                        try:
                            ds.close()
                        except Exception:
                            pass

        return results
    finally:
        if ds_ERA5_daily is not None:
            try:
                ds_ERA5_daily.close()
            except Exception:
                pass
        gc.collect()
def build_pending_era5_plevel2021_day_groups(ssf_names):
    grouped = defaultdict(list)
    missing_daily = {}

    for ssf_name in ssf_names:
        ssf_time_key = os.path.splitext(ssf_name)[0][-10:]
        ssf_year, ssf_month, ssf_day, ssf_hour = ssf_time_key[:4], ssf_time_key[4:6], ssf_time_key[6:8], ssf_time_key[8:10]
        era5_day_key = f'{ssf_year}{ssf_month}{ssf_day}'
        era5_daily_name = f'Era5_plevel.{era5_day_key}.nc'
        output_name = f'ERA5_plevel2021_{ssf_year}_{ssf_month}_{ssf_day}_{ssf_hour}.nc'

        if not os.path.exists(path_ERA5_plevel2021 + era5_daily_name):
            missing_daily[era5_day_key] = missing_daily.get(era5_day_key, 0) + 1
            continue
        if os.path.exists(path_save_ERA5_plevel2021 + output_name):
            continue
        grouped[era5_day_key].append(ssf_name)

    grouped_items = sorted(grouped.items())
    print(f'Number of pending day groups: {len(grouped_items)}')
    print(f'Number of pending SSF files after grouping by day: {sum(len(v) for _, v in grouped_items)}')
    if grouped_items:
        print('Grouping examples:', [(day, len(names)) for day, names in grouped_items[:5]])
    return grouped_items, missing_daily

# ---- Notebook cell 31: top-level definitions/configuration ----
process_workers_era5_plevel2021 = min(64, max(1, os.cpu_count() or 1))
process_chunksize_era5_plevel2021 = 4
tasks_era5_plevel2021_process = pending_aa_SSF_2021
results_era5_plevel2021_process = []

if RUN_AS_SCRIPT:
    if not tasks_era5_plevel2021_process:
        print('No pending 2021 ERA5 plevel interpolation tasks.')
    else:
        ctx = multiprocessing.get_context('fork')
        with ctx.Pool(processes=process_workers_era5_plevel2021) as pool:
            for ssf_name, result in tqdm(
                zip(
                    tasks_era5_plevel2021_process,
                    pool.imap(func_ERA5_intorpolate_plevel2021, tasks_era5_plevel2021_process, chunksize=process_chunksize_era5_plevel2021)
                ),
                total=len(tasks_era5_plevel2021_process)
            ):
                results_era5_plevel2021_process.append((ssf_name, result))

        print('process_workers =', process_workers_era5_plevel2021)
        print('chunksize =', process_chunksize_era5_plevel2021)
        summary_era5_plevel2021_process, normalized_results_era5_plevel2021_process = summarize_era5_plevel2021_results(
            results_era5_plevel2021_process,
            label='Option 1 multiprocessing'
        )

# ---- Notebook cell 32: top-level definitions/configuration ----
# No top-level definitions extracted from this cell.


def main():
    """Notebook-export compatibility entrypoint."""
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
