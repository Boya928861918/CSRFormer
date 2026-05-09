#!/opt/conda/bin/python
"""
Source notebook: P2_stack_train_data_all.ipynb
Purpose: Stack matched variables into the training-table format used downstream.
Upstream inputs: Filtered CERES parquet files and matched auxiliary variables.
Downstream outputs: Merged training parquet/csv-style tables for model preparation.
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
path_SSF = r'/work13/boyang/LW_Clear_Sky_ML_Program/train_data/all/hour/'
path_all = r'/work11/boyang/clear-sky_ML_program/CERES_SSF_hour/CERES_SSF_all_hour/'
path_MERRA2 = r'/work9/caoyang/MERRA2_AOD_Daily/'
path_SST = r'/work9/caoyang/SST/'
path_save = r'/work13/boyang/LW_Clear_Sky_ML_Program/train_data/all/year/'
aa_SSF = [txt for txt in os.listdir(path_SSF) if txt.endswith('.csv')]

# ---- Notebook cell 3: top-level definitions/configuration ----
year_name = '0911'

if RUN_AS_SCRIPT:
    for year in (range(2003, 2018)):
        aa_SSF = [txt for txt in os.listdir(path_SSF) if txt.endswith('.csv')& (txt[-14:-10] == str(year))]
        year_name = year
        for data_name in tqdm(aa_SSF):
            df_SSF = pd.read_csv(path_SSF+data_name)
            col = df_SSF.columns
            if not os.path.exists(path_save+'CERES_SST_AOD_'+str(year_name)+'.csv'):
                df_ = pd.DataFrame(data=None, columns=col)
                df_.to_csv(path_save+'CERES_SST_AOD_'+str(year_name)+'.csv', mode='a', header=True)
            df_SSF.to_csv(path_save+'CERES_SST_AOD_'+str(year_name)+'.csv', mode='a', header=False)
        del df_SSF

# ---- Notebook cell 4: top-level definitions/configuration ----
# No top-level definitions extracted from this cell.

if RUN_AS_SCRIPT:
    len(aa_SSF_all)

# ---- Notebook cell 5: top-level definitions/configuration ----
df = pd.read_csv('/work11/boyang/clear-sky_ML_program/CERES_SSF_all_hour/CERES_SSF_Aqua-XTRK_2003010707.csv')

# ---- Notebook cell 6: top-level definitions/configuration ----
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

# ---- Notebook cell 7: top-level definitions/configuration ----
data_list = ['Lat_SSF', 'Lon_SSF', 'SZA_SSF','VZA_SSF','RZA_SSF','RH_Col','wind_U','wind_V','TOA_SSF','Solar_SSF','date', 'ocean_clr', 'Surface_type_index', 'Surface_type_percent']
df_test = df.copy()
df_test = df_test.dropna()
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
z = func_get_annual_var(df_test,'TOA_SSF', lat_max, lat_min, lon_max, lon_min)

# ---- Notebook cell 8: top-level definitions/configuration ----
# No top-level definitions extracted from this cell.

if RUN_AS_SCRIPT:
    draw_plt(x, y ,z, 'TOA_SSF frequency', 'CERES 0.25degree 2006-2008 clear ')

# ---- Notebook cell 9: top-level definitions/configuration ----
# No top-level definitions extracted from this cell.

if RUN_AS_SCRIPT:
    df


def main():
    """Notebook-export compatibility entrypoint."""
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
