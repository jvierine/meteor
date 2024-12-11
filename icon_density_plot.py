import h5py
import numpy as np
import matplotlib.pyplot as plt
from pymsis import msis
import matplotlib as mpl
import pandas
import matplotlib.dates as mdates
import netCDF4

mpl.rcParams['figure.figsize'] = [15.0, 12.0]
mpl.rcParams.update({'font.size': 18})

fp='/home/devin/Dropbox/uit_research_norway/meteor_studies/maarsy_neutral_density/density.nc'


nc_density = netCDF4.Dataset(fp)

model_density = nc_density['density'][...]
model_height = nc_density['height'][...]
model_time = nc_density['hours'][...]*60*60

model_time = model_time*np.timedelta64(1,"s")

start_time = np.datetime64(f"2018-03-01T00:00")

model_time = start_time+model_time

xx,yy = np.meshgrid(model_time,model_height)

xx = xx[10:50,:365*7*60*60]
yy = yy[10:50,:365*7*60*60]
model_density = model_density.T[10:50,:365*7*60*60]

median_model = np.zeros((365,40),dtype=np.float32)*np.nan

orig_model_diff = np.zeros((7,365,40),dtype=np.float32)*np.nan

print(model_time[1] - model_time[0])

for day_num in range(365):
    print(day_num)
    data_inx = np.asarray(np.where( \
    (((xx>(np.datetime64(f"2018-01-01T01:00")+np.timedelta64(24*60*60*(day_num-5),"s"))) & (xx<(np.datetime64(f"2018-01-01T01:00")+np.timedelta64(24*60*60*(day_num+5),"s")))) | \
    ((xx>(np.datetime64(f"2019-01-01T01:00")+np.timedelta64(24*60*60*(day_num-5),"s"))) & (xx<(np.datetime64(f"2019-01-01T01:00")+np.timedelta64(24*60*60*(day_num+5),"s")))) | \
    ((xx>(np.datetime64(f"2020-01-01T01:00")+np.timedelta64(24*60*60*(day_num-5),"s"))) & (xx<(np.datetime64(f"2020-01-01T01:00")+np.timedelta64(24*60*60*(day_num+5),"s")))) | \
    ((xx>(np.datetime64(f"2021-01-01T01:00")+np.timedelta64(24*60*60*(day_num-5),"s"))) & (xx<(np.datetime64(f"2021-01-01T01:00")+np.timedelta64(24*60*60*(day_num+5),"s")))) | \
    ((xx>(np.datetime64(f"2022-01-01T01:00")+np.timedelta64(24*60*60*(day_num-5),"s"))) & (xx<(np.datetime64(f"2022-01-01T01:00")+np.timedelta64(24*60*60*(day_num+5),"s")))) | \
    ((xx>(np.datetime64(f"2023-01-01T01:00")+np.timedelta64(24*60*60*(day_num-5),"s"))) & (xx<(np.datetime64(f"2023-01-01T01:00")+np.timedelta64(24*60*60*(day_num+5),"s")))) | \
    ((xx>(np.datetime64(f"2024-01-01T01:00")+np.timedelta64(24*60*60*(day_num-5),"s"))) & (xx<(np.datetime64(f"2024-01-01T01:00")+np.timedelta64(24*60*60*(day_num+5),"s"))))) ))
    
    median_model[day_num,:] = (np.nanmean(model_density[:,data_inx[1]],axis=1))
    
    for year_num in range(7):
        data_inx_orig = np.where((xx>(np.datetime64(f"20{18+year_num:2d}-01-01T01:00")+np.timedelta64(24*60*60*day_num,"s")-np.timedelta64(24*60*60,"s"))) & (xx<(np.datetime64(f"20{18+year_num:2d}-01-01T01:00")+np.timedelta64(24*60*60*(day_num+2),"s"))))
        
        #print(data_inx_orig)
        
        if len(data_inx_orig[1]) > 1:
            orig_model_diff[year_num,day_num,:] = 100*((np.nanmean(model_density[:,data_inx_orig[1]],axis=1)) - median_model[day_num,:])/median_model[day_num,:]
    
day_of_year = np.arange(366)
altitude = model_height[10:51]

xx_plot,yy_plot = np.meshgrid(day_of_year,altitude)

plt.pcolormesh(xx_plot,yy_plot/1E3,(median_model).T,shading='auto',vmin=-8,vmax=-4.5)
plt.title('UA-ICON Neutral Density - Mean Yearly Background')
plt.xlabel('Day of Year')
plt.ylabel('Altitude (m)')
plt.colorbar(label=r'Neutral Atmospheric Density (kg/m$^3$)')
plt.savefig('icon_mean_background.png')
plt.close()

fig,ax = plt.subplots(6)
plt.subplots_adjust(hspace=0)
for x in range(6):

    if x<5:
        ax[x].set_xticklabels([])

    cbar = ax[x].pcolormesh(xx_plot,yy_plot/1E3,orig_model_diff[x,:,:].T,cmap='seismic',vmin=-50,vmax=50)
    ax[x].set_xlim(0,365)
    #ax[x].grid()
    ax[x].set_ylim(75,125) 
    ax2 = ax[x].twinx()
    ax2.set_yticklabels([])
    ax2.get_yaxis().set_ticks([])
    ax2.set_ylabel(f'20{int(x+18):2d}')
  
ax[5].set_xlabel('Day of Year')
ax[3].set_ylabel('          Altitude (km)')
ax[0].set_title('UA-ICON Neutral Density Variations from Multi-Year Mean')

fig.subplots_adjust(right=0.8)
#cbar_ax = fig.add_axes([0.85, 0.15, 0.05, 0.7])            
cbar_ax= plt.axes([0.85,0.1,0.01,0.8])
fig.colorbar(cbar, cax=cbar_ax,label=r'Neutral Atmospheric Density Variation, $\rho$ (%)')

plt.savefig('yearly_separation_icon_trends_mean.png')
plt.close()

