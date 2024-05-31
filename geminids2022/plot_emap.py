import numpy as n
import h5py
import matplotlib.pyplot as plt
plt.style.use('dark_background')
h=h5py.File("combined_20221212.h5","r")
lat=h["sc_lat"][()]
lon=h["sc_lon"][()]
vel=h["vels"][()]/1e3

lon0=n.copy(lon)
idx=n.where(lon0 < 0)[0]
lon[idx]=360+lon0[idx]
plt.scatter(lon,lat,s=1,c=vel)
plt.xlim([0,360])
plt.ylim([-90,90])
plt.axis('off')
#plt.colorbar()
plt.savefig("map2.png",bbox_inches="tight",pad_inches=0)
plt.show()
