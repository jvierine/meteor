import metecho
import h5py
import numpy as n
import matplotlib.pyplot as plt


plt.style.use('dark_background')
h=h5py.File("combined_20221212.h5","r")
lon=h["sc_lon"][()]
lat=h["sc_lat"][()]
vel=h["vels"][()]

#plt.rcParams.update({
#    "text.usetex": True,
#    "font.family": "Helvetica"
#})
fig,ax,handles=metecho.plot.hammer(lon,lat,n.zeros(lon.shape),vel/1e3)
#ax.get_xaxis.set_axis("off")
plt.axis("off")
cb=fig.colorbar(handles[0])
cb.set_label("$v_{\infty}$ (km/s)")
plt.show()
