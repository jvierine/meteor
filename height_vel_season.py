import level2_keps as l2k
import numpy as n
import matplotlib.pyplot as plt
import h5py
import plot_keps_art as ka
import kep2cart as k2c
import scipy.constants as c


# get level 2 data with keplerians and other info
r=l2k.merge_keps()
h0=r["h0"]/1e3
t0=r["t0"]
vg=r["vg"]
za=r["zenith_angle"]
bc=r["bc"]
rcs=r["rcs"]

idx=n.where(za < 15)[0]
h0=h0[idx]
t0=t0[idx]
vg=vg[idx]
bc=bc[idx]
rcs=rcs[idx]

season = n.mod(t0/24/3600.0,365.2422)

plt.scatter(vg,h0,c=season,cmap="turbo",s=1)
cb=plt.colorbar()
cb.set_label("Day of year")
plt.xlabel("Geocentric velocity (km/s)")
plt.ylabel("Initial height (km)")
plt.show()

plt.scatter(vg,h0,c=bc,cmap="turbo",s=1)
cb=plt.colorbar()
cb.set_label("log10 kg/m2")
plt.xlabel("Geocentric velocity (km/s)")
plt.ylabel("Initial height (km)")
plt.show()

plt.scatter(vg,h0,c=rcs,cmap="turbo",s=1)
cb=plt.colorbar()
cb.set_label("RCS (dBsm)")
plt.xlabel("Geocentric velocity (km/s)")
plt.ylabel("Initial height (km)")
plt.show()