import level2_keps as l2k
import numpy as n
import matplotlib.pyplot as plt
import stuffr
import numpy as np
from astropy.time import Time
from astropy.coordinates import get_sun, GeocentricTrueEcliptic 
import astropy.units as u
import healpy as hp
import kep2radiant as k2r
import h5py
import atmospheric_filter as af
r=l2k.merge_keps()

t0=r["t0"]
dts=t0.astype('datetime64[s]')
n_days=int((n.max(t0)-n.min(t0))/(24*3600))
n_hours=int((n.max(t0)-n.min(t0))/(3600))

h,be=n.histogram(t0,bins=n_hours)
# n_hours in observing period
print(len(h))
print(len(be))
idx=n.where(h>0)[0]
times=be[idx]
htimes = Time(times, format='unix')


# Extract solar longitude in degrees in GeocentricTrueEcliptic 
#hsun_coords = get_sun(htimes).transform_to(GeocentricTrueEcliptic())
#hsolar_longitudes = np.floor(hsun_coords.lon.to(u.deg)).value

#hsun_coords = get_sun(htimes)
#hsolar_longitudes = hsun_coords.ra.to(u.deg)  

plt.subplot(211)
n_hours,hbins,patches=plt.hist(hsolar_longitudes,bins=360)


print(len(n_hours))

ho=h5py.File("data/obs_slon.h5","w")
ho["n_hours"]=n_hours
ho["slon_bins"]=hbins
ho.close()


plt.ylabel("Hours of obs time")
plt.xlabel("solar longitude")

plt.subplot(212)
plt.hist(dts,bins=n_days)
plt.ylabel("Counts per day")
plt.xlabel("Time")
#plt.show()
plt.show()
if False:
    # Convert to Astropy Time object
    time = Time(t0, format='unix')

    # Get the Sun's position
    sun_coords = get_sun(time)

    # Extract solar longitude in degrees
    solar_longitudes = sun_coords.ra.to(u.deg)  # Right Ascension (RA) in degrees
    plt.subplot(313)
    plt.hist(solar_longitudes,bins=360)
    plt.xlabel("Elevation (deg)")
    plt.ylabel("Counts per deg")
    plt.xlabel("solar longitudew")
    plt.show()
