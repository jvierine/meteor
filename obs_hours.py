import level2_keps as l2k
import numpy as n
import matplotlib.pyplot as plt
import stuffr
import numpy as np
from astropy.time import Time
from astropy.coordinates import get_sun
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

nsides=32
n_hours=k2r.maarsy_visibility(t0[0],nsides=nsides)
n_hours[:]=0.0
n_eff_hours=n.copy(n_hours)
for i in range(len(h)):
    print("%d/%d"%(i,len(h)))
    if h[i]>0:
        obs_t=0.5*(be[i]+be[i+1])
        el=k2r.maarsy_visibility(obs_t,nsides=nsides)
        n_hours[el>1]+=1.0
        eff_hour=af.atmospheric_filter(el,beta=0.8125)#(1-n.cos(2*n.pi*el/180))/2
        eff_hour[el<=0]=0
        n_eff_hours+= eff_hour

        if i%1000==0:
            ho=h5py.File("data/obs_time.h5","w")
            ho["n_hours"]=n_hours
            ho["n_eff_hours"]=n_eff_hours      
            ho["nsides"]=nsides
            ho.close()
            if False:
                hp.mollview(n_eff_hours, title=r"Radiant observing time %s"%(stuffr.unix2datestr(obs_t)), unit="hours",cmap="turbo",flip="astro",norm="linear",rot=(-90,0,0))
                hp.projtext(90., 0., '90° antapex', lonlat=True, coord='geo',color="white")
                hp.projtext(0., 0., '0° (helion)', lonlat=True, coord='geo',color="white")
                hp.projtext(-90., 0., '-90° apex', lonlat=True, coord='geo',color="white")
                hp.graticule(color="white",alpha=0.2,dpar=10,verbose=True)
                plt.show()
ho=h5py.File("data/obs_time.h5","w")
ho["n_hours"]=n_hours
ho["n_eff_hours"]=n_eff_hours      
ho["nsides"]=nsides
ho.close()

print(len(h))
print(len(be))
idx=n.where(h>0)[0]
times=be[idx]
htimes = Time(times, format='unix')
hsun_coords = get_sun(htimes)
# Extract solar longitude in degrees
hsolar_longitudes = hsun_coords.ra.to(u.deg)  # Right Ascension (RA) in degrees

plt.subplot(311)
plt.hist(hsolar_longitudes,bins=360)
plt.ylabel("Hours of obs time")
plt.xlabel("solar longitude")

plt.subplot(312)
plt.hist(dts,bins=n_days)
plt.ylabel("Counts per day")
plt.xlabel("Time")
#plt.show()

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
