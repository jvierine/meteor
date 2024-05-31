
import maarsy_config as mc
import numpy as n
import matplotlib.pyplot as plt
import h5py
from cartopy import crs as ccrs, feature as cfeature
import astropy.coordinates as ac
from astropy.time import Time
import sys
import metecho
import mass_estimation as me

#plt.style.use('dark_background')


h=h5py.File("combined_full.h5","r")
print(h.keys())
acc=h["acc"][()]
vel=h["vels"][()]
hgt=h["hgts"][()]
rcs=h["rcs"][()]
t0=h["t0"][()]
ra=h["ra"][()]
dec=h["dec"][()]
slon=h["sc_lon"][()]
slat=h["sc_lat"][()]
sunlon=h["sun_lon"][()]
veln=h["vel_n"][()]
vele=h["vel_e"][()]
velu=h["vel_u"][()]
h.close()
        

el_angle = 180.0*n.arcsin(-velu/vel)/n.pi
gidx=n.where( (acc < 0) & (el_angle >5.0) )[0]
acc=acc[gidx]
ra=ra[gidx]
dec=dec[gidx]
rcs=rcs[gidx]
vel=vel[gidx]
hgt=hgt[gidx]
t0=t0[gidx]
slon=slon[gidx]
slat=slat[gidx]
sunlon=sunlon[gidx]
acc=n.abs(acc)    
print("%d meteors"%(len(gidx)))

mass=me.mass_estimate(vel,acc,hgt)
radius=me.radius_estimate(vel,acc,hgt)


