import glob
import matplotlib.pyplot as plt
plt.style.use('dark_background')
import h5py
import numpy as n
#import radiant_calc as rc
import maarsy_config as mc
import os
import scipy.constants as c
import sys

import showers_list as sl
import kep2cart
import pyorb
import plot_keps_art as ka
from astropy.time import Time, TimeDelta
import astropy.coordinates as ac
import dasst

orb=pyorb.Orbit(M0=pyorb.M_sol, degrees=True)
orb.allocate(1)
def get_slon(t0):
    """
    time (unix)
    """
    obs_time=Time(t0,format="unix")
    sp=ac.get_sun(obs_time)
    sun_pos=sp.transform_to('geocentricmeanecliptic')
    return(sun_pos.lon.deg)
def get_radiant(kep,t0):
    epoch = Time(t0, scale="utc", format="unix")
    orb.update(a=kep[0],
               e=kep[1],
               i=kep[2],
               omega=kep[3],
               Omega=kep[4],
               anom=kep[5])
    state=orb.cartesian
    out=dasst.frames.convert(epoch,state,"HeliocentricMeanEcliptic","GeocentricMeanEcliptic")
    aa=dasst.frames.cart_to_sph(-out[3:6,0])
    print(aa)
    slon=get_slon(t0)
    print(slon)
    return(n.angle(n.exp(1j*aa[0])*n.exp(1j*(n.pi*slon/180 + n.pi))),aa[1])
#    kepler_out_frame = ["ICRS", "HeliocentricMeanEcliptic"]
 #   radiant_out_frame = ["GCRS", "GeocentricMeanEcliptic"]


sh=sl.iau_showers()

ho=h5py.File("dynamic_clusters2.h5","r")
keps=ho["keps"][()]
bc=ho["bc"][()]
t0=ho["t0"][()]
dE=ho["min_dE"][()]
N=ho["N"][()]
ho.close()
q=keps[:,0]*(1-keps[:,1])/c.au

ka.pltkeps(keps[:,:],q[:],N=N,show_N=True,show_showers=False,a=1,s=0.5)
ka.pltkeps(keps[:,:],q[:],dE=dE,show_dE=True,show_showers=False,a=1,s=0.5)
exit(0)
idx=n.where(N>50)[0]
ka.pltkeps(keps[idx,:],q[idx],N=N[idx],show_N=False,show_showers=False,a=0.3,s=0.5)
#ka.pltkeps(keps[idx,:],q[idx],dE=dE[idx],show_dE=False,show_showers=False,a=0.3,s=0.5)

idx=n.where(N>100)[0]
ka.pltkeps(keps[idx,:],q[idx],N=N[idx],show_N=False,show_showers=False,a=0.3,s=0.5)

idx=n.where(N>200)[0]
ka.pltkeps(keps[idx,:],q[idx],N=N[idx],show_N=False,show_showers=False,a=0.3,s=0.5)

idx=n.where(N>400)[0]
ka.pltkeps(keps[idx,:],q[idx],N=N[idx],show_N=False,show_showers=False,a=0.3,s=0.5)

idx=n.where(dE<0.2)[0]
ka.pltkeps(keps[idx,:],q[idx],N=N[idx],show_N=False,show_showers=False,a=0.3,s=0.5)
#ka.pltkeps(keps[idx,:],q[idx],dE=dE[idx],show_dE=False,show_showers=False,a=0.3,s=0.5)

idx=n.where(dE<0.1)[0]
ka.pltkeps(keps[idx,:],q[idx],N=N[idx],show_N=False,show_showers=False,a=0.3,s=0.5)

idx=n.where(dE<0.05)[0]
ka.pltkeps(keps[idx,:],q[idx],N=N[idx],show_N=False,show_showers=False,a=0.3,s=0.5)

idx=n.where(dE<0.01)[0]
ka.pltkeps(keps[idx,:],q[idx],N=N[idx],show_N=False,show_showers=False,a=0.3,s=0.5)


#ka.pltkeps(keps[idx,:],q[idx],dE=dE[idx],show_dE=True,show_showers=False,a=0.3,s=0.5)

