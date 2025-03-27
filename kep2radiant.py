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

def get_sun_lon(t0):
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
#    print(aa)
    slon=get_sun_lon(t0)
 #   print(slon)
    return(n.angle(n.exp(1j*aa[0])*n.exp(1j*(n.pi*slon/180 + n.pi/2))),aa[1])
