import glob
import matplotlib.pyplot as plt
#plt.style.use('dark_background')
import h5py
import numpy as n
#import radiant_calc as rc

import os
import scipy.constants as c
import sys

#import showers_list as sl
#import kep2cart
import pyorb
#import plot_keps_art as ka
from astropy.time import Time, TimeDelta
import astropy.coordinates as ac
import dasst
import stuffr

import numpy as np
from astropy.time import Time
from astropy.coordinates import EarthLocation, AltAz, SkyCoord
import astropy.units as u
import healpy as hp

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
    slon,slat,vg=get_radiant2(kep,t0)
    return(slon,slat)

def get_radiant2(kep,t0):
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
    vg=n.linalg.norm(out[3:6,0])
 #   print(slon)
    return(n.angle(n.exp(1j*aa[0])*n.exp(1j*(n.pi*slon/180 + n.pi))),aa[1],vg)





def compute_az_el(lambda_r, beta_r, observer_lat, observer_lon, observation_time):
    """
    Compute the azimuth and elevation of a heliocentric mean ecliptic meteor radiant
    for an Earth-based observer.
    
    Parameters:
    lambda_r : float  # Ecliptic longitude of meteor radiant (degrees)
    beta_r   : float  # Ecliptic latitude of meteor radiant (degrees)
    observer_lat : float  # Observer's latitude (degrees)
    observer_lon : float  # Observer's longitude (degrees)
    observation_time : str  # UTC time in 'YYYY-MM-DD HH:MM:SS' format
    
    Returns:
    azimuth (degrees), elevation (degrees)
    """
    # Convert observation time to astropy Time object
    obs_time = Time(observation_time,format="unix")
    
    # Define observer's location on Earth
    location = EarthLocation(lat=observer_lat*u.deg, lon=observer_lon*u.deg)
    
    # Convert ecliptic coordinates to equatorial (RA, Dec)
    ecliptic_coord = SkyCoord(lambda_r*u.deg, beta_r*u.deg, frame='barycentrictrueecliptic')
    equatorial_coord = ecliptic_coord.transform_to('icrs')  # Convert to equatorial system
    
    # Define observer's local AltAz frame
    altaz_frame = AltAz(obstime=obs_time, location=location)
    
    # Convert to AltAz (azimuth and elevation)
    altaz_coord = equatorial_coord.transform_to(altaz_frame)
    
    return altaz_coord.az.deg, altaz_coord.alt.deg


def get_healpix_latlon(nside):
    """
    Get latitudes and longitudes of HEALPix pixels.
    
    Parameters:
    nside : int  # HEALPix resolution parameter (must be power of 2)
    
    Returns:
    latitudes (degrees), longitudes (degrees)
    """
    npix = hp.nside2npix(nside)
    theta, phi = hp.pix2ang(nside, np.arange(npix))
    latitudes = 90 - np.degrees(theta)  # Convert colatitude to latitude
    longitudes = np.degrees(phi)
    return latitudes, longitudes

def maarsy_visibility(observation_time,nsides=32):
    import maarsy_config as mc
    # Example usage
    observer_lat = mc.coords["lat"]  # Observer's latitude (degrees)
    observer_lon = mc.coords["lon"]
    slat,slon=get_healpix_latlon(32)
    
    sun_lon=get_sun_lon(observation_time)
    # rotate so that 0 deg is direction of sun
    azimuth, elevation = compute_az_el(180*n.angle(n.exp(1j*n.pi*(sun_lon+slon)/180))/n.pi, slat, observer_lat, observer_lon, observation_time)
#    elevation[elevation<0]#=n.nan
    
    if False:
        hp.mollview(elevation, title=r"Elevation %s"%(stuffr.unix2datestr(observation_time)), unit="deg",cmap="turbo",flip="geo",norm="linear")
        hp.projtext(90., 0., '90° antapex', lonlat=True, coord='geo',color="white")
        hp.projtext(0., 0., '0° (helion)', lonlat=True, coord='geo',color="white")
        hp.projtext(-90., 0., '-90° apex', lonlat=True, coord='geo',color="white")
        hp.graticule(color="white",alpha=0.2,dpar=10,verbose=True)
        plt.show()
    return(elevation)    
#    plt.savefig("/tmp/radiant_anim_%03d.png"%(i))
 #   plt.close()
    
#    print(f"Azimuth: {azimuth:.2f} degrees")
 #   print(f"Elevation: {elevation:.2f} degrees")
if __name__ == "__main__":
    theta=n.linspace(0,90,num=100)
    plt.plot(theta,(1-n.cos(2*n.pi*theta/180))/2)
    plt.show()
    el=maarsy_visibility(0)

