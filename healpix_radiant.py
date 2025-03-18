import numpy as np
import healpy as hp
import matplotlib.pyplot as plt 
import h5py 
import numpy as n
import stuffr

import digital_rf as drf

from astropy.time import Time
from astropy.coordinates import get_sun, HeliocentricTrueEcliptic
import astropy.units as u

import level2_keps as l2k

def solar_ecliptic_longitude(unix_time):
    # Convert Unix time to Astropy Time object
    time = Time(unix_time, format='unix', scale='utc')
    
    # Get Sun's position in the sky
    sun = get_sun(time)

    sp=get_sun(time)
    sun_pos=sp.transform_to('geocentricmeanecliptic')
    
    # Return ecliptic longitude in degrees
    return(sun_pos.lon.deg)

def radiant_dist(lats,lons,vgs,tv,title="Sun centered ecliptic",savefig=True,nside=32):
    # Convert latitude to colatitude (theta) in radians
    gidx=n.where(n.isnan(lats)!=True)[0]
    lats=lats[gidx]
    lons=lons[gidx]
    vgs=vgs[gidx]
    tv=tv[gidx]
    print(n.where(lats<=-90))
    print(n.where(lats>=90))
    theta = np.radians(90 - lats)  # Colatitude: 90° - latitude
    print(n.min(theta))
    print(n.max(theta))

    phi = np.radians(lons+90)  # Longitude in radians

    # Set HEALPix resolution (higher Nside means higher resolution)
    nside = nside  # Must be a power of 2

    # Convert lat/lon to HEALPix pixel indices
    pixels = hp.ang2pix(nside, theta, phi)

    # Create a HEALPix map and count occurrences in each pixel
    histogram = np.bincount(pixels, minlength=hp.nside2npix(nside))

    slon=solar_ecliptic_longitude(tv[0])
    #mean_vel=n.zeros(len(histogram))

    #for i in range(len(pixels)):
    #    mean_vel[pixels[i]]+=vg[i]
   # mean_vel=mean_vel/histogram
  #  mean_vel[histogram<5]=n.nan
 #   print(histogram.shape)
#    histogram[histogram<5]=1
    # Plot the histogram as a HEALPix map
    if True:
        hp.mollview(histogram, title=r"$\lambda_{\mathrm{sun}}=%1.1f^{\circ}$ %s"%(slon,title), unit="Counts",cmap="turbo",flip="geo",norm="linear")
        hp.projtext(-90., 0., '0°', lonlat=True, coord='geo',color="white")
        hp.projtext(0., 0., '270°', lonlat=True, coord='geo',color="white")
        hp.projtext(90., 0., '180°', lonlat=True, coord='geo',color="white")
        hp.graticule(color="white",alpha=0.2,dpar=10,verbose=True)


#    hp.newvisufunc.projview(histogram, title=r"$\lambda_{\mathrm{sun}}=%1.1f^{\circ}$ %s"%(slon,title), unit="Counts",cmap="turbo",flip="geo",norm="linear",projection_type="aitoff")
    #hp.projtext(-90., 0., '0°', lonlat=True, coord='geo',color="white")
    #hp.projtext(0., 0., '270°', lonlat=True, coord='geo',color="white")
    #hp.projtext(90., 0., '90°', lonlat=True, coord='geo',color="white")
 #   hp.graticule(color="white",alpha=0.2,dpar=10,verbose=True)

    # Set custom x-ticks (longitude)
    if False:
        plt.text(0,0,'270°',color="white")
        plt.text(-n.pi/2,0,'0°',color="white")
        plt.text(n.pi/2,0,'180°',color="white")

    if savefig:
        plt.savefig("/tmp/heal-%d.png"%(int(n.min(tv))))
        plt.close()
    else:
        plt.show()

r=l2k.merge_keps()

radiant_dist(r["slat"],r["slon"],r["vg"],r["t0"],title="MAARSY",savefig=False,nside=64)
