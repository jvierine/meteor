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

def radiant_dist(lats,lons,r,tv,title="Sun centered ecliptic",savefig=True,nside=32):
    # Convert latitude to colatitude (theta) in radians
    gidx=n.where(n.isnan(lats)!=True)[0]
    lats=lats[gidx]
    lons=lons[gidx]
    vgs=r["vg"]
    tau=r["tau"]
    sun_lon=r["sun_lon"]

    vgs=vgs[gidx]
    tau=tau[gidx]

    tv=tv[gidx]
    sun_lon=sun_lon[gidx]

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

    # Plot the histogram as a HEALPix map
    if False:
        spixels = hp.ang2pix(32, theta, phi)

        for i in range(360):

            slidx=n.where(n.abs(n.angle(n.exp(1j*n.pi*sun_lon/180)*n.exp(1j*n.pi*i/180)))<(2*n.pi/180))[0]
            print(i)
            print(len(slidx))
            # Create a HEALPix map and count occurrences in each pixel
            shistogram = np.bincount(spixels[slidx], minlength=hp.nside2npix(32))
            hp.mollview(shistogram, title=r"MAARSY $%d^{\circ}$"%(i), unit="Counts",cmap="turbo",flip="geo",norm="linear")
            hp.projtext(90., 0., '180°', lonlat=True, coord='geo',color="white")
            hp.projtext(0., 0., '270°', lonlat=True, coord='geo',color="white")
            hp.projtext(-90., 0., '0°', lonlat=True, coord='geo',color="white")
            hp.graticule(color="white",alpha=0.2,dpar=10,verbose=True)
            plt.savefig("/tmp/radiant_anim_%03d.png"%(i))
            plt.close()


    hp.mollview(histogram, title=r"MAARSY", unit="Counts",cmap="turbo",flip="geo",norm="linear")
    hp.projtext(90., 0., '180°', lonlat=True, coord='geo',color="white")
    hp.projtext(0., 0., '270°', lonlat=True, coord='geo',color="white")
    hp.projtext(-90., 0., '0°', lonlat=True, coord='geo',color="white")
    hp.graticule(color="white",alpha=0.2,dpar=10,verbose=True)


    do_mean_tau=True
    if do_mean_tau:
        mean_tau=n.zeros(len(histogram))

        for i in range(len(pixels)):
            mean_tau[pixels[i]]+=tau[i]
        mean_tau=mean_tau/histogram
        mean_tau[histogram<5]=n.nan

        hp.mollview(n.log10(mean_tau/3600/24/365), title=r"MAARSY", unit=r"Mean P-R lifetime $\log_{10}(\mathrm{year})$",cmap="turbo",flip="geo",norm="linear",min=3,max=6)
        hp.projtext(90., 0., '180°', lonlat=True, coord='geo',color="white")
        hp.projtext(0., 0., '270°', lonlat=True, coord='geo',color="white")
        hp.projtext(-90., 0., '0°', lonlat=True, coord='geo',color="white")
        hp.graticule(color="white",alpha=0.2,dpar=10,verbose=True)
        plt.show()


    do_mean_vel=True
    if do_mean_vel:
        mean_vel=n.zeros(len(histogram))

        for i in range(len(pixels)):
            mean_vel[pixels[i]]+=vgs[i]
        mean_vel=mean_vel/histogram
        mean_vel[histogram<5]=n.nan

        hp.mollview(mean_vel, title=r"MAARSY", unit="Mean geocentric velocity",cmap="turbo",flip="geo",norm="linear",min=20,max=70)
        hp.projtext(90., 0., '180°', lonlat=True, coord='geo',color="white")
        hp.projtext(0., 0., '270°', lonlat=True, coord='geo',color="white")
        hp.projtext(-90., 0., '0°', lonlat=True, coord='geo',color="white")
        hp.graticule(color="white",alpha=0.2,dpar=10,verbose=True)
        plt.show()

 #   print(histogram.shape)
#    histogram[histogram<5]=1
    # Plot the histogram as a HEALPix map
    if True:
        hp.mollview(histogram, title=r"MAARSY", unit="Counts",cmap="turbo",flip="geo",norm="linear")
        hp.projtext(90., 0., '180°', lonlat=True, coord='geo',color="white")
        hp.projtext(0., 0., '270°', lonlat=True, coord='geo',color="white")
        hp.projtext(-90., 0., '0°', lonlat=True, coord='geo',color="white")
        hp.graticule(color="white",alpha=0.2,dpar=10,verbose=True)




#    hp.newvisufunc.projview(histogram, title=r"$\lambda_{\mathrm{sun}}=%1.1f^{\circ}$ %s"%(slon,title), unit="Counts",cmap="turbo",flip="geo",norm="linear",projection_type="aitoff")
    #hp.projtext(-90., 0., '0°', lonlat=True, coord='geo',color="white")
    #hp.projtext(0., 0., '270°', lonlat=True, coord='geo',color="white")
    #hp.projtext(90., 0., '90°', lonlat=True, coord='geo',color="white")
 #   hp.graticule(color="white",alpha=0.2,dpar=10,verbose=True)

    # Set custom x-ticks (longitude)


    if savefig:
        plt.savefig("/tmp/heal-%d.png"%(int(n.min(tv))))
        plt.close()
    else:
        plt.show()
print("merging")
if False:
    r=l2k.merge_keps(fnames=["data/2016/02/kep_collect.h5",
                            "data/2016/03/kep_collect.h5",
                            "data/2016/04/kep_collect.h5",
                            "data/2016/06/kep_collect.h5",
                            "data/2016/07/kep_collect.h5",
                            "data/2016/07/kep_collect.h5",
                            "data/2016/08/kep_collect.h5",
                            "data/2016/09/kep_collect.h5",
                            "data/2016/10/kep_collect.h5",
                            "data/2016/11/kep_collect.h5",
                            "data/2016/12/kep_collect.h5",
                            "data/2017/01/kep_collect.h5",
                            "data/2017/02/kep_collect.h5",
                            "data/2017/03/kep_collect.h5",
                            "data/2017/04/kep_collect.h5",
                            "data/2017/05/kep_collect.h5",
                            "data/2017/06/kep_collect.h5",
                            "data/2017/07/kep_collect.h5",
                            "data/2017/08/kep_collect.h5",
                            "data/2017/09/kep_collect.h5",
                            "data/2017/10/kep_collect.h5",
                            "data/2017/11/kep_collect.h5",
                            "data/2017/12/kep_collect.h5",
                            "data/2018/01/kep_collect.h5",
                            "data/2018/02/kep_collect.h5",
                            "data/2018/03/kep_collect.h5",
                            "data/2018/04/kep_collect.h5",
                            "data/2018/05/kep_collect.h5",
                            "data/2018/09/kep_collect.h5",
                            "data/2018/10/kep_collect.h5",
                            "data/2018/11/kep_collect.h5",
                            "data/2018/12/kep_collect.h5",
                            "data/2019/01/kep_collect.h5",
                            "data/2019/02/kep_collect.h5",
                            "data/2019/03/kep_collect.h5",
                            "data/2019/04/kep_collect.h5",
                            "data/2019/05/kep_collect.h5",
                            "data/2019/06/kep_collect.h5",
                            "data/2019/07/kep_collect.h5",
                            "data/2019/09/kep_collect.h5",
                            "data/2019/10/kep_collect.h5",
                            "data/2019/11/kep_collect.h5",
                            "data/2019/12/kep_collect.h5",
                            "data/2020/01/kep_collect.h5",
                            "data/2020/03/kep_collect.h5",
                            "data/2020/04/kep_collect.h5",
                            "data/2020/05/kep_collect.h5",
                            "data/2020/06/kep_collect.h5",
                            "data/2020/07/kep_collect.h5",
                            "data/2020/08/kep_collect.h5",
                            "data/2020/09/kep_collect.h5",
                            "data/2020/10/kep_collect.h5",
                            "data/2020/11/kep_collect.h5",
                            "data/2020/12/kep_collect.h5",
                            "data/2021/01/kep_collect.h5",
                            "data/2021/02/kep_collect.h5",
                            "data/2021/03/kep_collect.h5",
                            "data/2021/04/kep_collect.h5",
                            "data/2021/05/kep_collect.h5",
                            "data/2021/06/kep_collect.h5",
                            "data/2021/07/kep_collect.h5",
                            "data/2021/08/kep_collect.h5",
                            "data/2021/09/kep_collect.h5",
                            "data/2021/10/kep_collect.h5",
                            "data/2022/11/kep_collect.h5",
                            "data/2022/12/kep_collect.h5",
                            "data/2023/01/kep_collect.h5",
                            "data/2023/02/kep_collect.h5",
                            "data/2023/03/kep_collect.h5",
                            "data/2023/04/kep_collect.h5",
                            "data/2023/05/kep_collect.h5",
                            "data/2023/06/kep_collect.h5",
                            "data/2023/07/kep_collect.h5",
                            "data/2023/08/kep_collect.h5",
                            "data/2023/09/kep_collect.h5",
                            "data/2023/10/kep_collect.h5",
                            "data/2023/11/kep_collect.h5",
                            "data/2023/12/kep_collect.h5",
                            "data/2024/01/kep_collect.h5",
                            "data/2024/02/kep_collect.h5",
                            "data/2024/03/kep_collect.h5",
                            "data/2024/04/kep_collect.h5",
                            "data/2024/05/kep_collect.h5",
                            "data/2024/06/kep_collect.h5",
                            "data/2024/07/kep_collect.h5",
                            "data/2024/08/kep_collect.h5",
                            "data/2024/09/kep_collect.h5",
                            "data/2024/10/kep_collect.h5"])



r=l2k.merge_keps()
print(len(r["slat"]))
def lambert(slat,slon,vg):
    plt.figure(figsize=(9,9))
    ax = plt.subplot(111, projection="lambert")
    sp=ax.scatter(n.angle(n.exp(-1j*n.pi*slon/180.0)*n.exp(-1j*n.pi/2)),n.pi*slat/180.0,c=vg,vmin=10,vmax=72,s=0.1,alpha=0.05,cmap="turbo")
    #ax.set_title("%s\n%s"%(stuffr.unix2datestr(n.min(tv)),stuffr.unix2datestr(n.max(tv))))
    #frame1 = plt.gca()

    ax.xaxis.set_ticklabels([])
    ax.scatter([0,-n.pi/2,n.pi/2],[0,0,0],c="b",s=5)
    yshift=0.04
    ax.text(0,0+yshift,r"$270^{\circ}$",color="black")
    ax.text(-n.pi/2,0+yshift,r"$0^{\circ}$",color="black")
    ax.text(n.pi/2,0+yshift,r"$180^{\circ}$",color="black")
    sp=ax.scatter([-10,-10],[-110,-100],s=0,c=[10,72],cmap="turbo")
    cb=plt.colorbar(sp,shrink=0.6)
    cb.set_label("Geocentric velocity (km/s)")
    ax.grid(True,alpha=0.2)
    ax.set_xlabel("Sun-centered ecliptic longitude (deg)")
    ax.set_ylabel("Ecliptic latitude (deg)")
#    ax.set_ylim([-30,90])
    plt.show()
#lambert(r["slat"],r["slon"],r["vg"])

import estimate_beta as eb

r=eb.pr_lifetime(r)

radiant_dist(r["slat"],r["slon"],r,r["t0"],title="MAARSY",savefig=False,nside=64)
