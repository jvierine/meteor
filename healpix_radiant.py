import numpy as np
import healpy as hp
import matplotlib.pyplot as plt 
import h5py 
import numpy as n
import stuffr
from mpl_toolkits.mplot3d import Axes3D
import scipy.constants as c

import digital_rf as drf

from astropy.time import Time
from astropy.coordinates import get_sun, HeliocentricTrueEcliptic
import astropy.units as u

import level2_keps as l2k

def interpolate_healpix(map_in, nside_out):
    """
    Interpolate a HEALPix map to a different resolution.
    
    Parameters:
    map_in : array  # Input HEALPix map
    nside_out : int  # Target HEALPix resolution parameter
    
    Returns:
    map_out : array  # Interpolated HEALPix map
    """
    nside_in = hp.npix2nside(len(map_in))
    npix_out = hp.nside2npix(nside_out)
    
    theta_out, phi_out = hp.pix2ang(nside_out, np.arange(npix_out))
    
    map_out = hp.get_interp_val(map_in, theta_out, phi_out)
    return map_out

    plt.show()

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


    ho=h5py.File("data/obs_time.h5","r")
    n_hours=ho["n_eff_hours"][()]
    n_real_hours=ho["n_hours"][()]    
    n_hours[n_hours<1]=n.nan
    n_hours_ns=ho["nsides"][()]
    ho.close()
    n_hours=interpolate_healpix(n_hours,nside)

    if True:
        hp.mollview(n_real_hours,title="Observing time",unit="hours",flip="astro",rot=(-90,0,0))
        hp.projtext(180., 0., '180° (anti-helion)', lonlat=True,color="white")
        hp.projtext(0., 0., '0° (helion)', lonlat=True,color="white")
        hp.projtext(-90., 0., '-90 (apex)°', lonlat=True,color="white")
        hp.graticule(color="white",alpha=0.2,dpar=10,verbose=True)
        plt.show()

    
    # Convert latitude to colatitude (theta) in radians
    inc=r["keps"][:,2]

#    gidx=n.where( (n.isnan(lats)!=True) & (inc >0) & (inc<90))[0]
    gidx=n.where( (n.isnan(lats)!=True) )[0]    
    lats=lats[gidx]
    lons=lons[gidx]
    vgs=r["vg"]
    tau=r["tau"]
    mass=r["mass"]
    sun_lon=r["sun_lon"]
    rcs=r["rcs"]

    vgs=vgs[gidx]
    rcs=rcs[gidx]

    tau=tau[gidx]
    mass=mass[gidx]
#    print(r["keps"].shape)
    ainv=1/(r["keps"][gidx,0]/c.au)
    e=r["keps"][gidx,1]
    inc=inc[gidx]
    


    
    pixel_deg=180*hp.nside2resol(nside, arcmin = False)/n.pi
    
    tv=tv[gidx]
    sun_lon=sun_lon[gidx]

    print(n.where(lats<=-90))
    print(n.where(lats>=90))
    theta = np.radians(90 - lats)  # Colatitude: 90° - latitude
    print(n.min(theta))
    print(n.max(theta))
    # I screwed up sign convention...
    lons=(-(lons+90))-90
    phi = np.radians(lons)  # Longitude in radians

    # Set HEALPix resolution (higher Nside means higher resolution)
    nside = nside  # Must be a power of 2

    # Convert lat/lon to HEALPix pixel indices
    pixels = hp.ang2pix(nside, theta, phi)

    spixels = hp.ang2pix(32, theta, phi)
    shistogram = np.bincount(spixels, minlength=hp.nside2npix(32))
    data=n.zeros([len(shistogram),360])
    for i in range(36):
        print(i)
        slidx=n.where(n.abs(n.angle(n.exp(1j*n.pi*sun_lon/180)*n.exp(1j*n.pi*i*10/180)))<(6*n.pi/180))[0]
        # Create a HEALPix map and count occurrences in each pixel
        shistogram = np.bincount(spixels[slidx], minlength=hp.nside2npix(32))
        data[:,i]=shistogram
        ## Create a HEALPix map and count occurrences in each pixel
        #histogram = np.bincount(pixels, minlength=hp.nside2npix(nside))
        
    
    ho=h5py.File("healdata.h5","w")
    ho["data"]=data
    ho.close()
    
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
            hp.mollview(shistogram, title=r"MAARSY $%d^{\circ}$"%(i), unit="Counts/%1.2f deg pixel"%(pixel_deg),cmap="turbo",flip="astro",norm="linear")
            hp.projtext(90., 0., '90°', lonlat=True, coord='geo',color="white")
            hp.projtext(0., 0., '0°', lonlat=True, coord='geo',color="white")
            hp.projtext(-90., 0., '-90° (apex)', lonlat=True, coord='geo',color="white")
            hp.graticule(color="white",alpha=0.2,dpar=10,verbose=True)
            plt.savefig("/tmp/radiant_anim_%03d.png"%(i))
            plt.close()

    if False:
        # Convert to Cartesian coordinates for 3D plotting
        theta2, phi2 = hp.pix2ang(nside, np.arange(len(histogram)))
        x = np.sin(theta2) * np.cos(phi2)
        y = np.sin(theta2) * np.sin(phi2)
        z = np.cos(theta2)
        fig = plt.figure(figsize=(8, 8))
        ax = fig.add_subplot(111, projection='3d')
        print(len(x))
        print(len(histogram))
        ax.scatter(x, y, z, c=histogram, cmap="turbo")
        #    plt.colorbar()
        plt.show()

    do_mean_rcs=True
    if do_mean_rcs:
        mean_rcs=n.zeros(len(histogram))

        for i in range(len(pixels)):
            mean_rcs[pixels[i]]+=rcs[i]
        mean_rcs=mean_rcs/histogram
        mean_rcs[histogram<5]=n.nan

        hp.mollview(mean_rcs, title=r"Radar cross-section", unit=r"dBsm",cmap="turbo",flip="astro",norm="linear",min=-37,max=-23,rot=(-90,0,0))
        hp.projtext(180., 0., '180°', lonlat=True, coord='geo',color="white")
        hp.projtext(0., 0., '0°', lonlat=True, coord='geo',color="white")
        hp.projtext(-90., 0., '-90°', lonlat=True, coord='geo',color="white")
        hp.graticule(color="white",alpha=0.2,dpar=10,verbose=True)
        plt.show()


    do_mean_inc=True
    if do_mean_inc:
        mean_inc=n.zeros(len(histogram))

        for i in range(len(pixels)):
            mean_inc[pixels[i]]+=inc[i]
        mean_inc=mean_inc/histogram
        mean_inc[histogram<5]=n.nan

        hp.mollview(mean_inc, title=r"Inclination", unit=r"deg",cmap="turbo",flip="astro",norm="linear",min=0,max=180,rot=(-90,0,0))
        hp.projtext(90., 0., '180°', lonlat=True, coord='geo',color="white")
        hp.projtext(0., 0., '270°', lonlat=True, coord='geo',color="white")
        hp.projtext(-90., 0., '0°', lonlat=True, coord='geo',color="white")
        hp.graticule(color="white",alpha=0.2,dpar=10,verbose=True)
        plt.show()


    hp.mollview(histogram, title=r"Flux", unit="Counts/%1.2f deg pixel"%(pixel_deg),cmap="turbo",flip="astro",norm="linear",rot=(-90,0,0))
#$    hp.contour(n_hours, levels=10, colors="white", linewidths=1.5)

#    hp.projtext(180., 0., '180° (anti-helion)', lonlat=True,color="white")
 #   hp.projtext(0., 0., '0° (helion)', lonlat=True,color="white")
  #  hp.projtext(-90., 0., '-90° (apex)', lonlat=True,color="white")
    hp.graticule(color="white",alpha=0.2,dpar=30,verbose=True)
    plt.show()

    if True:
        n_hours[n_hours<500]=n.nan
        hp.mollview(histogram/n_hours, title=r"Flux", unit="Counts/pixel/hour",cmap="turbo",flip="astro",norm="linear",rot=(-90,0,0),max=0.1)
#        hp.projtext(180., 0., '180° (anti-helion)', lonlat=True,color="white")
 #       hp.projtext(0., 0., '0° (helion)', lonlat=True,color="white")
  #      hp.projtext(-90., 0., '-90° (apex)', lonlat=True,color="white")
        hp.graticule(color="white",alpha=0.2,dpar=30,verbose=True)
        plt.show()
    
    do_mean_mass=True
    if do_mean_mass:
        # median mass
        masses=[]
        for i in range(len(histogram)):
            masses.append([])
            
        median_mass=n.zeros(len(histogram))
        for i in range(len(pixels)):
            masses[pixels[i]].append(mass[i])#mean_mass[pixels[i]]+=mass[i]
            
        for i in range(len(histogram)):
            if len(masses[i])>3:
                median_mass[i]=n.median(masses[i])#.append(mass[i])#mean_mass[pixels[i]]+=mass[i]
            else:
                median_mass[i]=n.nan
        
#        mean_mass=mean_mass/histogram
 #       mean_mass[histogram<5]=n.nan

        hp.mollview(n.log10(median_mass), title=r"Median mass", unit=r"$\log_{10}(\mathrm{kg})$",cmap="turbo",flip="astro",norm="linear",min=-10,max=-8,rot=(-90,0,0))
        hp.projtext(90., 0., '180°', lonlat=True,color="white")
        hp.projtext(0., 0., '270°', lonlat=True,color="white")
        hp.projtext(-90., 0., '0°', lonlat=True,color="white")
        hp.graticule(color="white",alpha=0.2,dpar=10,verbose=True)
        plt.show()

    do_mean_a=True
    if do_mean_a:
        mean_a=n.zeros(len(histogram))

        for i in range(len(pixels)):
            mean_a[pixels[i]]+=ainv[i]
        mean_a=mean_a/histogram
        mean_a[histogram<5]=n.nan

        hp.mollview(mean_a, title=r"Semi-major axis", unit=r"1/a (1/AU)",cmap="turbo",flip="astro",norm="linear",min=0.0,max=2,rot=(-90,0,0))
        hp.projtext(90., 0., '180°', lonlat=True, coord='geo',color="white")
        hp.projtext(0., 0., '270°', lonlat=True, coord='geo',color="white")
        hp.projtext(-90., 0., '0°', lonlat=True, coord='geo',color="white")
        hp.graticule(color="white",alpha=0.2,dpar=10,verbose=True)
        plt.show()

    do_mean_e=True
    if do_mean_e:
        mean_e=n.zeros(len(histogram))

        for i in range(len(pixels)):
            mean_e[pixels[i]]+=e[i]
        mean_e=mean_e/histogram
        mean_e[histogram<5]=n.nan

        hp.mollview(mean_e, title=r"Eccentricity", unit=r"",cmap="turbo",flip="astro",norm="linear",min=0.0,max=1,rot=(-90,0,0))
        hp.projtext(90., 0., '180°', lonlat=True, coord='geo',color="white")
        hp.projtext(0., 0., '270°', lonlat=True, coord='geo',color="white")
        hp.projtext(-90., 0., '0°', lonlat=True, coord='geo',color="white")
        hp.graticule(color="white",alpha=0.2,dpar=10,verbose=True)
        plt.show()
        

    do_mean_tau=True
    if do_mean_tau:
        mean_tau=n.zeros(len(histogram))

        for i in range(len(pixels)):
            mean_tau[pixels[i]]+=tau[i]
        mean_tau=mean_tau/histogram
        mean_tau[histogram<5]=n.nan

        hp.mollview(n.log10(mean_tau/3600/24/365), title=r"Poynting-Robertson lifetime", unit=r"$\log_{10}(\mathrm{year})$",cmap="turbo",flip="astro",norm="linear",min=3,max=6,rot=(-90,0,0))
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

        hp.mollview(mean_vel, title=r"Geocentric velocity", unit="km/s",cmap="turbo",flip="astro",norm="linear",min=20,max=70,rot=(-90,0,0))
        hp.projtext(90., 0., '180°', lonlat=True, coord='geo',color="white")
        hp.projtext(0., 0., '270°', lonlat=True, coord='geo',color="white")
        hp.projtext(-90., 0., '0°', lonlat=True, coord='geo',color="white")
        hp.graticule(color="white",alpha=0.2,dpar=10,verbose=True)
        plt.show()

 #   print(histogram.shape)
#    histogram[histogram<5]=1
    # Plot the histogram as a HEALPix map
    if True:
        hp.mollview(histogram, title=r"Flux", unit="Counts",cmap="turbo",flip="astro",norm="linear",rot=(-90,0,0))
        hp.projtext(90., 0., '180°', lonlat=True, coord='geo',color="white")
        hp.projtext(0., 0., '270°', lonlat=True, coord='geo',color="white")
        hp.projtext(-90., 0., '0°', lonlat=True, coord='geo',color="white")
        hp.graticule(color="white",alpha=0.2,dpar=10,verbose=True)
        plt.show()

    if True:


        fig = plt.figure(figsize=(8, 8))
        ax = fig.add_subplot(111, projection='3d')
#        print(len(x))
 #       print(len(histogram))
        ax.scatter(x, y, z, c=histogram/mean_vel**3, cmap="turbo")
        #    plt.colorbar()
        plt.show()
        
        hp.mollview(histogram/mean_vel**3, title=r"Debiased flux", unit=r"Counts/$\overline{v}_g^3$",cmap="turbo",flip="astro",norm="linear",rot=(-90,0,0))
        hp.projtext(90., 0., '180°', lonlat=True, coord='geo',color="white")
        hp.projtext(0., 0., '270°', lonlat=True, coord='geo',color="white")
        hp.projtext(-90., 0., '0°', lonlat=True, coord='geo',color="white")
        hp.graticule(color="white",alpha=0.2,dpar=10,verbose=True)
        plt.show()
        




#    hp.newvisufunc.projview(histogram, title=r"$\lambda_{\mathrm{sun}}=%1.1f^{\circ}$ %s"%(slon,title), unit="Counts",cmap="turbo",flip="astro",norm="linear",projection_type="aitoff")
    #hp.projtext(-90., 0., '0°', lonlat=True, coord='geo',color="white")
    #hp.projtext(0., 0., '270°', lonlat=True, coord='geo',color="white")
    #hp.projtext(90., 0., '90°', lonlat=True, coord='geo',color="white")
 #   hp.graticule(color="white",alpha=0.2,dpar=10,verbose=True)

    # Set custom x-ticks (longitude)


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
#r["mass"][r["mass"]>1e-6]=n.nan

radiant_dist(r["slat"],r["slon"],r,r["t0"],title="MAARSY",savefig=False,nside=64)
