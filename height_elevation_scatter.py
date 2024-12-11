import level2_keps as l2k
import numpy as n
import matplotlib.pyplot as plt
import h5py
import scipy.constants as c
import stuffr

def plot_stuff(cutoff=20):
    # get level 2 data with keplerians and other info
    r=l2k.merge_keps()

    h0=n.array(r["h0"],dtype=n.float32)
    t0=n.array(r["t0"],dtype=n.float32)
    vg=n.array(r["vg"],dtype=n.float32)
    bc=n.array(r["bc"],dtype=n.float32)
    rcs=n.array(r["rcs"],dtype=n.float32)
    keps=n.array(r["keps"],dtype=n.float32)
    T=n.array(r["Tisserand"],dtype=n.float32)
    za=n.array(r["zenith_angle"],dtype=n.float32)
    
    idx=n.where( (za<cutoff))[0]
    h0=h0[idx]
    za=za[idx]    
    vg=vg[idx]
    t0=t0[idx]
    bc=bc[idx]
    rcs=rcs[idx]
    keps=keps[idx,:]
    T=T[idx]
    
    plt.figure(figsize=(16,9))
    plt.subplot(231)
    plt.scatter(vg,h0/1e3,c=bc,cmap="turbo",s=1,vmin=-2,vmax=0)
    plt.xlim([10,70])
    plt.ylim([70,130])
    cb=plt.colorbar()
    cb.set_label(r"Ballistic coefficient ($\log_{10}$ kg/m$^2$)")
    plt.xlabel("Geocentric velocity (km/s)")
    plt.ylabel("Initial meteor detection height (km)")
    plt.title(r"Small zenith-angle meteors ($<%1.0f^{\circ})$"%(cutoff))
    plt.subplot(232)
    plt.scatter(vg,h0/1e3,c=T,cmap="turbo",s=1,vmin=-2,vmax=10)
    plt.xlim([10,70])
    plt.ylim([70,130])

    cb=plt.colorbar()
    cb.set_label(r"Jupiter Tisserand parameter")
    plt.xlabel("Geocentric velocity (km/s)")
    plt.ylabel("Initial meteor detection height (km)")
    plt.subplot(233)
    plt.scatter(vg,h0/1e3,c=keps[:,1],cmap="turbo",s=1,vmin=0,vmax=1)
    plt.xlim([10,70])
    plt.ylim([70,130])

    cb=plt.colorbar()
    cb.set_label(r"Eccentricity")
    plt.xlabel("Geocentric velocity (km/s)")
    plt.ylabel("Initial meteor detection height (km)")
    #plt.title(r"Low zenith angle meteor head echoes ($< 15^{\circ})$")

    plt.subplot(234)
    plt.scatter(vg,h0/1e3,c=rcs,cmap="turbo",s=1)
    plt.xlim([10,70])
    plt.ylim([70,130])

    cb=plt.colorbar()
    cb.set_label(r"Radar cross-section (dBsm)")
    plt.xlabel("Geocentric velocity (km/s)")
    plt.ylabel("Initial meteor detection height (km)")
    #plt.title(r"Low zenith angle meteor head echoes ($< 15^{\circ})$")

    plt.subplot(235)
    plt.scatter(vg,h0/1e3,c=keps[:,2],cmap="turbo",s=1)
    plt.xlim([10,70])
    plt.ylim([70,130])

    cb=plt.colorbar()
    cb.set_label(r"Inclination")
    plt.xlabel("Geocentric velocity (km/s)")
    plt.ylabel("Initial meteor detection height (km)")

    plt.subplot(236)
    plt.scatter(vg,h0/1e3,c=keps[:,0]/c.au,cmap="turbo",s=1,vmin=0,vmax=20)
    plt.xlim([10,70])
    plt.ylim([70,130])

    cb=plt.colorbar()
    cb.set_label(r"Semi-major axis")
    plt.xlabel("Geocentric velocity (km/s)")
    plt.ylabel("Initial meteor detection height (km)")
    plt.tight_layout()
    plt.savefig("initial_height_za-%02d.png"%(cutoff))
    plt.close()
    #plt.show()

for ca in [20,15,10,5,2,1]:
    plot_stuff(ca)
    
