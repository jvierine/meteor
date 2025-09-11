import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from astropy import units as u
import matplotlib as mpl
import argparse
#import dasst.plot.colors as colors
#import colors
import numpy as n
import level2_keps as l2k
import matplotlib.pyplot as plt
import scipy.constants as c
import scipy.interpolate as sint
import maarsy_config as mc
import estimate_beta as eb
from matplotlib import colors
import h5py
from scipy.stats import binned_statistic_2d

h=h5py.File("data/cabmod_maarsy.h5","r")
c_snr=h["SNR"][()]
c_masses=n.array(h["masses"][()],dtype=float)
c_angles=h["entry_angles"][()]
c_vels=n.array(h["vels"][()],dtype=float)
c_heights=h["height"][()]

angi=2
mids=[0,11,20,29,38,46]
print(c_masses[mids])

r=l2k.merge_keps()
r=eb.pr_lifetime(r)

za=r["zenith_angle"]
print(n.median(za))
bc=r["bc"]


if False:
    plt.hist(za,bins=100)
    plt.xlabel("Zenith angle (deg)")
    plt.show()
    plt.hist(r["bc"],bins=100)
    plt.show()

vels = n.arange(10,73)
hgts=n.linspace(75,130,num=50)
dv=1
dh=2
#plt.hist(r["vg"])
#plt.show()
nhgt=len(hgts)
R=n.zeros([len(vels),nhgt])

rcs=r["rcs_interp"].flatten()
ep=r["e_interp"].flatten()
np=r["n_interp"].flatten()
up=r["u_interp"].flatten()/1e3
vg=n.repeat(r["vg"],64)
massr=n.repeat(r["mass"],64)
mass=r["mass"]
#plt.hist(n.log10(massr),bins=100)
#plt.show()
vg0=r["vg"]

print(len(vg))
print(len(rcs))

for vi in range(len(c_vels)):
    this_vel=c_vels[vi]
    gidx=n.where( (vg>this_vel-dv)&(vg<this_vel+dv)&(n.log10(massr)<-5.9))[0]
    gidx0=n.where( (vg0>this_vel-dv)&(vg0<this_vel+dv)&(n.log10(mass)<-5.9))[0]

    if False:
        plt.plot(10.0*n.log10(mc.rcs_to_snr(rcs[gidx],up[gidx]*1e3)),up[gidx],".",alpha=0.1)
        plt.title(vels[vi])
        plt.xlabel("SNR (dB)")
        plt.ylabel("Height (km)")
        plt.show()
    mean_snr=n.zeros(nhgt)
    mean_snr[:]=n.nan
    for hi in range(nhgt):
        gidx1=n.where( (vg>this_vel-dv)&(vg<this_vel+dv) &(up>hgts[hi]-dh)&(up<hgts[hi]+dh))[0]
        if len(gidx1)>200:
            rcsl,rcsh=n.percentile(rcs[gidx1],[1,75])
#            gidx2=gidx1[n.where((rcs[gidx1]>rcsl)&(rcs[gidx1]<rcsh))[0]]
            mean_snr[hi]=10.0*n.log10(mc.rcs_to_snr(rcsh,hgts[hi]*1e3))

    plt.figure(figsize=(16*0.8,9*0.8))
    plt.subplot(131)

    


    plt.hist2d(10.0*n.log10(mc.rcs_to_snr(rcs[gidx],up[gidx]*1e3)),up[gidx],bins=(n.linspace(0,50,num=50),n.linspace(70,130,num=50)),cmap="turbo",norm=colors.LogNorm())
    cb=plt.colorbar()
    plt.ylim([70,130])

    cb.set_label("Count")
    plt.title("Velocity=%1.0f km/s"%(this_vel))
    plt.xlabel("MAARSY SNR (dB)")
    plt.ylabel("Height (km)")
#    plt.plot(mean_snr,hgts,label="maarsy",color="white")

    plt.subplot(133)

    hsnrs=10.0*n.log10(mc.rcs_to_snr(rcs[gidx],up[gidx]*1e3))
    hup=up[gidx]
    hmassr=massr[gidx]
    stat, xedges, yedges, binnumber = binned_statistic_2d(
        hsnrs, hup, hmassr, statistic='mean', bins=[n.linspace(0,50,num=20), n.linspace(70,130,num=30)]
    )
    print(stat.shape)
    print(len(xedges))
    print(len(yedges))
    plt.pcolormesh(xedges,yedges,n.log10(1e9*stat.T),vmin=-2,vmax=3,cmap="turbo")
    plt.ylim([70,130])

    plt.title("MAARSY dynamic mass")
    cb=plt.colorbar()
    cb.set_label(r"$\log_{10}(m_d)$ $\mu$g")
   # plt.show()

#    plt.hist(n.log10(1e3*1e6*r["mass"][gidx0]),bins=n.linspace(-3,3,num=50))
 #   plt.xlabel(r"$\log_{10}(m_d)$ $\mu$g")
  #  plt.title("MAARSY Dynamic Mass")

    plt.subplot(132)

    for mi in mids:
        cvi=n.argmin(n.abs(this_vel-c_vels))
        plt.plot(c_snr[mi,cvi,angi,:],c_heights,label=r"m=%1.2f $\mu$g"%(c_masses[mi]))
    plt.legend()
    plt.title("CABMOD za=%1.0f$^{\circ}$"%(float(c_angles[angi])))

    plt.ylim([70,130])
    plt.xlim([-100,60])
    plt.xlabel("SNR (dB)")
    plt.ylabel("Height (km)")
    #    plt.hist(n.log10(r["mass"][gidx0]),bins=n.linspace(-11,-6,num=50))
    #   plt.xlabel("log10(mass) kg")
    plt.tight_layout()
 
    plt.savefig("maarsy_comparison_%03d.png"%(this_vel))
#    plt.close()
    plt.show()
