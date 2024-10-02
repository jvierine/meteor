import level2_keps as l2k
import numpy as n
import matplotlib.pyplot as plt
import h5py
import plot_keps_art as ka
import kep2cart as k2c
import showers_list as sl
import scipy.constants as c

s=sl.iau_showers()

gem_kep=s.showers["GEM"]["keps"]

# get level 2 data with keplerians and other info
r=l2k.merge_keps()
keps=r["keps"]


idx=n.where( ((keps[:,0]-gem_kep[0])**2.0 < (0.2*c.au)**2.0) &
             ((keps[:,1]-gem_kep[1])**2.0 < 0.2**2.0) &
             ((n.angle(n.exp(1j*n.pi*keps[:,2]/180)*n.exp(-1j*n.pi*gem_kep[2]/180)))**2.0 < (n.pi*10/180)**2.0) &
             ((n.angle(n.exp(1j*n.pi*keps[:,3]/180)*n.exp(-1j*n.pi*gem_kep[3]/180))**2.0 < (n.pi*30/180)**2.0)) &
            ((n.angle(n.exp(1j*n.pi*keps[:,4]/180)*n.exp(-1j*n.pi*gem_kep[4]/180))**2.0 < (n.pi*30/180)**2.0)))[0]
idx=n.arange(keps.shape[0])
print("%d geminids"%(len(idx)))

if False:
    plt.hist(r["bc"][idx],bins=100)
    plt.show()
    plt.hist(r["rcs"][idx],bins=100)
    plt.show()

    plt.hist(n.log10(keps[:,0]/c.au),bins=100)
    plt.show()
#k2c.plot_orbits(keps[idx,:],bcs=r["bc"][idx],use_bcs=True,alpha=0.05, savefig=False, fname="tmp.png")
ka.pltkeps2(keps[idx,:],col=n.log10(keps[idx,0]/c.au),vmin=-0.2,vmax=1.5,a=0.02,cmap="turbo")
ka.pltkeps2(keps[idx,:],col=r["rcs"][idx],vmin=-45,vmax=-15,a=0.02,cmap="turbo")
ka.pltkeps2(keps[idx,:],col=r["bc"][idx],vmin=-2,vmax=-0.5,a=0.02,cmap="turbo")

