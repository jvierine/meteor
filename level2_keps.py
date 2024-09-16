import glob
import matplotlib.pyplot as plt
plt.style.use('dark_background')
import h5py
import numpy as n
import os
import scipy.constants as c
import sys
import plot_keps_art as ka
import showers_list as sl
import dynamic_dist as dd
import kep2cart

def merge_keps(fnames=[]):
    s=sl.iau_showers(verbose=True)
    print(s.showers["GEM"]["keps"])

    if len(fnames) == 0:
        print("list of kep_collect.h5 files. trying default")
        fnames=glob.glob("data/2*/*/kep_collect.h5")
    ho=h5py.File(fnames[0],"r")
    t0s=ho["t0"][()]
    keps=ho["kepler"][()]
    kep_std=ho["kepler_std"][()]
    bc=n.log10(ho["bc"][()])
    rcs=10.0*n.log10(ho["rcs"][()])
    vels=ho["vels"][()]
    h0=ho["h0"][()]
    fn=ho["fn"][()]
    path_length=ho["path_length"][()]/1e3
    ho.close()

    for di in range(1,len(fnames)):
        ho=h5py.File(fnames[di],"r")
        t0s=n.concatenate((t0s,ho["t0"][()]))
        keps=n.vstack((keps,ho["kepler"][()]))
        kep_std=n.vstack((kep_std,ho["kepler_std"][()]))
        bc=n.concatenate((bc,n.log10(ho["bc"][()])))
        rcs=n.concatenate((rcs,10.0*n.log10(ho["rcs"][()])))
        vels=n.concatenate((vels,ho["vels"][()]))
        h0=n.concatenate((h0,ho["h0"][()]))
        fn=n.concatenate((fn,ho["fn"][()]))
        path_length=n.concatenate((path_length,ho["path_length"][()]/1e3))    
        ho.close()

    dm=dd.energy_dist(keps)
    dE=dm.delta_E(s.showers["GEM"]["keps"])

    q=keps[:,0]*(1-keps[:,1])/c.au
    print("found %d orbits"%(keps.shape[0]))
    return({
        "keps":keps,
        "q":q,
        "rcs":rcs,
        "bc":bc,
        "h0":h0,
        "fn":fn,
        "path_length":path_length,
        "keps_std":kep_std,
        "t0":t0s,
        "vg":vels,
        "gem_dist":dE
    })


if __name__ == "__main__":
    r=merge_keps()
    idx=n.where(r["gem_dist"] < 0.1)[0]
    print(len(idx))
#    plt.hist(n.log10(r["gem_dist"]),bins=100)
 #   plt.show()
    ka.pltkeps2(r["keps"][idx,:],col=r["rcs"][idx],vmin=-50,vmax=0,a=1,cmap="plasma")
    kep2cart.plot_orbits(r["keps"][idx],bcs=r["bc"][idx],use_bcs=True,alpha=0.05, savefig=False, fname="tmp.png")

    ka.pltkeps2(r["keps"][idx,:],col=r["bc"][idx],vmin=-1,vmax=0,a=1,cmap="plasma")
