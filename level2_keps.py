import glob
import matplotlib.pyplot as plt
#plt.style.use('dark_background')
import h5py
import numpy as n
import os
import scipy.constants as c
import sys
#import plot_keps_art as ka
#import showers_list as sl
#import dynamic_dist as dd
#import kep2cart

def merge_keps(fnames=[],data_dir="./data"):
    #s=sl.iau_showers(verbose=True)
    #print(s.showers["GEM"]["keps"])

    if len(fnames) == 0:
        print("list of kep_collect.h5 files. trying default")
        fnames=glob.glob("%s/2*/*/kep_collect.h5"%(data_dir))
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
    zenith_angle=ho["zenith_angle"][()]
    ho.close()

    for di in range(1,len(fnames)):
        print(fnames[di])
        ho=h5py.File(fnames[di],"r")
        if "t0" not in ho.keys() or len(ho["t0"][()]) == 0:
            continue
        t0s=n.concatenate((t0s,ho["t0"][()]))
        keps=n.vstack((keps,ho["kepler"][()]))
        kep_std=n.vstack((kep_std,ho["kepler_std"][()]))
        bc=n.concatenate((bc,n.log10(ho["bc"][()])))
        rcs=n.concatenate((rcs,10.0*n.log10(ho["rcs"][()])))
        vels=n.concatenate((vels,ho["vels"][()]))
        h0=n.concatenate((h0,ho["h0"][()]))
        fn=n.concatenate((fn,ho["fn"][()]))
        path_length=n.concatenate((path_length,ho["path_length"][()]/1e3))
        zenith_angle=n.concatenate((zenith_angle,ho["zenith_angle"][()]))
        ho.close()

#    dm=dd.energy_dist(keps)
 #   dE=dm.delta_E(s.showers["GEM"]["keps"])

    q=keps[:,0]*(1-keps[:,1])/c.au

    # Tisserand parameter (Jupiter)
    T = (5.2/(keps[:,0]/c.au)) + 2.0*n.cos(n.pi*keps[:,2]/180)*n.sqrt( ((keps[:,0]/c.au)/5.2)*(1-keps[:,1]**2.0) )

    
    print("found %d orbits"%(keps.shape[0]))
    return({
        "keps":keps,
        "q":q,
        "rcs":rcs,
        "bc":bc,
        "h0":h0,
        "fn":fn,
        "path_length":path_length,
        "zenith_angle":zenith_angle,
        "Tisserand": T,
        "keps_std": kep_std,
        "t0":t0s,
        "vg":vels
    })


if __name__ == "__main__":
    r=merge_keps()

    print("found %d meteor orbits in catalogue"%(r["keps"].shape[0]))
    
