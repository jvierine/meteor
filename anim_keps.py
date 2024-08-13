import glob
#import matplotlib.pyplot as plt
import h5py
import numpy as n
import radiant_calc as rc
import maarsy_config as mc
import os
import scipy.constants as c
import sys
import kep2cart



               

from sklearn.cluster import DBSCAN

dirnames=sys.argv[1].split(",")
if len(dirnames) == 0:
    exit("provide dir")
ho=h5py.File("%s/kep_collect.h5"%(dirnames[0]),"r")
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

for di in range(1,len(dirnames)):
    ho=h5py.File("%s/kep_collect.h5"%(dirnames[di]),"r")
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
    
q=keps[:,0]*(1-keps[:,1])/c.au


gidx=n.arange(len(t0s))

print(len(gidx))

t0s=t0s[gidx]
keps=keps[gidx,:]
kep_std=kep_std[gidx,:]
bc=bc[gidx]
rcs=rcs[gidx]
vels=vels[gidx]
h0=h0[gidx]
fn=fn[gidx]
path_length=path_length[gidx]
q=q[gidx]


kep2cart.animate_orbits(keps,t0s)
