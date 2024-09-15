import glob
import matplotlib.pyplot as plt
#plt.style.use('dark_background')
import h5py
import numpy as n
#import radiant_calc as rc
import maarsy_config as mc
import os
import scipy.constants as c
import sys

import showers_list as sl
import kep2cart
import pyorb
import dasst.functions.d_criteria

sh=sl.iau_showers()

def shower_search(keps,vels,t0s):
    # making about 500000 pyorb objects...
    orb=pyorb.Orbit(M0=1,
                    G=pyorb.get_G(length='AU', mass='Msol', time='y'),
                    degrees=True,
                    type="true")
    
    orb.allocate(keps.shape[0])
    orb.update(a=keps[:,0]/pyorb.AU,e=keps[:,1],i=keps[:,2],omega=keps[:,3],Omega=keps[:,4],anom=keps[:,5])
    
    orb0=pyorb.Orbit(M0=1,
                     G=pyorb.get_G(length='AU', mass='Msol', time='y'),
                     degrees=True,
                     type="true")
    
    orb0.allocate(keps.shape[0])
    orb0.update(a=keps[:,0]/pyorb.AU,e=keps[:,1],i=keps[:,2],omega=keps[:,3],Omega=keps[:,4],anom=keps[:,5])


    def fast_DSH(i):
        idx=n.arange(keps.shape[0])
        orb0.update(a=keps[i,0]/pyorb.AU,
                    e=keps[i,1],
                    i=keps[i,2],
                    omega=keps[i,3],
                    Omega=keps[i,4],
                    anom=keps[i,5])
        
        # compare keps[i,:] with all other keps[:,:]
        dsh=dasst.functions.d_criteria.D_SH(orb0,orb)
        return(dsh)

    N=n.zeros(keps.shape[0],dtype=n.float32)
    for i in range(keps.shape[0]):
        DSH=fast_DSH(i)
        N[i]=len(n.where(DSH < 0.05)[0])
        DSH[i]=n.nan
        print("N %d min %1.2f"%(N[i],n.nanmin(DSH)))
        if False:
            plt.hist(DSH,bins=n.linspace(0,1,num=100))
            plt.show()
        if i%1000 == 1:
            ho=h5py.File("dsh.h5","w")
            ho["keps"]=keps
            ho["N"]=N
            ho.close()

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

shower_search(keps,vels,t0s)
