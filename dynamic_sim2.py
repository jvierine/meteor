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
sh=sl.iau_showers()

def shower_search(keps,vels,t0s):
    nsamp=6
    orbs=[]
    nu=n.linspace(0,360,num=nsamp)

    for i in range(nsamp):
        orb=pyorb.Orbit(M0=pyorb.M_sol, degrees=True ,type="true")
        orb.allocate(keps.shape[0])
        orb.update(a=keps[:,0],e=keps[:,1],i=keps[:,2],omega=keps[:,3],Omega=keps[:,4],anom=n.repeat(nu[i],keps.shape[0]))
        orbs.append(orb)

    def delta_E(orbs,i,idx,nsamp=nsamp):
        """ 
           How much normalized orbit-averaged energy is need to align two orbits. 
           Normalized by orbit i, compared with all other orbits. 
           Orbit average done with nsamp samples over 0..2\pi
        """
        dE=n.zeros(len(idx),dtype=n.float32)
        for j in range(nsamp):
            #r = n.sqrt(orbs[j].x[idx]**2.0 + orbs[j].y[idx]**2.0 + orbs[j].z[idx]**2.0)
            #r0 = n.sqrt(orbs[j].x[i]**2.0 + orbs[j].y[i]**2.0 + orbs[j].z[i]**2.0)
            # potential energy difference (relative to r0)
            #dE += n.abs(r0/r - 1)/nsamp
            # kinetic energy difference 
            dE += 0.5*((orbs[j].vx[i]-orbs[j].vx[idx])**2.0/orbs[j].vx[i]**2.0 + 
                       (orbs[j].vy[i]-orbs[j].vy[idx])**2.0/orbs[j].vy[i]**2.0 + 
                       (orbs[j].vz[i]-orbs[j].vz[idx])**2.0/orbs[j].vz[i]**2.0)/nsamp


            
        return(dE)

    nmet=keps.shape[0]
    dEs=n.zeros(nmet,dtype=n.float32)
    min_dEs=n.zeros(nmet,dtype=n.float32)
    dEs[:]=n.nan
    min_dEs[:]=n.nan
    all_idx = n.arange(keps.shape[0])
    for i in all_idx:
        """
        Go through meteors one by one. Look for meteors that match dynamically to meteor i.
        """
        dE=delta_E(orbs,i,all_idx)
        N=len(n.where(dE<0.2)[0])
#        dEs.append(N)
        dE[i]=1e99
        dEs[i]=N
        min_dEs[i]=n.min(dE)
#        mdE=n.min(dE)
 #       min_dEs.append(mdE)
        print("%d/%d N %d best dE %1.2f"%(i,keps.shape[0],N,min_dEs[i]))

        if i%1000 == 1:
            ho=h5py.File("dynamic_clusters2.h5","w")
            ho["keps"]=keps
            ho["bc"]=bc
            ho["N"]=dEs
            ho["min_dE"]=min_dEs
            ho["t0"]=t0s
            ho.close()


    ho=h5py.File("dynamic_clusters2.h5","w")
    ho["keps"]=keps
    ho["bc"]=bc
    ho["N"]=dEs
    ho["min_dE"]=min_dEs
    ho["t0"]=t0s
    ho.close()
    
#    plt.hist(n.log10(dEs),bins=100)
 #   plt.xlabel(r"$\log_{10}\left(\langle \Delta E_k / E_k \rangle\right)$")
  #  plt.show()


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
