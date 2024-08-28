import glob
import matplotlib.pyplot as plt
plt.style.use('dark_background')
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

def shower_search(keps):
    nsamp=4
    orb1=pyorb.Orbit(M0=pyorb.M_sol, degrees=True)
    orb1.allocate(nsamp)
    orb2=pyorb.Orbit(M0=pyorb.M_sol, degrees=True)
    orb2.allocate(nsamp)

    nu=n.linspace(0,360,num=nsamp)

#    orb = pyorb.Orbit(M0 = pyorb.M_sol, num=0)
 #   orb.add(num=2,
  #          a=keps[0:100001,0],
   #         e=keps[0:100001,1],
    #        i=keps[0:100001,2],
     #       omega=keps[0:100001,3],
      #      Omega=keps[0:100001,4],
       #     anom=n.repeat(0,100001))
    

    

    def delta_E(orb1,orb2):
        """ 
           How much orbital averaged kinetic energy is need to align velocities. normalized to kinetic energy of object1  
        """
        return(n.sum((orb1.vx-orb2.vx)**2.0/orb1.vx**2.0 + (orb1.vy-orb2.vy)**2.0/orb1.vy**2.0 + (orb1.vz-orb2.vz)**2.0/orb1.vz**2.0))

    nmet=keps.shape[0]

    for i in range(nmet):
        besti=[0,0]
        best=1e99

        orb1.update(a=keps[i,0],e=keps[i,1],i=keps[i,2],omega=keps[i,3],Omega=keps[i,4],anom=nu)
        for j in range(nmet):
            if i != j:
                #print(j)
                orb2.update(a=keps[j,0],e=keps[j,1],i=keps[j,2],omega=keps[j,3],Omega=keps[j,4],anom=nu)
                dE=delta_E(orb1,orb2)
                if n.log10(dE) < best:
                    best=n.log10(dE)
                    besti=[i,j]
                    print(keps[i,:])
                    print(keps[j,:])
                    print(n.log10(dE))
        idx=n.array([besti[0],besti[1]],dtype=int)
        kep2cart.plot_orbits(keps[idx,:],alpha=1)
#    plt.scatter(orb.x[0:10000],orb.y[0:10000],c=n.log10(n.abs(dE)),cmap="turbo")
 #   plt.plot(orb.x[10000],orb.y[10000],"x",color="white")
  #  plt.colorbar()
   # plt.show()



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

shower_search(keps)