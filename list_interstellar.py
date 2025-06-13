"""

mpirun -np 6 python orbit_det_combined.py \
    ~/data/jpl_eph/de430t.bsp ./results/combined ../geminids2022/combined_20221212.h5

Runs orbit determination
- Uses Rebound to propagate orbit backwards to
  - outside Earth's hill sphere
  - and then even further back by 10 years
  - includes perturbations by all planets and the moon
  - No EM interactions (PR drag, radiation pressure etc)
- Saves states, Kepler elements in specified frame, Radiant in specified frame
- Monte-Carlo sampling of estimation errors from 
  initial position, velocity, ballistic coeff covariance matrix.
- Sample variance estimation

- J2000 means heliocentric mean ecliptic for people working with meteors
(even through it normally means ICRS)
"""

import argparse
import pathlib

from tqdm import tqdm
import h5py
from astropy.time import Time, TimeDelta
import numpy as np
import scipy.stats as st

import dasst
import pyant
import maarsy_config as mc
import matplotlib.pyplot as plt

from mpi4py import MPI
import numpy as n

import kep2radiant as k2r
    
if __name__ == "__main__":
    import glob
    import sys
    ho=h5py.File("interstellar/kresaks.h5","w")    
    h=h5py.File("interstellar/file_list.h5","r")
    fn=h["filename"][()]
    h.close()
    #print(sys.argv[1])
    ikeps=[]

    a_elong=[]
    a_elong_s=[]    
    a_vg=[]
    a_vg_s=[]
    a_fn=[]

    for fi in range(len(fn)):
        fname=fn[fi].decode("utf-8")
        print(fname)
        h=h5py.File(fname,"r")
        print(h.keys())
        print("kepler" in h.keys())
        if "kepler_epoch_unix" not in h.keys():
            continue
        #keps_o=h["kepler"][()]
        keps=h["kepler_sample"][()]

        kept0=h["kepler_epoch_unix"][()]
        slons_s=[]
        slats_s=[]
        elong_s=[]
        vg_s=[]
        for i in range(keps.shape[1]):
            slon,slat,vg=k2r.get_radiant2(keps[:,i],kept0)
            slon=180*n.angle(n.exp(1j*slon)*n.exp(-1j*n.pi/2))/n.pi
            slat=180*slat/n.pi
            u_apex=n.array([n.cos(-n.pi*90/180.0)*n.cos(n.pi*0/180),n.sin(-n.pi*90/180.0)*n.cos(n.pi*0/180),n.sin(n.pi*0/180)])

            u_meteor_u = n.cos(n.pi*slon/180)*n.cos(n.pi*slat/180)
            u_meteor_v = n.sin(n.pi*slon/180)*n.cos(n.pi*slat/180)
            u_meteor_z = n.sin(n.pi*slat/180)
            elong=180*n.arccos(u_meteor_u*u_apex[0]+u_meteor_v*u_apex[1]+u_meteor_z*u_apex[2])/n.pi
            slons_s.append(slon)
            slats_s.append(slat)
            vg_s.append(vg)
            elong_s.append(elong)
        a_elong.append(n.mean(elong_s))
        a_elong_s.append(n.std(elong_s))
        a_vg.append(n.mean(vg_s))
        a_vg_s.append(n.std(vg_s))
        
        keps_mu=np.mean(keps,axis=1)
        keps_std=np.std(keps,axis=1)
        print("e=%1.3f+/-%1.3f elong=%1.2f elong_std=%1.2f vg=%1.2f vg_s=%1.2f"%(keps_mu[1],3*keps_std[1],n.mean(elong_s),n.std(elong_s),n.mean(vg_s)/1e3,n.std(vg_s)/1e3))
        if keps_mu[1]-3*keps_std[1]>1:
            ikeps.append(keps_mu)
 #       print(keps_o)     
        print(keps_mu)
        print(keps_std)
        h.close()
    ho["elong"]=a_elong
    ho["elong_std"]=a_elong_s
    ho["vg"]=a_vg
    ho["vg_std"]=a_vg_s
    ho.close()
    ikeps=np.array(ikeps)
    
#    plt.plot(a_vg,a_elong,".")
    plt.errorbar(a_vg,a_elong,xerr=a_vg_s,yerr=a_elong_s,fmt=".")
    plt.show()
        
