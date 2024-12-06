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


    
if __name__ == "__main__":
    import glob
    import sys
    h=h5py.File("interstellar/file_list.h5","r")
    fn=h["filename"][()]
    h.close()
    #print(sys.argv[1])
    ikeps=[]

    for fi in range(len(fn)):
        fname=fn[fi].decode("utf-8")
        print(fname)
        h=h5py.File(fname,"r")
        print("kepler" in h.keys())
        #keps_o=h["kepler"][()]
        keps=h["kepler_sample"][()]
        keps_mu=np.mean(keps,axis=1)
        keps_std=np.std(keps,axis=1)
        print("e=%1.3f+/-%1.3f"%(keps_mu[1],3*keps_std[1]))
        if keps_mu[1]-3*keps_std[1]>1:
            ikeps.append(keps_mu)
 #       print(keps_o)     
        print(keps_mu)
        print(keps_std)
        h.close()
    ikeps=np.array(ikeps)
    plt.plot(ikeps[:,4],ikeps[:,2],".")
    plt.show()
    plt.hist(ikeps[:,1])
    plt.show()

        
