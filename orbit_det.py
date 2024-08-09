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

from mpi4py import MPI

comm = MPI.COMM_WORLD
size = comm.Get_size()
rank = comm.Get_rank()


def generate_model_sample(mu, cov, num):
    return st.multivariate_normal.rvs(mean=mu, cov=cov, size=num).T

def od_file(fname="",n_samps=1):
    h=h5py.File(fname,"r")
    if "msis_xhat" not in h.keys():
        print("no fit found. ignoring %s"%(fname))
        h.close()
        return
    if "do_orbit" not in h.keys():
        print("no filtering info found, do filter_insteresting.py %s"%(fname))
        h.close()
        return
    if h["do_orbit"][()] == False:
        print("bad event, ignoring %s"%(fname))
        h.close()
        return
        
        

    kepler_out_frame = ["ICRS", "HeliocentricMeanEcliptic"]
    radiant_out_frame = ["GCRS", "GeocentricMeanEcliptic"]

    params = pyant.parameters_of_radar("maarsy")
    # station position
    st_ecef = dasst.frames.geodetic_to_ITRS(
        mc.coords["lat"], mc.coords["lon"], mc.coords["alt"], degrees=True
    )

    xhat=h["msis_xhat"][()]
    C=h["msis_cov"][()]
    rot_mat = dasst.frames.enu_to_ecef(mc.coords["lat"], mc.coords["lon"], degrees=True)
    
    kernel = "./daniel/de430.bsp"
    epoch = Time(h["t0"][()], scale="utc", format="unix")
    print(epoch)
    rot_mat = dasst.frames.enu_to_ecef(mc.coords["lat"], mc.coords["lon"], degrees=True)
    
    states=np.zeros([6,1])
    n_samps=1
    keps=np.zeros([6,n_samps])
    for i in range(n_samps):
        if n_samps == 1:
            xhat2=np.copy(xhat)
        else:
            xhat2=np.copy(xhat)+np.random.multivariate_normal(np.zeros(7), C)
            
        states[:,0]=xhat2[0:6]

        # rotate and translate to itrs (ecef)
        states_ecef_hat = states[:,0].copy()
        states_ecef_hat.shape = (6, 1)
    
        states_ecef_hat[:3, :] = rot_mat @ states[:3, :]
        states_ecef_hat[:3, :] = states_ecef_hat[:3, :] + st_ecef[:, None]
        states_ecef_hat[3:, :] = rot_mat @ states_ecef_hat[3:, :]
    
        # orbit determination with rebound
        results_hat = dasst.orbit_determination.rebound_od(
            states_ecef_hat,
            epoch,
            kernel,  #
            kepler_out_frame=kepler_out_frame,     # frame that you want orbit elements in
            radiant_out_frame=radiant_out_frame,   # frame that you want orbit elements in
            termination_check=True,                # do we stop propagation once at sun-earth hill sphere
            dt=10.0,                               #
            max_t=7 * 24 * 3600.0,                 #
            settings=None,
            progress_bar=False,
        )
        results_hat["t"] = results_hat["t"].sec    # astropy time delta, seconds since epoch
        print(results_hat["t"][-1])
        print(results_hat["kepler_HeliocentricMeanEcliptic"].shape)
        print("Kepler")
        keps[0:6,i]=results_hat["kepler_HeliocentricMeanEcliptic"][:,-1,0]
        
        #    for key in results_hat:
 #       print(key)

 #df_chain = pd.DataFrame(kepler.T, columns=["a", "e", "inc", "omega", "Omega", "nu"])
    h.close()
    h=h5py.File(fname,"a")
    if "kepler" in h.keys():
        del h["kepler"]
    h["kepler"]=keps
    h.close()

if __name__ == "__main__":
    import glob

    fl=glob.glob("%s/2*.h5"%(mc.data_path))
    fl.sort()
    for fi in range(rank,len(fl),size):
        print(fl[fi])
        try:
            od_file(fname=fl[fi])
        except:
            traceback.print_exc()
                
#    fl = glob.glob("/mnt/data/juha/maarsy/2016/1*/*.h5")
 #   fl.sort()
  #  for fi in range(rank,len(fl),size):
   #     od_file(fname=fl[fi])
        
