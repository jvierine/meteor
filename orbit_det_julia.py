"""

   Orbit determination by sampling the measurement error covariance in cartesian space

"""
import argparse
import pathlib

from tqdm import tqdm
import h5py
from astropy.time import Time, TimeDelta
import numpy as np
import numpy as n
import scipy.stats as st
import glob
import traceback

import dasst
import pyant
#import maarsy_config as mc
import msis_trajectory as mtr
import scipy.constants as c

from mpi4py import MPI
import time
import maarsy_config as mc

comm = MPI.COMM_WORLD
size = comm.Get_size()
rank = comm.Get_rank()


def generate_model_sample(mu, cov, num):
    return st.multivariate_normal.rvs(mean=mu, cov=cov, size=num).T

def angle_diff(a0,a1):
    return(180*n.angle(n.exp(1j*n.pi*a0/180)*n.exp(-1j*n.pi*a1/180))/n.pi)

def od_file(fname="",n_samps=1, extrapolate_atmospheric_entry=True, n_samples=100):
    cpu_t0=time.time()
    h=h5py.File(fname,"r")
    # best fit parameters for the atmospheric ballistic trajectoryq
    if "msis_xhat" not in h.keys():
        print("no fit found. ignoring %s"%(fname))
        h.close()
        return
    # is do_orbit flag set? This is only set, if filter_insteresting.py  (yes, it is misspelled)
    if "do_orbit" not in h.keys():
        print("no filtering info found, do filter_insteresting.py %s"%(fname))
        h.close()
        return
    if h["do_orbit"][()] == False:
        print("bad event, ignoring %s"%(fname))
        h.close()
        return

    # determine the reference frames to output the keplerian orbits
    kepler_out_frame = ["ICRS", "HeliocentricMeanEcliptic"]
    # the meteor radiant
    radiant_out_frame = ["GCRS", "GeocentricMeanEcliptic"]

    # get the antenna position for observer centric coordinates -> ecef conversion
    params = pyant.parameters_of_radar("maarsy")
    # station position
    st_ecef = dasst.frames.geodetic_to_ITRS(
        mc.coords["lat"], mc.coords["lon"], mc.coords["alt"], degrees=True
    )

    # best fit parameters for atmospheric trajectory fit
    xhat=h["msis_xhat"][()]
    
    # the covariance matrix of the ballistic trajectory fit
    C=h["msis_cov"][()]

    # rotate the enu to ecef
    rot_mat = dasst.frames.enu_to_ecef(mc.coords["lat"], mc.coords["lon"], degrees=True)
    
    kernel = "./daniel/de430.bsp"
    #rot_mat = dasst.frames.enu_to_ecef(mc.coords["lat"], mc.coords["lon"], degrees=True)
    
    states=np.zeros([6,1])
    keps=np.zeros(6)

    # monte-carlo
    kep_samples=np.zeros([n_samples, 6])
    kep_epochs=np.zeros(n_samples)
    for i in range(n_samples):

        if extrapolate_atmospheric_entry:
            # atmospheric drag propagator to propagate from initial detection to above atmosphere
            mt=mtr.msis_trajectory(mc.coords["lat"],mc.coords["lon"],mc.coords["alt"])
            # set msis date to observation time
            mt.set_date_unix(h["t0"][()])

            # add random noise to the cartesian initial state
            if i!=0:
                xhat2=np.copy(xhat)+np.random.multivariate_normal(np.zeros(7), C)
            else:
                # no uncertainty sampling for first sample
                xhat2=np.copy(xhat)
#            print(xhat2)

            rtm,rp,rv,ru0=mt.reverse_model(xhat2[0:3],xhat2[3:6],xhat2[6])#=msis_trajectory(mc.coords["lat"],mc.coords["lon"],mc.coords["alt"])
            # how much to propagate to get above atmosphere before t0
            rtmax=rtm[-1]
            # initial position above atmosphere
            rtpos0=rp[-1,:]
    #        print("rtpos0",rtpos0)
            # initial velocity above atmosphere
            rtvel0=rv[-1]*ru0

            states[0:3,0]=rtpos0#xhat[0:6]
            states[3:6,0]=rtvel0#xhat[0:6]

            # time at above atmosphere
            epoch_time=h["t0"][()]+rtmax
            epoch = Time(epoch_time, scale="utc", format="unix")

        else:
            if i!=0:
                # no atmospheric modeling, just use initial detection velocity
                xhat2=np.copy(xhat)
            else:
                xhat2=np.copy(xhat)+np.random.multivariate_normal(np.zeros(7), C)
                
            # xhat[0:3] initial position
            # xhat[3:6] initial velocity
            # xhat[6] A/m ratio
            states[0:6,0]=xhat2[0:6]

            # time at above atmosphere
            epoch_time=h["t0"][()]
            epoch = Time(epoch_time, scale="utc", format="unix")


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
            max_t=7 * 24 * 3600.0,                 # 7 days back for each 
            settings=None,
            progress_bar=False,
        )
        results_hat["t"] = results_hat["t"].sec    # astropy time delta, seconds since epoch
        keps[0:6]=results_hat["kepler_HeliocentricMeanEcliptic"][:,-1,0]
        keps[0]=keps[0]/c.au

        kep_samples[i,:]=results_hat["kepler_HeliocentricMeanEcliptic"][:,-1,0]
        kep_epochs[i]=epoch_time+results_hat["t"][-1]
#        print("Kepler e=%1.2f"%(keps[1]))
#        print(keps[0:6])
        
    # close file
    h.close()
    h=h5py.File(fname,"a")
#    print("saving as new keys into data file")
    if "kepler_samples" in h.keys():
        del h["kepler_samples"]
    if "kepler_epochs" in h.keys():
        del h["kepler_epochs"]
    # 2\sigma (95/100 samples have e>1)
    h["kepler_samples"]=kep_samples
    h["kepler_epochs"]=kep_epochs
    h.close()
    cpu_t1=time.time()
    print("%s cpu time %1.2f seconds"%(fname,cpu_t1-cpu_t0))
    return(kep_samples,kep_epochs)
        


if __name__ == "__main__":
    import h5py
    h=h5py.File("data/maarsy_dataset.h5","r")
    eid=h["event_id"][()]
    kep=h["kepler"][()]
    idx=n.where(kep[:,1]>1)[0]
    for i in range(rank,len(idx),size):
        fname=eid[idx[i]]
        hc=h5py.File(fname,"r")
        print(fname)
        if "above_atmos_state" in hc.keys():
            # this is state vector (position and velocity) extrapolated to above the atmosphere
            a_xhat=hc["above_atmos_state"][()]
            # this is state vector (position and velocity) at initial detection
            xhat=hc["msis_xhat"][()]
            v0=n.linalg.norm(xhat[3:6])
            delta_v=n.linalg.norm(xhat[3:6])-n.linalg.norm(a_xhat[3:6])
            rel_dv=n.abs((delta_v/v0))
            hc.close()
            print("relative delta v %1.2f (percent)"%(rel_dv*100))
            if rel_dv < 0.1:
                # obtain samples of meteor orbits, reported in keplerian elements (ICRS) with epoch times (unix seconds)
                keplerians,keplerian_epochs=od_file(fname=fname,extrapolate_atmospheric_entry=True, n_samples=100)

        else:
            print("no above_atmos_state in file!!!")
            hc.close()
        
