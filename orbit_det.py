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
import numpy as n
import scipy.stats as st
import glob
import traceback

import dasst
import pyant
import maarsy_config as mc
import msis_trajectory as mtr
import scipy.constants as c

from mpi4py import MPI

comm = MPI.COMM_WORLD
size = comm.Get_size()
rank = comm.Get_rank()


def generate_model_sample(mu, cov, num):
    return st.multivariate_normal.rvs(mean=mu, cov=cov, size=num).T

def angle_diff(a0,a1):
    return(180*n.angle(n.exp(1j*n.pi*a0/180)*n.exp(-1j*n.pi*a1/180))/n.pi)

def od_file(fname="",n_samps=1, extrapolate_atmospheric_entry=True):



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

    #print("orbit det")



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
    #print(epoch)
    rot_mat = dasst.frames.enu_to_ecef(mc.coords["lat"], mc.coords["lon"], degrees=True)
    
    states=np.zeros([6,1])
    keps=np.zeros(6)

    if extrapolate_atmospheric_entry:
        # atmospheric drag propagator to propagate from initial detection to above atmosphere
        mt=mtr.msis_trajectory(mc.coords["lat"],mc.coords["lon"],mc.coords["alt"])  
        mt.set_date_unix(h["t0"][()])
        rtm,rp,rv,ru0=mt.reverse_model(xhat[0:3],xhat[3:6],xhat[6])#=msis_trajectory(mc.coords["lat"],mc.coords["lon"],mc.coords["alt"])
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
        epoch = Time(h["t0"][()]+rtmax, scale="utc", format="unix")

    else:
        # no atmospheric modeling, just use initial detection velocity
        states[0:6,0]=xhat[0:6]

        # time at above atmosphere
        epoch = Time(h["t0"][()], scale="utc", format="unix")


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
    #print(results_hat["t"][-1])
    #print(results_hat["kepler_HeliocentricMeanEcliptic"].shape)
  
    keps[0:6]=results_hat["kepler_HeliocentricMeanEcliptic"][:,-1,0]
    keps[0]=keps[0]/c.au




    # I need to store these keys too...
    #ra_orb_ecliptic = hf["radiant_orbit_ra_GeocentricMeanEcliptic"][()]
    #dec_orb_ecliptic = hf["radiant_orbit_dec_GeocentricMeanEcliptic"][()]
    #slon = hf["radiant_sun_GCRS"][()]
    #print(results_hat.keys())

    # linearized error calculations
    dxs=n.array([100,100,100,100,100,100,0.01*xhat[6]])
    J=np.zeros([6,7])
    #print(rtmax)
    for i in range(7):
        # FIX!!! perturb initial detection,
        xhatp = n.copy(xhat)
        xhatp[i]+=dxs[i]
        statesp=np.zeros([6,1])

        if extrapolate_atmospheric_entry:
            # terminate atmospheric propagator after same amount of time, not based on height
            rtmp,rpp,rvp,ru0p=mt.reverse_model(xhatp[0:3],xhatp[3:6],xhatp[6],max_t=n.abs(rtmax),max_height=200e3)#=msis_trajectory(mc.coords["lat"],mc.coords["lon"],mc.coords["alt"])
            #print(rtmp)
            if rtmp[-1] != rtmax:
                print("not the same time in atmospheric propagator!")
                exit(0)
            # how much to propagate to get above atmosphere before t0
            #rtmaxp=rtmp[-1]
            # initial position above atmosphere
            rtpos0p=rpp[-1,:]
            # initial velocity above atmosphere
            rtvel0p=rvp[-1]*ru0p
            statesp[0:3,0]=rtpos0p#xhat[0:6]
            statesp[3:6,0]=rtvel0p#xhat[0:6]
        else:
            statesp[0:6,0]=xhatp[0:6]

        # rotate and translate to itrs (ecef)
        states_ecef_hatp = statesp[:,0].copy()
        states_ecef_hatp.shape = (6, 1)
    
        states_ecef_hatp[:3, :] = rot_mat @ statesp[:3, :]
        states_ecef_hatp[:3, :] = states_ecef_hatp[:3, :] + st_ecef[:, None]
        states_ecef_hatp[3:, :] = rot_mat @ states_ecef_hatp[3:, :]
        #states_ecef_hat_dx[i]+=

        # orbit determination with rebound
        results_hat_dx = dasst.orbit_determination.rebound_od(
            states_ecef_hatp,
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
        results_hat_dx["t"] = results_hat_dx["t"].sec    # astropy time delta, seconds since epoch
        keps_dx=results_hat_dx["kepler_HeliocentricMeanEcliptic"][:,-1,0]
        keps_dx[0]=keps_dx[0]/c.au
        # unwrap 360 deg!!!
        # normalize semi-major axis to au!!!
        J[0,i]=(keps_dx[0]-keps[0])/dxs[i]
        J[1,i]=(keps_dx[1]-keps[1])/dxs[i]
        J[2,i]=(keps_dx[2]-keps[2])/dxs[i]
        # unwrap angle difference!
        J[3,i]=angle_diff(keps_dx[3],keps[3])/dxs[i]
        J[4,i]=angle_diff(keps_dx[4],keps[4])/dxs[i]
        J[5,i]=angle_diff(keps_dx[5],keps[5])/dxs[i]
    #
    #print("J")
    #print(J)

    # x_kep = f(x_obs_ml) + J (x_obs_ml-x_obs) + J xi_err
    # pos, vel, ballistic coefficient
    # J 6x7 (x,y,z,vx,vy,vz,bc)
    # 
    # x_obs \in R^{7x1}
    # x_kep x_kep^T \in R^{6x6}
    #
    # Sigma_obs = E xi_err xi_err^T
    # 
    # \Sigma_kep = J \langle xi_err xi_err^T \rangle J^T = J \Sigma_obs J^T
    # 
    # take into account the uncertainty of the initial detection for the keplerian elements.
    # 
    kep_cov=np.dot(np.dot(J,C),J.T)
    print("Kepler q=%1.2f"%(keps[0]*(1-keps[1])))
    print(keps[0:6])

    print("kepcov")
    print(np.sqrt(np.diag(kep_cov)))

    h.close()
    h=h5py.File(fname,"a")
    if extrapolate_atmospheric_entry:
        if "above_atmos_kepler" in h.keys():
            del h["above_atmos_kepler"]
        h["above_atmos_kepler"]=keps
        if "above_atmos_kepler_cov" in h.keys():
            del h["above_atmos_kepler_cov"]    
        h["above_atmos_kepler_cov"]=kep_cov
        if "above_atmos_kepler_epoch_unix" in h.keys():
            del h["above_atmos_kepler_epoch_unix"]
        h["above_atmos_kepler_epoch_unix"]=h["t0"][()]+results_hat["t"][-1]

        # state above atmosphere
        if "above_atmos_state" in h.keys():
            del h["above_atmos_state"]
        h["above_atmos_state"]=states[:,0]
        # how much time before initial detection does atmospheric entry occur (relative to t0)
        if "above_atmos_dt" in h.keys():
            del h["above_atmos_dt"]
        h["above_atmos_dt"]=rtmax
    else:
        if "kepler" in h.keys():
            del h["kepler"]
        h["kepler"]=keps
        if "kepler_cov" in h.keys():
            del h["kepler_cov"]    
        h["kepler_cov"]=kep_cov
        if "kepler_epoch_unix" in h.keys():
            del h["kepler_epoch_unix"]
        h["kepler_epoch_unix"]=h["t0"][()]+results_hat["t"][-1]

    h.close()

if __name__ == "__main__":

#    print(angle_diff(359,1))
 #   print(angle_diff(1,350))
  #  exit(0)
    print(mc.data_path)
    fl=glob.glob("%s/2*.h5"%(mc.data_path))
    fl.sort()
    for fi in range(rank,len(fl),size):
        print(fl[fi])
        try:
            od_file(fname=fl[fi],extrapolate_atmospheric_entry=False)
            od_file(fname=fl[fi],extrapolate_atmospheric_entry=True)
        except:
            traceback.print_exc()
                
#    fl = glob.glob("/mnt/data/juha/maarsy/2016/1*/*.h5")
 #   fl.sort()
  #  for fi in range(rank,len(fl),size):
   #     od_file(fname=fl[fi])
        
