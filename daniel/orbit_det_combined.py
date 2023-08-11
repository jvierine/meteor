"""

mpirun -np 6 python orbit_det_combined.py ~/data/jpl_eph/de430t.bsp ./results/combined ../geminids2022/combined_20221212.h5

Runs orbit determination
- Uses Rebound to propagate orbit backwards to
  - outside Earth's hill sphere
  - even further back by 10 years
  - includes perturbations by all planets and the moon
  - No EM interactions (PR drag, radiation pressure etc)
- Saves states, Kepler elements in specified frame, Radiant in specified frame

- J2000 means heliocentric mean ecliptic for people working with meteors (even through it normally means ICRS
)
"""

import argparse
import pathlib

from tqdm import tqdm
import h5py
from astropy.time import Time, TimeDelta
import numpy as np
import scipy.stats as st
import pandas as pd
import matplotlib.pyplot as plt

import metecho
import pyant

try:
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
except ImportError:

    class COMM_WORLD:
        rank = 0
        size = 1

    comm = COMM_WORLD()

def met_model_to_state(x):
    # east = -xhat[1]
    # north = -xhat[0]
    # up = xhat[2]
    # v_east = -xhat[4]
    # v_north = -xhat[3]
    # v_up = xhat[5]

    pos0 = np.empty_like(x[:3])
    pos0[0] = -x[1]
    pos0[1] = -x[0]
    pos0[2] = x[2]

    dir0 = np.empty_like(x[3:6])
    dir0[0] = -x[4]
    dir0[1] = -x[3]
    dir0[2] = x[5]

    v0 = np.linalg.norm(x[3:6])
    dir0 = dir0 / v0
    a0 = 10 ** x[6]
    v = v0 - a0
    vel0 = dir0 * v

    local_state = np.concatenate([pos0, vel0])
    return local_state


def generate_model_sample(mu, cov, num):
    return st.multivariate_normal.rvs(mean=mu, cov=cov, size=num).T

if __name__ == "__main__":

    np.random.seed(8745)

    parser = argparse.ArgumentParser(description="determine orbit")
    parser.add_argument("kernel")
    parser.add_argument("out_folder")
    parser.add_argument("meteor_file")
    parser.add_argument("--clobber", "-c", action="store_true")
    args = parser.parse_args()

    kepler_out_frame = ["ICRS", "HeliocentricMeanEcliptic"]
    radiant_out_frame = ["GCRS", "GeocentricMeanEcliptic"]

    params = pyant.parameters_of_radar("maarsy")
    st_ecef = metecho.frames.geodetic_to_ITRS(
        params["lat"], params["lon"], params["alt"], degrees=True
    )

    rot_mat = metecho.frames.enu_to_ecef(params["lat"], params["lon"], degrees=True)

    out_folder = pathlib.Path(args.out_folder).resolve()

    kernel = pathlib.Path(args.kernel).resolve()
    data_file = pathlib.Path(args.meteor_file).resolve()

    with h5py.File(data_file, "r") as h:
        model_mu = h["expfit_xhat"][()].T
        times = Time(h["t0"][()], scale="utc", format="unix")

    keep = np.full(times.value.shape, True, dtype=bool)
    inds = np.arange(len(times))
    # filter out existing files if not clobbering is on
    for ind in range(len(times)):
        event_name = f"ev{ind}"
        out_file = out_folder / f"{event_name}_od_results.npz"
        if not args.clobber and out_file.is_file():
            keep[ind] = False
    
    inds = inds[keep]
    compute_inds = np.arange(comm.rank, len(inds), comm.size)

    for ind in tqdm(inds[compute_inds], desc="Meteor event", position=comm.rank):

        event_name = f"ev{ind}"
        out_file = out_folder / f"{event_name}_od_results.npz"

        results = {}
        epoch = times[ind]

        # convert from model parameters to enu at beginning of radar trajectory v(0) = (v0-a0)u0
        states_hat = met_model_to_state(model_mu[:, ind])

        # rotate and translate to itrs (ecef)
        states_ecef_hat = states_hat.copy()
        states_ecef_hat.shape = (6, 1)
        states_ecef_hat[:3, :] = rot_mat @ states_ecef_hat[:3, :]
        states_ecef_hat[:3, :] = states_ecef_hat[:3, :] + st_ecef[:, None]

        states_ecef_hat[3:, :] = rot_mat @ states_ecef_hat[3:, :]

        # orbit determination with rebound
        results_hat = metecho.orbit_determination.rebound_od(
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

        # 
        for key in results_hat:
            results[key + "_hat"] = results_hat[key]
        del results_hat

        # setup long term propation
        dt = 3600.0 * 12
        settings = dict(
            in_frame="HCRS",
            out_frame="HCRS",
            time_step=dt,  # s
            termination_check=False,
            tqdm=False,
        )
        prop = metecho.orbit_determination.propagators.Rebound(
            kernel=kernel,
            settings=settings,
        )

        t_long = np.arange(0, 3600.0 * 24 * 365.24 * 10, dt)
        t_long = TimeDelta(-t_long, format="sec")
        p_lt_states, m_lt_states = prop.propagate(
            t_long,
            results["states_hat"][:, -1, :],
            epoch + TimeDelta(results["t_hat"][-1], format="sec"),
            massive_states=results["massive_states_hat"][:, -1, :],
        )
        # save results
        results["earth_ind"] = prop._earth_ind
        results["sun_ind"] = prop._sun_ind
        results["long_term_states"] = p_lt_states          # test particle states
        results["long_term_massive_states"] = m_lt_states  # states for planets and moon
        results["long_term_t"] = t_long.sec
        results["epoch"] = epoch.unix
        results["kepler_out_frame"] = kepler_out_frame

        # npz file
        np.savez(out_file, **results)
