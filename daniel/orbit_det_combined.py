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

try:
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
except ImportError:

    class COMM_WORLD:
        rank = 0
        size = 1

    comm = COMM_WORLD()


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
    st_ecef = dasst.frames.geodetic_to_ITRS(
        params["lat"], params["lon"], params["alt"], degrees=True
    )

    rot_mat = dasst.frames.enu_to_ecef(params["lat"], params["lon"], degrees=True)

    out_folder = pathlib.Path(args.out_folder).resolve()

    kernel = pathlib.Path(args.kernel).resolve()
    data_file = pathlib.Path(args.meteor_file).resolve()

    
    h=h5py.File(data_file, "r")
    times = Time(h["t0"][()], scale="utc", format="unix")
    states_hat = np.empty((6, len(times)), dtype=np.float64)
    states_hat[0, :] = h["pos_e"][()]
    states_hat[1, :] = h["pos_n"][()]
    states_hat[2, :] = h["pos_u"][()]
    states_hat[3, :] = h["vel_e"][()]
    states_hat[4, :] = h["vel_n"][()]
    states_hat[5, :] = h["vel_u"][()]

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

        # rotate and translate to itrs (ecef)
        states_ecef_hat = states_hat[:, ind].copy()
        states_ecef_hat.shape = (6, 1)
        states_ecef_hat[:3, :] = rot_mat @ states_ecef_hat[:3, :]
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
        prop = dasst.propagators.Rebound(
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

        # store other parameters inherited from
        # the original detection under the fit directory
        for key in h.keys():
#            print(h[key][()][ind])
            val=h[key][()][ind]
            results[key]=np.copy(val)

        kl=[]
        for key in h.keys():
            kl.append(str(key))
        results["fit_keys"]=kl
        
        # npz file
        np.savez(out_file, **results)
        
    h.close()
