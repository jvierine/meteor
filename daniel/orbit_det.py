"""

python orbit_det.py -p ~/data/jpl_eph/de430t.bsp ./results/ -- ./data/20221212_014611892_event.ud3.h5 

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
    parser.add_argument("--distribution", "-d", action="store_true")
    parser.add_argument("--plot", "-p", action="store_true")
    parser.add_argument("meteor_files", nargs="+")
    args = parser.parse_args()

    kepler_out_frame = "HeliocentricMeanEcliptic"

    params = pyant.parameters_of_radar("maarsy")
    st_ecef = metecho.frames.geodetic_to_ITRS(
        params["lat"], params["lon"], params["alt"], degrees=True
    )

    rot_mat = metecho.frames.enu_to_ecef(params["lat"], params["lon"], degrees=True)

    out_folder = pathlib.Path(args.out_folder).resolve()

    kernel = pathlib.Path(args.kernel).resolve()
    data_files = [pathlib.Path(x).resolve() for x in args.meteor_files]
    for data_file in tqdm(data_files, desc="Data file", position=1):
        event_name = data_file.stem

        results = {}

        with h5py.File(data_file, "r") as h:
            model_mu = h["expfit_xhat"][()]
            times = Time(h["expfit_t"][()], scale="utc", format="unix")
            model_cov = h["expfit_Sigma_p"][()] if args.distribution else None

        epoch = times[0]
        t = times - epoch

        # # lower this for testing
        # model_cov *= 1e-2

        if args.distribution:

            samples = 1000
            chain = generate_model_sample(model_mu, model_cov, samples)

            states_local = np.empty((6, samples))
            for ind in range(samples):
                states_local[:, ind] = met_model_to_state(chain[:, ind])

            if args.plot:
                df_chain = pd.DataFrame(chain.T, columns=["x", "y", "z", "dx", "dy", "dz", "a0", "a1"])
                df_state = pd.DataFrame(states_local.T, columns=["x", "y", "z", "vx", "vy", "vz"])

                axes = pd.plotting.scatter_matrix(df_chain, figsize=(8, 8))
                fig1 = axes[0, 0].get_figure()
                fig1.savefig(out_folder / f"{event_name}_chain_scatter.png")

                axes = pd.plotting.scatter_matrix(df_state, figsize=(8, 8))
                fig2 = axes[0, 0].get_figure()
                fig2.savefig(out_folder / f"{event_name}_state_scatter.png")

                plt.close(fig1)
                plt.close(fig2)
                # plt.show()

            states_ecef = states_local.copy()
            states_ecef[:3, :] = rot_mat @ states_ecef[:3, :]
            states_ecef[:3, :] = states_ecef[:3, :] + st_ecef[:, None]

            states_ecef[3:, :] = rot_mat @ states_ecef[3:, :]

            _results = metecho.orbit_determination.rebound_od(
                states_ecef,
                epoch,
                kernel,
                kepler_out_frame=kepler_out_frame,
                termination_check=True,
                dt=10.0,
                max_t=7 * 24 * 3600.0,
                settings=None,
            )
            results.update(_results)
            del _results
            results["t"] = results["t"].sec
        
        states_hat = met_model_to_state(model_mu)

        states_ecef_hat = states_hat.copy()
        states_ecef_hat.shape = (6, 1)
        states_ecef_hat[:3, :] = rot_mat @ states_ecef_hat[:3, :]
        states_ecef_hat[:3, :] = states_ecef_hat[:3, :] + st_ecef[:, None]

        states_ecef_hat[3:, :] = rot_mat @ states_ecef_hat[3:, :]

        results_hat = metecho.orbit_determination.rebound_od(
            states_ecef_hat,
            epoch,
            kernel,
            kepler_out_frame=kepler_out_frame,
            termination_check=True,
            dt=10.0,
            max_t=7 * 24 * 3600.0,
            settings=None,
        )
        results_hat["t"] = results_hat["t"].sec

        for key in results_hat:
            results[key + "_hat"] = results_hat[key]
        del results_hat

        dt = 3600.0 * 12
        settings = dict(
            in_frame="HCRS",
            out_frame="HCRS",
            time_step=dt,  # s
            termination_check=False,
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

        results["earth_ind"] = prop._earth_ind
        results["sun_ind"] = prop._sun_ind
        results["long_term_states"] = p_lt_states
        results["long_term_massive_states"] = m_lt_states
        results["long_term_t"] = t_long.sec
        results["epoch"] = epoch.unix
        results["kepler_out_frame"] = kepler_out_frame

        np.savez(out_folder / f"{event_name}_od_results.npz", **results)
