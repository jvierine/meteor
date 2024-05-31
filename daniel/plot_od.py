"""

python orbit_det.py -- ./data/20221212_014611892_event.ud3_od_results.npz

"""

import argparse
import pathlib
from astropy.time import Time
import astropy.coordinates as coords
from astropy import units
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import pyorb
import metecho
from metecho import meteoroid_streams as ms


def plot_3d_orbit(states, massive_states, earth_ind, figsize=(15, 15)):
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(states[0, :], states[1, :], states[2, :], "-r")
    ax.plot(states[0, -1], states[1, -1], states[2, -1], "or")

    for ind in range(massive_states.shape[2]):
        col = "c" if ind == 4 else "b"
        ax.plot(
            massive_states[0, :, ind],
            massive_states[1, :, ind],
            massive_states[2, :, ind],
            "--" + col,
        )
        ax.plot(
            massive_states[0, -1, ind],
            massive_states[1, -1, ind],
            massive_states[2, -1, ind],
            "o" + col,
        )

    ax.axis("equal")


def plot_3d_earth_collision(states, massive_states, earth_ind, figsize=(15, 15)):
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection="3d")
    for ind in range(states.shape[2]):
        ax.plot(states[0, :, ind], states[1, :, ind], states[2, :, ind], "-r")
        ax.plot(states[0, -1, ind], states[1, -1, ind], states[2, -1, ind], "or")
    ax.plot(
        massive_states[0, :, earth_ind],
        massive_states[1, :, earth_ind],
        massive_states[2, :, earth_ind],
        "--c",
    )
    ax.plot(
        massive_states[0, -1, earth_ind],
        massive_states[1, -1, earth_ind],
        massive_states[2, -1, earth_ind],
        "oc",
    )

    ax.axis("equal")


def plot_kepler_time(t, kepler, alpha=1, figsize=(15, 15)):
    fig, axes = plt.subplots(2, 3, sharex="all", figsize=figsize)

    for ind in range(kepler.shape[2]):
        axes[0, 0].plot(t / 3600.0, kepler[0, :, ind] / pyorb.AU, "-b", alpha=alpha)
        axes[0, 0].set_ylabel("a [AU]")

        axes[0, 1].plot(t / 3600.0, kepler[1, :, ind], "-b", alpha=alpha)
        axes[0, 1].set_ylabel("e [1]")

        axes[0, 2].plot(t / 3600.0, kepler[2, :, ind], "-b", alpha=alpha)
        axes[0, 2].set_ylabel("inc [deg]")

        axes[1, 0].plot(t / 3600.0, kepler[3, :, ind], "-b", alpha=alpha)
        axes[1, 0].set_ylabel("omega [deg]")

        axes[1, 1].plot(t / 3600.0, kepler[4, :, ind], "-b", alpha=alpha)
        axes[1, 1].set_ylabel("Omega [deg]")

        axes[1, 2].plot(t / 3600.0, kepler[5, :, ind], "-b", alpha=alpha)
        axes[1, 2].set_ylabel("nu [deg]")

    for ind in range(3):
        axes[1, ind].set_xlabel("Time+epoch [h]")


def plot_orbit_scatter(kepler, figsize=(15, 15)):
    df_chain = pd.DataFrame(kepler.T, columns=["a", "e", "inc", "omega", "Omega", "nu"])
    df_chain["a"] /= pyorb.AU
    axes = pd.plotting.scatter_matrix(df_chain, figsize=(8, 8))
    _ = axes[0, 0].get_figure()


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="plot determined orbit")
    parser.add_argument("--distribution", "-d", action="store_true")
    parser.add_argument("results_files", nargs="+")
    args = parser.parse_args()

    results_files = [pathlib.Path(x).resolve() for x in args.results_files]

    for results_file in results_files:
        data = np.load(results_file)
        epoch = Time(data["epoch"], scale="utc", format="unix")

        for key in data:
            print(f"{results_file.name}: {key} - {data[key].shape} - {data[key].dtype}")

        if args.distribution:
            plot_3d_orbit(data["states"], data["massive_states"])
            plot_kepler_time(data["t"], data["kepler"], alpha=0.1)
            plot_orbit_scatter(data["kepler"][:, -1, :])

        sun_radiant = coords.SkyCoord(
            data["hcrs_sun_dir_hat"][0] * units.deg,
            data["hcrs_sun_dir_hat"][1] * units.deg,
            data["hcrs_sun_dir_hat"][2] * units.m,
            obstime=epoch,
            frame="hcrs",
        )
        sun_radiant = sun_radiant.transform_to(coords.GeocentricTrueEcliptic())

        radiant = coords.SkyCoord(
            data["gcrs_radiant_hat"][0] * units.deg,
            data["gcrs_radiant_hat"][1] * units.deg,
            obstime=epoch,
            frame="gcrs",
        )
        radiant = radiant.transform_to(coords.GeocentricTrueEcliptic())

        fig, ax, handles = metecho.plot.hammer(
            radiant.lon.deg,
            radiant.lat.deg,
            np.full(
                (data["gcrs_states_hat"].shape[1],),
                sun_radiant.lon.deg,
                dtype=np.float64,
            ),
            np.linalg.norm(data["gcrs_states_hat"][3:, :], axis=0) * 1e-3,
            size=20,
        )
        fig.colorbar(handles[0])

        iau_data, _ = ms.iau.get_streams_data()
        fig, ax, handles = metecho.plot.hammer_iau_streams(
            ["GEM", "PER", "LEO", "ORI", "DRA"],
            ax=ax,
            mpl_kw=dict(alpha=0.1),
        )

        eind = data["earth_ind"]

        plot_3d_orbit(data["long_term_states"], data["long_term_massive_states"], eind)
        plot_3d_earth_collision(data["states_hat"], data["massive_states_hat"], eind)
        plot_kepler_time(data["t_hat"], data["kepler_hat"], alpha=1)

        plt.show()
