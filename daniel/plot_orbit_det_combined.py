"""

python plot_orbit_det_combined.py ./results/combined_results.h5

"""
import argparse
import pathlib
import h5py
from tqdm import tqdm
from astropy.time import Time, TimeDelta
import astropy.coordinates as coords
from astropy import units
import numpy as np
import scipy.stats as st
import pandas as pd
import matplotlib.pyplot as plt

import pyorb
import metecho
from metecho import meteoroid_streams as ms



def plot_orbit_scatter(kepler, figsize=(15, 15)):
    df_chain = pd.DataFrame(kepler.T, columns=["a", "e", "inc", "omega", "Omega", "nu"])
    df_chain["a"] /= pyorb.AU
    axes = pd.plotting.scatter_matrix(df_chain, figsize=figsize)
    fig = axes[0, 0].get_figure()


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="plot determined orbit")
    parser.add_argument("collected_file")
    args = parser.parse_args()

    figsize=(15, 15)

    collected_file = pathlib.Path(args.collected_file).resolve()

    fig_enc = plt.figure(figsize=figsize)
    ax_enc = fig_enc.add_subplot(111, projection="3d")
    ax_enc.axis("equal")

    fig_3d = plt.figure(figsize=figsize)
    ax_3d = fig_3d.add_subplot(111, projection="3d")
    ax_3d.axis("equal")

    with h5py.File(collected_file, "r") as hf:

        fig, ax, handles = metecho.plot.hammer(
            hf["radiant_ra"][()], 
            hf["radiant_dec"][()], 
            hf["sun_lon"][()], 
            hf["geo_vel"][()],
            size=20,
        )
        fig.colorbar(handles[0])

        iau_data, _ = ms.iau.get_streams_data()
        fig, ax, handles = metecho.plot.hammer_iau_streams(
            ["GEM", "PER", "LEO", "ORI", "DRA"], 
            ax=ax,
            mpl_kw=dict(alpha=0.1),
        )

        # plot_orbit_scatter(hf["kepler"][()], figsize=figsize)

        # massive_states = hf["long_term_massive_states"][()]
        # for ind in range(massive_states.shape[2]):
        #     col = "c" if ind == 4 else "b"
        #     ax_3d.plot(
        #         massive_states[0, :, ind],
        #         massive_states[1, :, ind],
        #         massive_states[2, :, ind],
        #         "--" + col,
        #     )
        #     ax_3d.plot(
        #         massive_states[0, -1, ind],
        #         massive_states[1, -1, ind],
        #         massive_states[2, -1, ind],
        #         "o" + col,
        #     )

        # for key in tqdm(hf["events"]):
        #     ev = hf["events"][key]
        #     ax_enc.plot(ev["collision"][0, :], ev["collision"][1, :], ev["collision"][2, :], "-r")
        #     ax_enc.plot(ev["collision"][0, -1], ev["collision"][1, -1], ev["collision"][2, -1], "or")

        #     ax_3d.plot(ev["orbit"][0, :], ev["orbit"][1, :], ev["orbit"][2, :], "-r")
        #     ax_3d.plot(ev["orbit"][0, -1], ev["orbit"][1, -1], ev["orbit"][2, -1], "or")
        
        plt.show()

