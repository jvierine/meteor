"""

python plot_orbit_det_combined.py ./results/{combined_results.h5,plots}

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
from metecho import frames


def plot_orbit_scatter(kepler, figsize=(15, 15), ainv=False):
    an = "ainv" if ainv else "a"
    df_chain = pd.DataFrame(kepler.T, columns=[an, "e", "inc", "omega", "Omega", "nu"])
    df_chain = df_chain[df_chain["e"] < 1]
    df_chain[an] /= pyorb.AU
    if ainv:
        df_chain[an] = 1.0/df_chain[an]
    else:
        df_chain = df_chain[df_chain[an] < 7]
    axes = pd.plotting.scatter_matrix(df_chain, figsize=figsize, s=1)
    fig = axes[0, 0].get_figure()
    return fig, axes

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="plot determined orbit")
    parser.add_argument("collected_file")
    args = parser.parse_args()

    figsize=(12, 8)

    collected_file = pathlib.Path(args.collected_file).resolve()

    with h5py.File(collected_file, "r") as hf:
        
        ra = hf["radiant_ra"][()]
        dec = hf["radiant_dec"][()]
        vel = hf["geo_vel"][()]
        slon = hf["sun_lon"][()]

        epoch = Time(hf["epoch"], scale="utc", format="unix")

        kepler = hf["kepler"][()]
        plot_inds = np.argwhere(np.logical_and.reduce([
            kepler[1, :] < 1, 
            kepler[0, :]/pyorb.AU < 10,
            np.abs(ra - 110) < 8,
            np.abs(dec - 10) < 4,
        ])).flatten()

        fig, ax = plt.subplots(figsize=figsize)
        _, _, handles = metecho.plot.hammer(
            ra, 
            dec, 
            hf["sun_lon"][()], 
            vel,
            size=1,
            ax=ax,
            mpl_kw=dict(alpha=0.5),
        )
        fig.colorbar(handles[0])

        # gem = iau_data[iau_data["Code"] == "GEM"]
        iau_data, _ = ms.iau.get_streams_data()
        metecho.plot.hammer_iau_streams(
            iau_data["Code"].unique(), 
            ax=ax,
            text_offset = (0,0),
            mpl_kw=dict(alpha=0.2, edgecolors="red", c=None),
        )
    
        plt.show()

