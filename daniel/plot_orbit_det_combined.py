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
    parser.add_argument("output_folder")
    args = parser.parse_args()

    figsize=(12, 8)

    collected_file = pathlib.Path(args.collected_file).resolve()
    output_folder = pathlib.Path(args.output_folder).resolve()
    if not output_folder.exists():
        output_folder.mkdir()

    with h5py.File(collected_file, "r") as hf:
        
        ra = hf["radiant_ra"][()]
        dec = hf["radiant_dec"][()]
        ra_orb = hf["radiant_orbit_ra"][()]
        dec_orb = hf["radiant_orbit_dec"][()]
        vel = hf["geo_vel"][()]
        slon = hf["sun_lon"][()]

        fig, axes = plt.subplots(1, 3, figsize=figsize)
        sc = axes[0].scatter(ra, dec, c=vel, s=1)
        fig.colorbar(sc)
        axes[0].set_xlabel("Ra [deg]")
        axes[0].set_ylabel("Dec [deg]")
        axes[0].set_title("Observed radiant")
        axes[1].scatter(ra_orb, dec_orb, c=vel, s=1)
        axes[1].set_xlabel("Ra [deg]")
        axes[1].set_ylabel("Dec [deg]")
        axes[1].set_title("Orbit determined radiant")

        axes[2].scatter(ra_orb - ra, dec_orb - dec, c=vel, s=1)
        axes[2].set_xlabel("delta-Ra [deg]")
        axes[2].set_ylabel("delta-Dec [deg]")
        axes[2].set_title("Orbit determination correction")

        fig.savefig(output_folder / "orbit_det_radiant_effect.png")
        plt.close(fig)

        epoch = Time(hf["epoch"], scale="utc", format="unix")

        kepler = hf["kepler"][()]
        plot_inds = np.argwhere(np.logical_and.reduce([
            kepler[1, :] < 1, 
            kepler[0, :]/pyorb.AU < 10,
            np.abs(ra - 110) < 8,
            np.abs(dec - 10) < 4,
        ])).flatten()

        # try the orb elements in some other frame
        orb = pyorb.Orbit(
            M0=pyorb.M_sol,
            direct_update=True,
            auto_update=True,
            degrees=True,
            num=kepler.shape[1],
        )
        orb.kepler = kepler
        p_cart = frames.convert(
            epoch,
            orb.cartesian,
            in_frame="ICRS",
            out_frame="HeliocentricMeanEcliptic",
        )
        orb.cartesian = p_cart
        kepler_hmc = orb.kepler
        del orb

        fig, ax = plt.subplots(figsize=figsize)
        ax.scatter(ra, dec, c=vel, s=1)
        fig.savefig(output_folder / "ra_dec_scatter.png")
        plt.close(fig)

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

        iau_data, _ = ms.iau.get_streams_data()
        metecho.plot.hammer_iau_streams(
            ["GEM", "PER", "LEO", "ORI"], 
            ax=ax,
            mpl_kw=dict(alpha=1, edgecolors="red", facecolor=None),
        )
        fig.savefig(output_folder / "hammer.png")
        plt.close(fig)


        fig, ax = plt.subplots(figsize=figsize)
        _, _, handles = metecho.plot.hammer(
            ra[plot_inds], 
            dec[plot_inds], 
            slon[plot_inds], 
            vel[plot_inds],
            size=1,
            ax=ax,
            mpl_kw=dict(alpha=0.5),
        )
        fig.colorbar(handles[0])
        iau_data, _ = ms.iau.get_streams_data()
        metecho.plot.hammer_iau_streams(
            ["GEM", "PER", "LEO", "ORI", "DRA"], 
            ax=ax,
            mpl_kw=dict(alpha=1, edgecolors="red", facecolor=None),
        )
        fig.savefig(output_folder / "hammer_select.png")
        plt.close(fig)

        fig, axes = plot_orbit_scatter(kepler, figsize=figsize)
        fig.savefig(output_folder / "kepler.png")
        plt.close(fig)
        fig, axes = plot_orbit_scatter(kepler, figsize=figsize, ainv=True)
        fig.savefig(output_folder / "kepler_v2.png")
        plt.close(fig)
        fig, axes = plot_orbit_scatter(kepler_hmc, figsize=figsize)
        fig.savefig(output_folder / "kepler_hmc.png")
        plt.close(fig)

        # fig_enc = plt.figure(figsize=figsize)
        # ax_enc = fig_enc.add_subplot(111, projection="3d")
        
        fig_3d = plt.figure(figsize=figsize)
        ax_3d = fig_3d.add_subplot(111, projection="3d")
        
        alpha = 0.1
        
        massive_states = hf["long_term_massive_states"][()]/pyorb.AU
        int_time = massive_states.shape[1]//10
        for ind in range(massive_states.shape[2]):
            col = "c" if ind == 4 else "b"
            ax_3d.plot(
                massive_states[0, :int_time, ind],
                massive_states[1, :int_time, ind],
                massive_states[2, :int_time, ind],
                "--",
                color=col,
            )
            ax_3d.plot(
                massive_states[0, int_time, ind],
                massive_states[1, int_time, ind],
                massive_states[2, int_time, ind],
                "o",
                color=col,
            )

        for ind in tqdm(plot_inds):
            ev = hf["events"][f"{ind}"]
            
            # ax_enc.plot(
            #     ev["collision"][0, :], 
            #     ev["collision"][1, :], 
            #     ev["collision"][2, :], 
            #     "-r",
            #     alpha=alpha,
            # )
            # ax_enc.plot(
            #     ev["collision"][0, -1], 
            #     ev["collision"][1, -1], 
            #     ev["collision"][2, -1], 
            #     "or",
            #     alpha=alpha,
            # )

            ax_3d.plot(
                ev["orbit"][0, :int_time]/pyorb.AU, 
                ev["orbit"][1, :int_time]/pyorb.AU, 
                ev["orbit"][2, :int_time]/pyorb.AU, 
                "-r",
                alpha=alpha,
            )
            ax_3d.plot(
                ev["orbit"][0, int_time]/pyorb.AU, 
                ev["orbit"][1, int_time]/pyorb.AU, 
                ev["orbit"][2, int_time]/pyorb.AU, 
                "or",
                alpha=alpha,
            )
        
        # ax_enc.axis("equal")
        # ax_3d.axis("equal")
        max_range = 3
        ax_3d.set_xlim(-max_range, max_range)
        ax_3d.set_ylim(-max_range, max_range)
        ax_3d.set_zlim(-max_range, max_range)

        # fig_enc.savefig(output_folder / "encounters.png")
        # plt.close(fig_enc)

        fig_3d.savefig(output_folder / "orbits_3d.png")
        # plt.close(fig_3d)

        plt.show()

