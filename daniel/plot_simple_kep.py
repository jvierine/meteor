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

    ras=[]
    decs=[]    
    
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
        # https://www.ta3.sk/IAUC22DB/MDC2022/
        iau_data, iau_meta = ms.iau.get_streams_data()
        gem = iau_data[iau_data["Code"] == "GEM"]
        orbs = np.stack([gem[key].values for key in ["a", "e", "inc", "peri", "node"]])
        print(orbs.shape)
#        print(iau_data)
 #       print(iau_meta)


        import numpy as n
        hc=h5py.File("../geminids2022/combined_20221212.h5","r")

#        accs=n.abs((10**hc["expfit_xhat"][:,6])*(10**hc["expfit_xhat"][:,7])/1e3)
        plt.hist2d(ra,dec,bins=200)
        plt.show()

        plt.figure(figsize=(12,4))
        plt.subplot(131)
        # a e i . . .

        
        plt.scatter(kepler_hmc[1,:],kepler_hmc[0,:]/pyorb.AU,s=1,c="black",cmap="jet")
#        plt.yscale("log")
        plt.scatter(orbs[1,:],orbs[0,:],s=5,color="red")
        plt.scatter(0.899,1.32,s=10,c="green")
        plt.xlim([0.6,1])
        plt.ylim([0.5,2.5])
        plt.ylabel("Semi-major axis (AU)")
        plt.xlabel("Eccentricity")        
        plt.subplot(132)
        plt.scatter(kepler_hmc[0,:]/pyorb.AU,kepler_hmc[2,:],s=1,c="black", cmap="jet")
#        plt.xscale("log")        
        plt.scatter(orbs[0,:],orbs[2,:],s=5,c="red")
        plt.scatter(1.32,25.0,s=10,c="green")        
        plt.xlabel("Semi-major axis (AU)")
        plt.ylabel("Inclination (deg)")        
        plt.xlim([0.5,2.5])
        plt.ylim([0,50])

        plt.subplot(133)
        plt.scatter(kepler_hmc[1,:],kepler_hmc[2,:],s=1,c="black", cmap="jet")
#        plt.xscale("log")        
        plt.scatter(orbs[1,:],orbs[2,:],s=5,c="red")
        plt.scatter(0.899,25.0,s=10,c="green")        
        plt.xlabel("Eccentricity")
        plt.ylabel("Inclination (deg)")
        plt.xlim([0.6,1])
        plt.ylim([0,50])
        plt.tight_layout()
        plt.savefig("../figs/kep_plot.png",dpi=400)
        plt.show()
        
#        fig, axes = plot_orbit_scatter(kepler_hmc, figsize=figsize)
 #       fig.savefig(output_folder / "kepler_hmc.png")
  #      plt.close(fig)

