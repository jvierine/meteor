"""

python orbit_det_combined_collect.py ./results/combined ./results/combined_results.h5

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


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="plot determined orbit")
    parser.add_argument("results_folder")
    parser.add_argument("output_file")
    parser.add_argument("--clobber", "-c", action="store_true")
    args = parser.parse_args()

    results = {}

    results_folder = pathlib.Path(args.results_folder).resolve()
    results_files = list(results_folder.glob("*.npz"))
    output_file = pathlib.Path(args.output_file).resolve()

    num = len(results_files)
    results["kepler"] = np.empty((6, num), dtype=np.float64)
    results["gcrs_state"] = np.empty((6, num), dtype=np.float64)
    results["radiant_ra"] = np.empty((num, ), dtype=np.float64)
    results["radiant_dec"] = np.empty((num, ), dtype=np.float64)
    results["geo_vel"] = np.empty((num, ), dtype=np.float64)
    results["sun_lon"] = np.empty((num, ), dtype=np.float64)

    events = {}

    for ind, results_file in tqdm(enumerate(results_files), desc="loading files", total=len(results_files)):
        data = np.load(results_file)
        epoch = Time(data["epoch"], scale="utc", format="unix")

        sun_radiant = coords.SkyCoord(
            data["hcrs_sun_dir_hat"][0]*units.deg, 
            data["hcrs_sun_dir_hat"][1]*units.deg, 
            data["hcrs_sun_dir_hat"][2]*units.m, 
            obstime=epoch,
            frame="hcrs"
        )
        sun_radiant = sun_radiant.transform_to(coords.GeocentricTrueEcliptic())

        radiant = coords.SkyCoord(
            data["gcrs_radiant_hat"][0]*units.deg, 
            data["gcrs_radiant_hat"][1]*units.deg, 
            obstime=epoch,
            frame="gcrs"
        )
        radiant = radiant.transform_to(coords.GeocentricTrueEcliptic())

        e_st = data["massive_states_hat"][:3, -1, data["earth_ind"]]
        events[ind] = {
            "collision": data["states_hat"][:3, :, 0] - e_st[:, None],
            "orbit": data["long_term_states"],
        }

        results["kepler"][:, ind] = data["kepler_hat"][:, -1, 0]
        results["gcrs_state"][:, ind] = data["gcrs_states_hat"][:, 0]
        results["radiant_ra"][ind] = radiant.lon.deg
        results["radiant_dec"][ind] = radiant.lat.deg
        results["sun_lon"][ind] = sun_radiant.lon.deg
        results["geo_vel"][ind] = np.linalg.norm(data["gcrs_states_hat"][3:, 0])

        if ind == 0:
            lt_m_states = data["long_term_massive_states"]

    with h5py.File(output_file, "w") as hf:
        hf["long_term_massive_states"] = lt_m_states
        for key in results:
            hf[key] = results[key]
        grp = hf.create_group("events")
        for ind in events:
            ev = grp.create_group(f"{ind}")
            ev["collision"] = events[ind]["collision"]
            ev["orbit"] = events[ind]["orbit"]
