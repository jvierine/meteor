"""

python orbit_det_combined_collect.py ./results/combined ./results/combined_results.h5

Collects results from orbit determination and backward propagation

"""

import argparse
import pathlib
from astropy.time import Time
import h5py
from tqdm import tqdm
import numpy as np


kepler_out_frame = ["ICRS", "HeliocentricMeanEcliptic"]
radiant_out_frame = ["GCRS", "GeocentricMeanEcliptic"]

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
    for frame in kepler_out_frame:
        results["kepler_" + frame] = np.empty((6, num), dtype=np.float64)

    for frame in radiant_out_frame:
        results["radiant_orbit_vel_" + frame] = np.empty((num,), dtype=np.float64)
        results["radiant_orbit_states_" + frame] = np.empty((6, num), dtype=np.float64)
        results["radiant_orbit_ra_" + frame] = np.empty((num,), dtype=np.float64)
        results["radiant_orbit_dec_" + frame] = np.empty((num,), dtype=np.float64)
        results["radiant_observation_vel_" + frame] = np.empty((num,), dtype=np.float64)
        results["radiant_observation_states_" + frame] = np.empty(
            (6, num), dtype=np.float64
        )
        results["radiant_observation_ra_" + frame] = np.empty((num,), dtype=np.float64)
        results["radiant_observation_dec_" + frame] = np.empty((num,), dtype=np.float64)
        results["radiant_sun_" + frame] = np.empty((num,), dtype=np.float64)

    results["epoch"] = np.empty((num,), dtype=np.float64)

    events = {}
    pbar = tqdm(desc="loading files", total=len(results_files))

    # initialize arrays
    data = np.load(results_files[0])
    arrays={}
    for k in data["fit_keys"]:
        arrays[k]=np.zeros(num)
    
    for ind, results_file in enumerate(results_files):
        pbar.update(1)
        pbar.set_description(f"Loading {results_file.name}")

        data = np.load(results_file)
        epoch = Time(data["epoch"], scale="utc", format="unix")
        
        e_st = data["massive_states_hat"][:3, -1, data["earth_ind"]]
        events[ind] = {
            "collision": data["states_hat"][:3, :, 0] - e_st[:, None],
            "orbit": data["long_term_states"],
        }
        # copy inherited keys, so that we have an all in one database
        for key in data["fit_keys"]:
#            print(ind," ",key,"=",data[key])
            arrays[key][ind]=np.copy(data[key])

            
        results["epoch"][ind] = epoch.unix
        
        for frame in kepler_out_frame:
            results["kepler_" + frame][:, ind] = data["kepler_" + frame + "_hat"][:, -1, 0]
        for frame in radiant_out_frame:
            results["radiant_observation_vel_" + frame][ind] = np.linalg.norm(
                data["radiant_obs_states_" + frame + "_hat"][3:, 0]
            )
            results["radiant_observation_states_" + frame][:, ind] = data[
                "radiant_obs_states_" + frame + "_hat"
            ][:, 0]
            results["radiant_observation_ra_" + frame][ind] = data[
                "radiant_obs_" + frame + "_hat"
            ][0]
            results["radiant_observation_dec_" + frame][ind] = data[
                "radiant_obs_" + frame + "_hat"
            ][1]
            results["radiant_orbit_vel_" + frame][ind] = np.linalg.norm(
                data["radiant_orbit_states_" + frame + "_hat"][3:, 0]
            )
            results["radiant_orbit_states_" + frame][:, ind] = data[
                "radiant_orbit_states_" + frame + "_hat"
            ][:, 0]
            results["radiant_orbit_ra_" + frame][ind] = data[
                "radiant_orbit_" + frame + "_hat"
            ][0]
            results["radiant_orbit_dec_" + frame][ind] = data[
                "radiant_orbit_" + frame + "_hat"
            ][1]
            results["radiant_sun_" + frame][ind] = data[
                "radiant_sun_" + frame + "_hat"
            ][0]

        if ind == 0:
            lt_m_states = data["long_term_massive_states"]
    print(arrays)
    import matplotlib.pyplot as plt
    with h5py.File(output_file, "w") as hf:
        hf["long_term_massive_states"] = lt_m_states
        for key in results:
            hf[key] = results[key]

        # copy all the inhered keys from the fits. useful for slicing the dataset
        for key in arrays.keys():
#            plt.plot(arrays[key],".")
 #           plt.title(key)
  #          plt.show()
            hf[key]=arrays[key]
        grp = hf.create_group("events")
        for ind in events:
            ev = grp.create_group(f"{ind}")
            ev["collision"] = events[ind]["collision"]
            ev["orbit"] = events[ind]["orbit"]

    pbar.close
