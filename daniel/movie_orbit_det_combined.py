"""

python movie_orbit_det_combined.py ./results/{combined_results.h5,movie}

"""
import subprocess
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

try:
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
except ImportError:

    class COMM_WORLD:
        rank = 0
        size = 1

    comm = COMM_WORLD()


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
    anim_file = output_folder / "animation.avi"

    hf = h5py.File(collected_file, "r")
    
    ra = hf["radiant_ra"][()]
    dec = hf["radiant_dec"][()]
    vel = hf["geo_vel"][()]

    kepler = hf["kepler"][()]
    plot_inds = np.argwhere(np.logical_and.reduce([
        kepler[1, :] < 1, 
        kepler[0, :]/pyorb.AU < 10,
        np.abs(ra - 110) < 8,
        np.abs(dec - 10) < 4,
        np.abs(vel - 34e3) < 8e3,
    ])).flatten()

    massive_states = hf["long_term_massive_states"][()]/pyorb.AU

    fig_3d = plt.figure(figsize=figsize)
    ax_3d = fig_3d.add_subplot(111, projection="3d")
    
    alpha = 0.1
    trail_samples = 100

    max_frame = massive_states.shape[1]
    frame_skip = 4
    # max_frame = 500

    frame_num = 0


    all_idx = np.arange(0, max_frame, frame_skip)
    frame_idx=np.arange(len(all_idx))
    this_idx=frame_idx[comm.rank:len(all_idx):comm.size]
    
    for frame_num in tqdm(this_idx, desc="Frame render"):
        frame=all_idx[frame_num]
        print(frame_num)
        ax_3d.clear()
        start_ind = frame - trail_samples
        start_ind = 0 if start_ind < 0 else start_ind

        for ind in range(massive_states.shape[2]):
            col = "c" if ind == 4 else "b"
            ax_3d.plot(
                massive_states[0, start_ind:frame, ind],
                massive_states[1, start_ind:frame, ind],
                massive_states[2, start_ind:frame, ind],
                "--",
                color=col,
            )
            ax_3d.plot(
                massive_states[0, frame, ind],
                massive_states[1, frame, ind],
                massive_states[2, frame, ind],
                "o",
                color=col,
            )

        for ind in plot_inds:
            ev = hf["events"][f"{ind}"]
            state = ev["orbit"][()]/pyorb.AU
            frame = state.shape[1] if frame > state.shape[1] else frame
            start_ind = frame - trail_samples
            start_ind = 0 if start_ind < 0 else start_ind
        
            ax_3d.plot(
                state[0, start_ind:frame], 
                state[1, start_ind:frame], 
                state[2, start_ind:frame], 
                "-r",
                alpha=alpha,
            )
#            ax_3d.plot(
 #               state[0, frame], 
  #              state[1, frame], 
   #             state[2, frame], 
    #            "or",
     #           alpha=alpha,
      #      )
        max_range = 3
        ax_3d.set_xlim(-max_range, max_range)
        ax_3d.set_ylim(-max_range, max_range)
        ax_3d.set_zlim(-max_range, max_range)

        fig_3d.savefig(output_folder / f"frame{frame_num:05d}.png")
#        frame_num += 1

    hf.close()

    
    if comm.rank == 0:
        # wait for all to finish
        # 
        comm.Barrier()
        try:
            subprocess.check_call(
                f'ffmpeg -start_number 0 -r 24 -i frame%05d.png -c:v ffv1 {str(anim_file)}', 
                cwd=str(output_folder),
                shell=True,
            )
        except subprocess.CalledProcessError as e:
            print(e)
            print('Could not create movie from animation frames... probably ffmpeg is missing')
