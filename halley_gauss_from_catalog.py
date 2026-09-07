#!/usr/bin/env python3
"""Propagate a REBOUND release catalogue with the Gaussian secular model.

This is the controlled model comparison: both calculations start from the same
dust osculating elements, sizes, beta values, and ejection realization.  Only
the subsequent dynamics differ.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

import halley_gauss_model as gauss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--release-catalog",
        type=Path,
        default=Path("halley_dust_output/release_catalog/halley_release_catalog.h5"),
    )
    parser.add_argument("--step-years", type=float, default=200.0)
    parser.add_argument("--quadrature", type=int, default=192)
    parser.add_argument("--softening-au", type=float, default=0.1)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("halley_dust_output/gauss_from_rebound_release"),
    )
    args = parser.parse_args()
    model = gauss.GaussianJupiter(args.quadrature, args.softening_au)
    results = {}
    with h5py.File(args.release_catalog) as source:
        source_config = json.loads(source.attrs["config_json"])
        ages = source_config["ages_years"]
        for age in ages:
            group = source[f"age_{age:g}_yr"]
            released = group["release_elements"][:]
            sizes = group["diameter_um"][:]
            betas = group["beta"][:]
            final = np.full_like(released, np.nan)
            alive = np.zeros(len(released), dtype=bool)
            for index, (elements, beta) in enumerate(zip(released, betas)):
                if gauss.valid(elements):
                    final[index], alive[index] = gauss.integrate(
                        model, elements, beta, age, args.step_years
                    )
            results[age] = {
                "elements": final,
                "alive": alive,
                "diameter_um": sizes,
                "beta": betas,
                "release_elements": released,
                "comet_release_elements": group["halley_release_elements"][:],
            }
            print(f"{age / 1000:6g} kyr: {alive.sum():2d}/{len(alive)} grains retained")
    config = {
        "model": "Gaussian Jupiter ring + averaged PR from REBOUND release catalogue",
        "release_catalog": str(args.release_catalog.resolve()),
        "ages_years": ages,
        "diameters_um": source_config["diameters_um"],
        "particles_per_size": source_config["particles_per_size"],
        "density_kg_m3": source_config["density_kg_m3"],
        "q_pr": source_config["q_pr"],
        "ejection_speed_100um_m_s": source_config["ejection_speed_100um_m_s"],
        "step_years": args.step_years,
        "eccentric_anomaly_points_per_ring": args.quadrature,
        "plummer_softening_au": args.softening_au,
        "warning": "Same release elements as REBOUNDx; secular model omits encounters, resonances, and non-Jovian planets.",
    }
    gauss.write_outputs(args.output_dir.resolve(), results, config)
    print(f"Results written to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
