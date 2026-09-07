#!/usr/bin/env python3
"""Reconstruct Halley and dust osculating elements at historical release epochs.

This companion to ``halley_dust_model.py`` performs only the common backward
integration.  It reproduces the direct model's seeded ejection vectors and
writes the release elements needed to compare Q at release with Q at the
present epoch, without repeating the expensive forward dust integrations.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import h5py
import numpy as np

import halley_dust_model as direct


def elements_from_vectors(r, v, mu):
    rnorm = np.linalg.norm(r)
    hvec = np.cross(r, v)
    hnorm = np.linalg.norm(hvec)
    evec = np.cross(v, hvec) / mu - r / rnorm
    eccentricity = np.linalg.norm(evec)
    energy = 0.5 * np.dot(v, v) - mu / rnorm
    semimajor_axis = -mu / (2.0 * energy) if energy else np.inf
    inclination = np.arccos(np.clip(hvec[2] / hnorm, -1.0, 1.0))
    nvec = np.array([-hvec[1], hvec[0], 0.0])
    nnorm = np.linalg.norm(nvec)
    node = np.arctan2(nvec[1], nvec[0]) % (2.0 * np.pi)
    if nnorm == 0.0 or eccentricity == 0.0:
        omega = 0.0
    else:
        omega = np.arctan2(
            np.dot(np.cross(nvec, evec), hvec) / (nnorm * eccentricity * hnorm),
            np.dot(nvec, evec) / (nnorm * eccentricity),
        ) % (2.0 * np.pi)
    return np.array(
        [
            semimajor_axis,
            eccentricity,
            np.rad2deg(inclination),
            np.rad2deg(omega),
            np.rad2deg(node),
        ]
    )


def reconstruct(snapshot, age, diameters, count, density, qpr, speed100, rng):
    sun = snapshot.particles["Sun"]
    halley = snapshot.particles["Halley"]
    r = np.array([halley.x - sun.x, halley.y - sun.y, halley.z - sun.z])
    v = np.array([halley.vx - sun.vx, halley.vy - sun.vy, halley.vz - sun.vz])
    mu_sun = snapshot.G * sun.m
    halley_elements = elements_from_vectors(r, v, mu_sun)
    velocity_scale = direct.SECONDS_PER_YEAR / direct.AU_METRES
    elements, sizes, betas, speeds, vectors = [], [], [], [], []
    for diameter in diameters:
        beta = direct.beta_from_diameter(diameter, density, qpr)
        speed = speed100 * np.sqrt(100.0 / diameter)
        directions = direct.isotropic_unit_vectors(rng, count)
        for direction in directions:
            elements.append(
                elements_from_vectors(
                    r,
                    v + speed * velocity_scale * direction,
                    mu_sun * (1.0 - beta),
                )
            )
            sizes.append(diameter)
            betas.append(beta)
            speeds.append(speed)
            vectors.append(direction)
    return {
        "halley_release_elements": halley_elements,
        "release_elements": np.asarray(elements),
        "diameter_um": np.asarray(sizes),
        "beta": np.asarray(betas),
        "ejection_speed_m_s": np.asarray(speeds),
        "ejection_unit_vector": np.asarray(vectors),
        "release_age_years": np.asarray(age),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ages", nargs="+", type=float, default=[1e3, 5e3, 1e4, 2e4, 1e5]
    )
    parser.add_argument(
        "--diameters", nargs="+", type=float, default=[100.0, 300.0, 1000.0]
    )
    parser.add_argument("--particles-per-size", type=int, default=16)
    parser.add_argument("--epoch", default="2025-01-01 00:00")
    parser.add_argument("--density", type=float, default=1000.0)
    parser.add_argument("--q-pr", type=float, default=1.0)
    parser.add_argument("--ejection-speed", type=float, default=10.0)
    parser.add_argument("--dt-days", type=float, default=3.6525)
    parser.add_argument(
        "--integrator", choices=("mercurius", "whfast"), default="mercurius"
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("halley_dust_output/release_catalog")
    )
    parser.add_argument("--initial-cache", type=Path, default=None)
    args = parser.parse_args()

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    cache = args.initial_cache or output / "halley_initial_2025.bin"
    initial = direct.initialize_solar_system(args.epoch, cache.resolve())
    ages = sorted(set(args.ages))
    snapshots = direct.make_release_snapshots(
        initial, ages, args.integrator, args.dt_days / 365.25
    )
    rng = np.random.default_rng(args.seed)
    results = {
        age: reconstruct(
            snapshots[age],
            age,
            args.diameters,
            args.particles_per_size,
            args.density,
            args.q_pr,
            args.ejection_speed,
            rng,
        )
        for age in ages
    }
    config = {
        "epoch": args.epoch,
        "ages_years": ages,
        "diameters_um": args.diameters,
        "particles_per_size": args.particles_per_size,
        "density_kg_m3": args.density,
        "q_pr": args.q_pr,
        "ejection_speed_100um_m_s": args.ejection_speed,
        "dt_days": args.dt_days,
        "integrator": args.integrator,
        "seed": args.seed,
    }
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    with h5py.File(output / "halley_release_catalog.h5", "w") as handle:
        handle.attrs["config_json"] = json.dumps(config)
        for age, result in results.items():
            group = handle.create_group(f"age_{age:g}_yr")
            for name, values in result.items():
                group.create_dataset(name, data=values)
    with (output / "release_aphelia.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["age_yr", "diameter_um", "particle", "a_au", "e", "q_au", "Q_au"]
        )
        for age, result in results.items():
            for index, (diameter, element) in enumerate(
                zip(result["diameter_um"], result["release_elements"])
            ):
                writer.writerow(
                    [
                        age,
                        diameter,
                        index,
                        element[0],
                        element[1],
                        element[0] * (1.0 - element[1]),
                        element[0] * (1.0 + element[1]),
                    ]
                )
    print(f"Release catalogue written to {output}")


if __name__ == "__main__":
    main()
