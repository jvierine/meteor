#!/usr/bin/env python3
"""Exploratory N-body model for the orbital dispersion of Halleyid dust.

The present-day Solar System and 1P/Halley are initialized from JPL Horizons.
The massive bodies and the comet are integrated backwards to requested release
ages.  At each age, massless dust grains are released from the comet with small
isotropic ejection velocities and integrated forwards to the initial epoch.
REBOUNDx supplies radiation pressure and Poynting--Robertson drag.

This is a deliberately simple age/dispersion experiment.  In particular, a
single nominal Halley orbit cannot be reconstructed uniquely for 100--500 kyr
because planetary encounters make the backwards solution chaotic.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
import time

import h5py
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np
import rebound
import reboundx


SECONDS_PER_YEAR = 365.25 * 86400.0
AU_METRES = 149_597_870_700.0
C_AU_PER_YEAR = 299_792_458.0 * SECONDS_PER_YEAR / AU_METRES
G_SI = 6.67430e-11
SOLAR_MASS_KG = 1.98847e30
SOLAR_LUMINOSITY_W = 3.828e26
OBLIQUITY_RAD = np.deg2rad(23.43928)

# Numeric Horizons identifiers avoid ambiguous matches.  The outer planets are
# represented by their system barycentres, which include the satellite masses.
HORIZONS_BODIES = (
    ("Sun", "10"),
    ("Mercury", "199"),
    ("Venus", "299"),
    ("Earth", "399"),
    ("Moon", "301"),
    ("Mars", "499"),
    ("Jupiter", "5"),
    ("Saturn", "6"),
    ("Uranus", "7"),
    ("Neptune", "8"),
)
HALLEY_HORIZONS_QUERY = "DES=1P;CAP"


def validate_halley_target(sim: rebound.Simulation) -> None:
    """Reject ambiguous Horizons matches and invalid cached initial states."""
    halley_orbit = sim.particles["Halley"].orbit(primary=sim.particles["Sun"])
    if not (
        10.0 < halley_orbit.a < 30.0
        and 0.9 < halley_orbit.e < 1.0
        and np.deg2rad(140.0) < halley_orbit.inc < np.pi
    ):
        raise ValueError(
            "Horizons target failed the 1P/Halley orbit sanity check: "
            f"a={halley_orbit.a:g} au, e={halley_orbit.e:g}, "
            f"i={np.rad2deg(halley_orbit.inc):g} deg"
        )


@dataclass(frozen=True)
class DustRecord:
    hash_name: str
    release_age_years: float
    diameter_um: float
    beta: float
    ejection_speed_m_s: float


def beta_from_diameter(diameter_um: float, density: float, q_pr: float) -> float:
    """Radiation-to-gravity ratio for a spherical grain."""
    diameter_m = diameter_um * 1e-6
    return (
        3.0
        * SOLAR_LUMINOSITY_W
        * q_pr
        / (8.0 * np.pi * G_SI * SOLAR_MASS_KG * 299_792_458.0 * density * diameter_m)
    )


def initialize_solar_system(epoch: str, cache: Path | None) -> rebound.Simulation:
    """Load cached initial conditions or query JPL Horizons once per body."""
    if cache is not None and cache.exists():
        print(f"Loading initial conditions from {cache}", flush=True)
        sim = rebound.Simulation(str(cache))
        validate_halley_target(sim)
        return sim

    sim = rebound.Simulation()
    sim.units = ("yr", "AU", "Msun")
    for label, horizons_id in HORIZONS_BODIES:
        print(f"Horizons: {label} ({horizons_id})", flush=True)
        sim.add(horizons_id, date=epoch, hash=label)
    print(f"Horizons: 1P/Halley ({HALLEY_HORIZONS_QUERY})", flush=True)
    sim.add(HALLEY_HORIZONS_QUERY, date=epoch, hash="Halley")
    sim.N_active = len(HORIZONS_BODIES)
    sim.move_to_com()

    validate_halley_target(sim)

    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        sim.save_to_file(str(cache), delete_file=True)
        print(f"Cached initial conditions in {cache}", flush=True)
    return sim


def configure_integrator(
    sim: rebound.Simulation, integrator: str, dt_years: float
) -> None:
    sim.integrator = integrator
    sim.dt = math.copysign(abs(dt_years), sim.dt if sim.dt != 0.0 else 1.0)
    sim.testparticle_type = 0
    if integrator == "mercurius":
        sim.ri_mercurius.hillfac = 3.0
    elif integrator == "whfast":
        sim.ri_whfast.safe_mode = 0
        sim.ri_whfast.corrector = 11


def make_release_snapshots(
    initial: rebound.Simulation,
    ages: list[float],
    integrator: str,
    dt_years: float,
) -> dict[float, rebound.Simulation]:
    """Integrate once backwards and copy the system at each release age."""
    sim = initial.copy()
    configure_integrator(sim, integrator, dt_years)
    sim.dt = -abs(dt_years)
    snapshots = {}
    started = time.monotonic()
    for age in sorted(ages):
        print(f"Back-propagating 1P/Halley and planets to {age:g} yr", flush=True)
        sim.integrate(-age, exact_finish_time=1)
        snapshots[age] = sim.copy()
        elapsed = time.monotonic() - started
        print(f"  reached t={sim.t:g} yr in {elapsed:.1f} s", flush=True)
    return snapshots


def isotropic_unit_vectors(rng: np.random.Generator, count: int) -> np.ndarray:
    vectors = rng.normal(size=(count, 3))
    return vectors / np.linalg.norm(vectors, axis=1)[:, None]


def add_dust(
    sim: rebound.Simulation,
    age: float,
    diameters_um: list[float],
    particles_per_size: int,
    density: float,
    q_pr: float,
    ejection_speed_100um: float,
    rng: np.random.Generator,
    allow_unbound: bool,
) -> tuple[reboundx.Extras, list[DustRecord]]:
    """Release dust at Halley's state and enable radiation forces."""
    rebx = reboundx.Extras(sim)
    radiation = rebx.load_force("radiation_forces")
    rebx.add_force(radiation)
    radiation.params["c"] = C_AU_PER_YEAR
    sim.particles["Sun"].params["radiation_source"] = 1

    # Copy the source states before adding particles.  REBOUND can reallocate
    # its particle array in sim.add(), invalidating retained Particle objects.
    halley = sim.particles["Halley"]
    sun = sim.particles["Sun"]
    halley_state = np.array(
        [halley.x, halley.y, halley.z, halley.vx, halley.vy, halley.vz]
    )
    sun_state = np.array([sun.x, sun.y, sun.z, sun.vx, sun.vy, sun.vz])
    sun_mass = sun.m
    records = []
    velocity_scale = SECONDS_PER_YEAR / AU_METRES
    for diameter_um in diameters_um:
        beta = beta_from_diameter(diameter_um, density, q_pr)
        speed = ejection_speed_100um * np.sqrt(100.0 / diameter_um)
        directions = isotropic_unit_vectors(rng, particles_per_size)
        for index, direction in enumerate(directions):
            name = f"dust_a{age:g}_d{diameter_um:g}_{index:04d}"
            dv = speed * velocity_scale * direction
            relative_position = halley_state[:3] - sun_state[:3]
            relative_velocity = halley_state[3:] - sun_state[3:] + dv
            specific_energy = 0.5 * np.dot(relative_velocity, relative_velocity) - (
                sim.G * sun_mass * (1.0 - beta) / np.linalg.norm(relative_position)
            )
            if specific_energy >= 0.0 and not allow_unbound:
                raise ValueError(
                    f"{diameter_um:g} um grain is unbound at release "
                    f"(beta={beta:.5g}); choose a larger diameter or pass --allow-unbound"
                )
            sim.add(
                m=0.0,
                x=halley_state[0],
                y=halley_state[1],
                z=halley_state[2],
                vx=halley_state[3] + dv[0],
                vy=halley_state[4] + dv[1],
                vz=halley_state[5] + dv[2],
                hash=name,
            )
            sim.particles[-1].params["beta"] = beta
            records.append(DustRecord(name, age, diameter_um, beta, speed))
        print(
            f"  released {particles_per_size} x {diameter_um:g} um grains "
            f"(beta={beta:.5g}, v_ej={speed:.2f} m/s)",
            flush=True,
        )
    return rebx, records


def heliocentric_distance(particle: rebound.Particle, sun: rebound.Particle) -> float:
    return float(
        np.sqrt(
            (particle.x - sun.x) ** 2
            + (particle.y - sun.y) ** 2
            + (particle.z - sun.z) ** 2
        )
    )


def integrate_to_present(
    sim: rebound.Simulation,
    records: list[DustRecord],
    dt_years: float,
    checkpoint_years: float,
    min_distance_au: float,
    max_distance_au: float,
) -> set[str]:
    """Integrate a release branch to t=0 and remove clearly lost grains."""
    sim.dt = abs(dt_years)
    live = {record.hash_name for record in records}
    duration = -sim.t
    interval = min(checkpoint_years, max(duration, checkpoint_years))
    next_report = sim.t + interval
    started = time.monotonic()

    while sim.t < -1e-12:
        target = min(0.0, next_report)
        sim.integrate(target, exact_finish_time=1)
        sun = sim.particles["Sun"]
        lost = []
        for name in live:
            try:
                particle = sim.particles[name]
            except rebound.ParticleNotFound:
                lost.append(name)
                continue
            distance = heliocentric_distance(particle, sun)
            if (
                not np.isfinite(distance)
                or distance < min_distance_au
                or distance > max_distance_au
            ):
                lost.append(name)
        for name in lost:
            try:
                sim.remove(hash=name)
            except rebound.ParticleNotFound:
                pass
            live.discard(name)

        completed = 1.0 if duration == 0.0 else 1.0 - (-sim.t / duration)
        elapsed = time.monotonic() - started
        print(
            f"  forward {100.0 * completed:6.2f}% | t={sim.t:11.1f} yr | "
            f"survivors={len(live):4d} | {elapsed:.1f} s",
            flush=True,
        )
        next_report += interval
    return live


def elements_from_state(
    particle: rebound.Particle,
    sun: rebound.Particle,
    gravitational_constant: float,
    beta: float = 0.0,
) -> np.ndarray:
    """Return effective two-body (a,e,i,omega,Omega) from a state vector."""
    r = np.array([particle.x - sun.x, particle.y - sun.y, particle.z - sun.z])
    v = np.array([particle.vx - sun.vx, particle.vy - sun.vy, particle.vz - sun.vz])
    r_norm = np.linalg.norm(r)
    h = np.cross(r, v)
    h_norm = np.linalg.norm(h)
    mu = gravitational_constant * sun.m * (1.0 - beta)
    e_vector = np.cross(v, h) / mu - r / r_norm
    eccentricity = np.linalg.norm(e_vector)
    energy = 0.5 * np.dot(v, v) - mu / r_norm
    semimajor_axis = -mu / (2.0 * energy) if energy != 0.0 else np.inf
    inclination = np.arccos(np.clip(h[2] / h_norm, -1.0, 1.0))
    node = np.array([-h[1], h[0], 0.0])
    node_norm = np.linalg.norm(node)
    if node_norm == 0.0 or eccentricity == 0.0:
        longitude_node = 0.0
        argument_perihelion = 0.0
    else:
        longitude_node = np.arctan2(node[1], node[0]) % (2.0 * np.pi)
        cos_omega = np.dot(node, e_vector) / (node_norm * eccentricity)
        sin_omega = np.dot(np.cross(node, e_vector), h) / (
            node_norm * eccentricity * h_norm
        )
        argument_perihelion = np.arctan2(sin_omega, cos_omega) % (2.0 * np.pi)
    return np.array(
        [
            semimajor_axis,
            eccentricity,
            np.rad2deg(inclination),
            np.rad2deg(argument_perihelion),
            np.rad2deg(longitude_node),
        ]
    )


def collect_result(
    sim: rebound.Simulation,
    records: list[DustRecord],
    live: set[str],
) -> dict[str, np.ndarray]:
    count = len(records)
    states = np.full((count, 6), np.nan)
    elements = np.full((count, 5), np.nan)
    alive = np.zeros(count, dtype=bool)
    sun = sim.particles["Sun"]
    for index, record in enumerate(records):
        if record.hash_name not in live:
            continue
        particle = sim.particles[record.hash_name]
        states[index] = (
            particle.x - sun.x,
            particle.y - sun.y,
            particle.z - sun.z,
            particle.vx - sun.vx,
            particle.vy - sun.vy,
            particle.vz - sun.vz,
        )
        elements[index] = elements_from_state(particle, sun, sim.G, record.beta)
        alive[index] = True

    halley_elements = elements_from_state(sim.particles["Halley"], sun, sim.G)
    planet_elements = {
        name: elements_from_state(sim.particles[name], sun, sim.G)
        for name in ("Earth", "Jupiter")
    }
    return {
        "states": states,
        "elements": elements,
        "alive": alive,
        "diameter_um": np.array([record.diameter_um for record in records]),
        "beta": np.array([record.beta for record in records]),
        "ejection_speed_m_s": np.array(
            [record.ejection_speed_m_s for record in records]
        ),
        "halley_elements": halley_elements,
        "earth_elements": planet_elements["Earth"],
        "jupiter_elements": planet_elements["Jupiter"],
    }


def orbit_track(elements: np.ndarray, samples: int = 500) -> np.ndarray | None:
    a, eccentricity, inclination, argument_perihelion, longitude_node = elements
    if not np.all(np.isfinite(elements)) or a <= 0.0 or eccentricity >= 1.0:
        return None
    anomaly = np.linspace(0.0, 2.0 * np.pi, samples)
    radius = a * (1.0 - eccentricity**2) / (1.0 + eccentricity * np.cos(anomaly))
    inc = np.deg2rad(inclination)
    omega = np.deg2rad(argument_perihelion)
    node = np.deg2rad(longitude_node)
    argument_latitude = omega + anomaly
    x = radius * (
        np.cos(node) * np.cos(argument_latitude)
        - np.sin(node) * np.sin(argument_latitude) * np.cos(inc)
    )
    y = radius * (
        np.sin(node) * np.cos(argument_latitude)
        + np.cos(node) * np.sin(argument_latitude) * np.cos(inc)
    )
    z = radius * np.sin(argument_latitude) * np.sin(inc)
    y_equatorial = y * np.cos(OBLIQUITY_RAD) - z * np.sin(OBLIQUITY_RAD)
    return np.column_stack((x, y_equatorial))


def draw_orbits(
    ax: plt.Axes,
    result: dict[str, np.ndarray],
    age: float,
    norm: mpl.colors.Normalize,
    cmap: mpl.colors.Colormap,
    full_orbit: bool = False,
) -> None:
    segments = []
    colours = []
    for elements, diameter, alive in zip(
        result["elements"], result["diameter_um"], result["alive"]
    ):
        if not alive:
            continue
        track = orbit_track(elements)
        if track is not None:
            segments.append(track)
            colours.append(diameter)
    if segments:
        collection = LineCollection(segments, cmap=cmap, norm=norm, lw=0.45, alpha=0.18)
        collection.set_array(np.asarray(colours))
        ax.add_collection(collection)

    for key, style in (
        ("earth_elements", {"color": "0.4", "ls": "--", "lw": 0.7}),
        ("jupiter_elements", {"color": "0.4", "ls": "-", "lw": 0.8}),
        ("halley_elements", {"color": "black", "ls": "-", "lw": 1.2}),
    ):
        track = orbit_track(result[key])
        if track is not None:
            ax.plot(track[:, 0], track[:, 1], **style)
    if "halley_release_elements" in result:
        release_track = orbit_track(result["halley_release_elements"])
        if release_track is not None:
            ax.plot(
                release_track[:, 0],
                release_track[:, 1],
                color="#009E73",
                ls="-.",
                lw=1.2,
            )
    ax.scatter(0.0, 0.0, s=13, color="#f28e2b", zorder=5)
    limit = 6.0
    if full_orbit and np.any(result["alive"]):
        bound_elements = result["elements"][result["alive"]]
        aphelia = bound_elements[:, 0] * (1.0 + bound_elements[:, 1])
        limit = max(limit, 1.05 * np.nanmax(aphelia))
        ax.text(
            0.03,
            0.04,
            rf"$Q={np.nanmin(aphelia):.1f}$--${np.nanmax(aphelia):.1f}$ au",
            transform=ax.transAxes,
            fontsize=7.5,
        )
    ax.set(
        xlim=(-limit, limit),
        ylim=(-limit, limit),
        aspect="equal",
        xlabel="$x$ (au)",
        ylabel="$y$ (au)",
        title=f"Release age: {age:g} yr",
    )
    ax.grid(alpha=0.18, lw=0.4)


def circular_std_degrees(angles_degrees: np.ndarray) -> float:
    angles = np.deg2rad(angles_degrees[np.isfinite(angles_degrees)])
    if len(angles) == 0:
        return np.nan
    resultant = np.abs(np.mean(np.exp(1j * angles)))
    return float(np.rad2deg(np.sqrt(max(0.0, -2.0 * np.log(max(resultant, 1e-15))))))


def write_outputs(
    output_dir: Path,
    results: dict[float, dict[str, np.ndarray]],
    config: dict,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "config.json").open("w") as handle:
        json.dump(config, handle, indent=2)

    with h5py.File(output_dir / "halley_dust_results.h5", "w") as handle:
        handle.attrs["config_json"] = json.dumps(config)
        for age, result in results.items():
            group = handle.create_group(f"age_{age:g}_yr")
            group.attrs["release_age_years"] = age
            for key, values in result.items():
                group.create_dataset(key, data=values, compression="gzip")

    with (output_dir / "dispersion_summary.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "release_age_years",
                "diameter_um",
                "released",
                "surviving",
                "node_circular_std_deg",
                "inclination_std_deg",
            ]
        )
        for age, result in results.items():
            for diameter in np.unique(result["diameter_um"]):
                selected = (result["diameter_um"] == diameter) & result["alive"]
                released = int(np.sum(result["diameter_um"] == diameter))
                nodes = result["elements"][selected, 4]
                inclinations = result["elements"][selected, 2]
                writer.writerow(
                    [
                        age,
                        diameter,
                        released,
                        int(np.sum(selected)),
                        circular_std_degrees(nodes),
                        float(np.nanstd(inclinations)) if len(inclinations) else np.nan,
                    ]
                )

    ages = sorted(results)
    norm = mpl.colors.LogNorm(
        vmin=min(config["diameters_um"]), vmax=max(config["diameters_um"])
    )
    cmap = mpl.colormaps["turbo"]
    rows = int(np.ceil(len(ages) / 2))
    fig, axes = plt.subplots(
        rows, 2, figsize=(7.1, 3.25 * rows), constrained_layout=True
    )
    axes = np.atleast_1d(axes).ravel()
    for axis, age in zip(axes, ages):
        draw_orbits(axis, results[age], age, norm, cmap)
    for axis in axes[len(ages) :]:
        axis.set_visible(False)
    scale = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
    colourbar = fig.colorbar(scale, ax=list(axes[: len(ages)]), pad=0.015)
    colourbar.set_label(r"Diameter ($\mu$m)")
    fig.savefig(output_dir / "halley_dust_orbit_comparison.pdf")
    plt.close(fig)

    fig, axes = plt.subplots(
        rows, 2, figsize=(7.1, 3.25 * rows), constrained_layout=True
    )
    axes = np.atleast_1d(axes).ravel()
    for axis, age in zip(axes, ages):
        draw_orbits(axis, results[age], age, norm, cmap, full_orbit=True)
    for axis in axes[len(ages) :]:
        axis.set_visible(False)
    scale = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
    colourbar = fig.colorbar(scale, ax=list(axes[: len(ages)]), pad=0.015)
    colourbar.set_label(r"Diameter ($\mu$m)")
    fig.savefig(output_dir / "halley_dust_orbit_comparison_full.pdf")
    plt.close(fig)

    for age in ages:
        fig, ax = plt.subplots(figsize=(3.35, 3.35), constrained_layout=True)
        draw_orbits(ax, results[age], age, norm, cmap)
        scale = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
        colourbar = fig.colorbar(scale, ax=ax, pad=0.015)
        colourbar.set_label(r"Diameter ($\mu$m)")
        fig.savefig(output_dir / f"halley_dust_orbits_{age:g}yr.pdf")
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(3.35, 3.35), constrained_layout=True)
        draw_orbits(ax, results[age], age, norm, cmap, full_orbit=True)
        scale = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
        colourbar = fig.colorbar(scale, ax=ax, pad=0.015)
        colourbar.set_label(r"Diameter ($\mu$m)")
        fig.savefig(output_dir / f"halley_dust_orbits_{age:g}yr_full.pdf")
        plt.close(fig)

    fig, axes = plt.subplots(
        rows, 2, figsize=(7.1, 2.8 * rows), constrained_layout=True
    )
    axes = np.atleast_1d(axes).ravel()
    for axis, age in zip(axes, ages):
        result = results[age]
        selected = result["alive"] & np.all(np.isfinite(result["elements"]), axis=1)
        points = axis.scatter(
            result["elements"][selected, 4],
            result["elements"][selected, 2],
            c=result["diameter_um"][selected],
            cmap=cmap,
            norm=norm,
            s=9,
            alpha=0.65,
        )
        axis.set(
            xlim=(0.0, 360.0),
            ylim=(0.0, 180.0),
            xlabel=r"$\Omega$ (deg)",
            ylabel=r"$i$ (deg)",
            title=f"Release age: {age:g} yr",
        )
        axis.grid(alpha=0.2, lw=0.4)
    for axis in axes[len(ages) :]:
        axis.set_visible(False)
    if ages:
        colourbar = fig.colorbar(points, ax=list(axes[: len(ages)]), pad=0.015)
        colourbar.set_label(r"Diameter ($\mu$m)")
    fig.savefig(output_dir / "halley_dust_node_dispersion.pdf")
    plt.close(fig)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ages", nargs="+", type=float, default=[1e3, 1e4, 1e5, 5e5])
    parser.add_argument(
        "--diameters", nargs="+", type=float, default=[100.0, 300.0, 1000.0]
    )
    parser.add_argument("--particles-per-size", type=int, default=16)
    parser.add_argument("--epoch", default="2025-01-01 00:00")
    parser.add_argument(
        "--density", type=float, default=1000.0, help="grain density in kg/m^3"
    )
    parser.add_argument(
        "--q-pr", type=float, default=1.0, help="radiation-pressure efficiency"
    )
    parser.add_argument(
        "--ejection-speed",
        type=float,
        default=10.0,
        help="ejection speed at 100 um in m/s; speed scales as diameter^-1/2",
    )
    parser.add_argument("--dt-days", type=float, default=3.6525)
    parser.add_argument(
        "--integrator", choices=("mercurius", "whfast"), default="mercurius"
    )
    parser.add_argument("--checkpoint-years", type=float, default=1000.0)
    parser.add_argument("--min-distance-au", type=float, default=0.03)
    parser.add_argument("--max-distance-au", type=float, default=1000.0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--allow-unbound",
        action="store_true",
        help="allow grains with non-negative release energy under reduced solar gravity",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("halley_dust_output"))
    parser.add_argument(
        "--initial-cache",
        type=Path,
        default=None,
        help="cached REBOUND initial conditions (default: OUTPUT_DIR/halley_initial_2025.bin)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    ages = sorted(set(args.ages))
    if not ages or min(ages) <= 0.0:
        raise ValueError("All release ages must be positive")
    if args.particles_per_size < 1:
        raise ValueError("--particles-per-size must be at least one")
    if min(args.diameters) <= 0.0:
        raise ValueError("All particle diameters must be positive")

    output_dir = args.output_dir.resolve()
    cache = args.initial_cache
    if cache is None:
        safe_epoch = args.epoch.split()[0].replace("-", "")
        cache = output_dir / f"halley_initial_{safe_epoch}.bin"
    dt_years = args.dt_days / 365.25

    initial = initialize_solar_system(args.epoch, cache.resolve())
    snapshots = make_release_snapshots(initial, ages, args.integrator, dt_years)
    rng = np.random.default_rng(args.seed)
    results = {}
    for age in ages:
        print(f"\nRelease branch: {age:g} yr", flush=True)
        sim = snapshots[age]
        configure_integrator(sim, args.integrator, dt_years)
        rebx, records = add_dust(
            sim,
            age,
            args.diameters,
            args.particles_per_size,
            args.density,
            args.q_pr,
            args.ejection_speed,
            rng,
            args.allow_unbound,
        )
        release_result = collect_result(
            sim, records, {record.hash_name for record in records}
        )
        # Keep the Extras instance alive while REBOUND calls its C force.
        _ = rebx
        live = integrate_to_present(
            sim,
            records,
            dt_years,
            args.checkpoint_years,
            args.min_distance_au,
            args.max_distance_au,
        )
        results[age] = collect_result(sim, records, live)
        results[age]["release_elements"] = release_result["elements"]
        results[age]["release_states"] = release_result["states"]
        results[age]["halley_release_elements"] = release_result["halley_elements"]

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
        "checkpoint_years": args.checkpoint_years,
        "seed": args.seed,
        "rebound_version": rebound.__version__,
        "reboundx_version": reboundx.__version__,
    }
    write_outputs(output_dir, results, config)
    print(f"\nResults written to {output_dir}", flush=True)


if __name__ == "__main__":
    main()
