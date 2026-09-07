#!/usr/bin/env python3
"""Quick softened Gaussian-ring Halley model with Jupiter and averaged PR drag.

The Jupiter acceleration is averaged numerically over both Keplerian orbits,
then projected into Fitzpatrick's Gauss planetary equations (I.53--I.58).
PR drag follows his orbit-averaged
Equations (10.183) and (10.185).  This is a secular diagnostic: encounters and
mean-motion resonances are deliberately averaged away.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import h5py
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np

import halley_secular_model as common

MU = common.MU
C = common.C
MJ = common.MJ
AJ = common.AJ
GMJ = MU * MJ
HALLEY = common.HALLEY.copy()
JUPITER = np.array([AJ, 0.04849, 1.3033, (14.331 - 100.464) % 360.0, 100.464])


def ring_points(elements, eccentric_anomaly):
    """Positions and exact Keplerian time weights on a uniform E grid."""
    a, e, inc, omega, node = elements
    inc, omega, node = np.deg2rad([inc, omega, node])
    E = eccentric_anomaly
    den = 1.0 - e * np.cos(E)
    cosf = (np.cos(E) - e) / den
    sinf = np.sqrt(1.0 - e * e) * np.sin(E) / den
    f = np.arctan2(sinf, cosf)
    r = a * den
    cO, sO = np.cos(node), np.sin(node)
    co, so = np.cos(omega), np.sin(omega)
    ci, si = np.cos(inc), np.sin(inc)
    p_hat = np.array([cO * co - sO * so * ci, sO * co + cO * so * ci, so * si])
    q_hat = np.array([-cO * so - sO * co * ci, -sO * so + cO * co * ci, co * si])
    h_hat = np.cross(p_hat, q_hat)
    xyz = r[:, None] * (cosf[:, None] * p_hat + sinf[:, None] * q_hat)
    # dM = (1-e cos E)dE; weights sum to one on this periodic midpoint grid.
    weights = den / len(E)
    return xyz, f, r, h_hat, weights


class GaussianJupiter:
    """Double orbit average of Jupiter's heliocentric disturbing acceleration."""

    def __init__(self, quadrature=192, softening_au=0.1):
        self.eccentric_anomaly = (
            2 * np.pi * (np.arange(quadrature, dtype=float) + 0.5) / quadrature
        )
        jupiter_ring = ring_points(JUPITER, self.eccentric_anomaly)
        self.jupiter_xyz = jupiter_ring[0]
        self.jupiter_weights = jupiter_ring[4]
        self.softening2 = softening_au**2
        rj2 = np.sum(self.jupiter_xyz**2, axis=1)
        self.indirect = self.jupiter_xyz / rj2[:, None] ** 1.5

    def rates(self, elements, beta=0.0):
        """Return orbit-averaged [da,de,di,domega,dOmega]/dt."""
        a, e, inc_deg, omega_deg, _ = elements
        if not valid(elements):
            return np.full(5, np.nan)
        mu = MU * (1.0 - beta)
        xyz, f, r, h_hat, weights = ring_points(elements, self.eccentric_anomaly)
        delta = self.jupiter_xyz[None, :, :] - xyz[:, None, :]
        d2 = np.sum(delta**2, axis=2) + self.softening2
        acceleration = GMJ * np.sum(
            (delta / d2[:, :, None] ** 1.5 - self.indirect[None, :, :])
            * self.jupiter_weights[None, :, None],
            axis=1,
        )
        r_hat = xyz / r[:, None]
        t_hat = np.cross(h_hat[None, :], r_hat)
        radial = np.sum(acceleration * r_hat, axis=1)
        transverse = np.sum(acceleration * t_hat, axis=1)
        normal = acceleration @ h_hat

        p = a * (1.0 - e * e)
        h = np.sqrt(mu * p)
        sinf, cosf = np.sin(f), np.cos(f)
        inc = np.deg2rad(inc_deg)
        omega = np.deg2rad(omega_deg)
        u = omega + f
        sini = np.sin(inc)
        da = 2.0 * a * a / h * (e * sinf * radial + p / r * transverse)
        de = (p * sinf * radial + ((p + r) * cosf + r * e) * transverse) / h
        di = r * np.cos(u) * normal / h
        dnode = r * np.sin(u) * normal / (h * sini)
        domega = (-p * cosf * radial + (p + r) * sinf * transverse) / (h * e) - np.cos(
            inc
        ) * dnode

        # Eccentric-anomaly weights implement Fitzpatrick's time average.
        # The doubly averaged conservative disturbing function is independent
        # of mean anomaly, so Jupiter's secular da/dt is exactly zero.  Setting
        # it explicitly prevents finite-quadrature leakage from accumulating.
        out = np.array(
            [
                0.0,
                np.sum(weights * de),
                np.sum(weights * di),
                np.sum(weights * domega),
                np.sum(weights * dnode),
            ]
        )
        om = 1.0 - e * e
        out[0] += -(beta * MU / C) * (2.0 + 3.0 * e * e) / (a * om**1.5)
        out[1] += -(5.0 * beta * MU / (2.0 * C)) * e / (a * a * np.sqrt(om))
        out[2:] = np.rad2deg(out[2:])
        return out


def valid(elements):
    a, e, inc, _, _ = elements
    return bool(
        np.all(np.isfinite(elements))
        and a > 0
        and 0 < e < 0.999999
        and 1e-4 < inc < 179.9999
        and a * (1.0 - e) > 0.03
        and a * (1.0 + e) < 1000.0
    )


def rk4_step(model, elements, beta, dt):
    k1 = model.rates(elements, beta)
    k2 = model.rates(elements + 0.5 * dt * k1, beta)
    k3 = model.rates(elements + 0.5 * dt * k2, beta)
    k4 = model.rates(elements + dt * k3, beta)
    result = elements + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
    result[3:] %= 360.0
    return result


def integrate(model, elements, beta, duration, step):
    result = np.array(elements, dtype=float, copy=True)
    nstep = max(1, int(np.ceil(abs(duration) / step)))
    dt = duration / nstep
    for _ in range(nstep):
        result = rk4_step(model, result, beta, dt)
        if not valid(result):
            return np.full(5, np.nan), False
    return result, True


def release(comet, diameters, count, density, qpr, speed, rng):
    """Release grains at perihelion; speed=0 gives deterministic size tracks."""
    return common.release(comet, diameters, count, density, qpr, speed, rng)


def draw(ax, result, age, norm, cmap, full=False):
    segments, colours = [], []
    for el, diameter, alive in zip(
        result["elements"], result["diameter_um"], result["alive"]
    ):
        orbit = common.track(el) if alive else None
        if orbit is not None:
            segments.append(orbit)
            colours.append(diameter)
    if segments:
        lines = LineCollection(segments, cmap=cmap, norm=norm, lw=1.0, alpha=0.9)
        lines.set_array(np.asarray(colours))
        ax.add_collection(lines)
    halley = common.track(HALLEY)
    ax.plot(halley[:, 0], halley[:, 1], color="black", lw=1.0, label="1P/Halley")
    theta = np.linspace(0, 2 * np.pi, 400)
    ax.plot(np.cos(theta), np.sin(theta), color=".45", ls="--", lw=0.65)
    ax.plot(AJ * np.cos(theta), AJ * np.sin(theta), color=".45", lw=0.65)
    ax.scatter(0, 0, color="#f28e2b", s=15, zorder=5)
    limit = 6.0
    if full and np.any(result["alive"]):
        els = result["elements"][result["alive"]]
        aphelia = els[:, 0] * (1.0 + els[:, 1])
        limit = max(limit, 1.05 * np.nanmax(aphelia))
        ax.text(
            0.03,
            0.04,
            rf"$Q={np.nanmin(aphelia):.1f}$--${np.nanmax(aphelia):.1f}$ au",
            transform=ax.transAxes,
            fontsize=8,
        )
    ax.set(
        xlim=(-limit, limit),
        ylim=(-limit, limit),
        aspect="equal",
        xlabel="$x$ (au)",
        ylabel="$y$ (au)",
        title=f"{age / 1000:g} kyr",
    )
    ax.grid(alpha=0.18, lw=0.4)


def write_outputs(output_dir, results, config):
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    with h5py.File(output_dir / "halley_gauss_results.h5", "w") as handle:
        handle.attrs["config_json"] = json.dumps(config)
        for age, result in results.items():
            group = handle.create_group(f"age_{age:g}_yr")
            for name, value in result.items():
                group.create_dataset(name, data=value, compression="gzip")
    with (output_dir / "orbit_summary.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "age_yr",
                "diameter_um",
                "alive",
                "a_au",
                "e",
                "q_au",
                "Q_au",
                "i_deg",
                "omega_deg",
                "node_deg",
            ]
        )
        for age, result in results.items():
            for diameter, alive, el in zip(
                result["diameter_um"], result["alive"], result["elements"]
            ):
                writer.writerow(
                    [
                        age,
                        diameter,
                        int(alive),
                        el[0],
                        el[1],
                        el[0] * (1 - el[1]),
                        el[0] * (1 + el[1]),
                        el[2],
                        el[3],
                        el[4],
                    ]
                )

    mpl.rcParams.update(
        {"font.size": 9.0, "axes.labelsize": 9.0, "axes.titlesize": 9.0}
    )
    ages = sorted(results)
    ncol = min(3, len(ages))
    nrow = int(np.ceil(len(ages) / ncol))
    norm = mpl.colors.LogNorm(min(config["diameters_um"]), max(config["diameters_um"]))
    cmap = mpl.colormaps["plasma"]
    for full, suffix in [(False, ""), (True, "_full")]:
        fig, axes = plt.subplots(
            nrow, ncol, figsize=(7.1, 2.45 * nrow), constrained_layout=True
        )
        axes = np.atleast_1d(axes).ravel()
        for ax, age in zip(axes, ages):
            draw(ax, results[age], age, norm, cmap, full)
        for ax in axes[len(ages) :]:
            ax.set_visible(False)
        fig.colorbar(
            mpl.cm.ScalarMappable(norm=norm, cmap=cmap),
            ax=list(axes[: len(ages)]),
            pad=0.012,
            label=r"Diameter ($\mu$m)",
        )
        fig.savefig(output_dir / f"halley_gauss_orbit_comparison{suffix}.pdf")
        plt.close(fig)
    for age in ages:
        for full, suffix in [(False, ""), (True, "_full")]:
            fig, ax = plt.subplots(figsize=(3.35, 3.35), constrained_layout=True)
            draw(ax, results[age], age, norm, cmap, full)
            fig.colorbar(
                mpl.cm.ScalarMappable(norm=norm, cmap=cmap),
                ax=ax,
                pad=0.012,
                label=r"Diameter ($\mu$m)",
            )
            fig.savefig(output_dir / f"halley_gauss_orbits_{age:g}yr{suffix}.pdf")
            plt.close(fig)

    fig, axes = plt.subplots(
        nrow, ncol, figsize=(7.1, 2.2 * nrow), constrained_layout=True
    )
    axes = np.atleast_1d(axes).ravel()
    points = None
    for ax, age in zip(axes, ages):
        result = results[age]
        alive = result["alive"]
        points = ax.scatter(
            result["elements"][alive, 4],
            result["elements"][alive, 2],
            c=result["diameter_um"][alive],
            cmap=cmap,
            norm=norm,
            s=18,
        )
        ax.set(
            xlim=(0, 360),
            ylim=(0, 180),
            xlabel=r"$\Omega$ (deg)",
            ylabel=r"$i$ (deg)",
            title=f"{age / 1000:g} kyr",
        )
        ax.grid(alpha=0.2, lw=0.4)
    for ax in axes[len(ages) :]:
        ax.set_visible(False)
    if points is not None:
        fig.colorbar(
            points, ax=list(axes[: len(ages)]), pad=0.012, label=r"Diameter ($\mu$m)"
        )
    fig.savefig(output_dir / "halley_gauss_node_dispersion.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ages",
        nargs="+",
        type=float,
        default=[1e3, 5e3, 1e4, 2e4, 3e4, 4e4, 5e4, 6e4, 7e4, 8e4, 9e4, 1e5],
    )
    parser.add_argument(
        "--diameters", nargs="+", type=float, default=[100.0, 300.0, 1000.0]
    )
    parser.add_argument("--particles-per-size", type=int, default=1)
    parser.add_argument("--density", type=float, default=1000.0)
    parser.add_argument("--q-pr", type=float, default=1.0)
    parser.add_argument("--ejection-speed", type=float, default=0.0)
    parser.add_argument("--step-years", type=float, default=200.0)
    parser.add_argument("--quadrature", type=int, default=192)
    parser.add_argument("--softening-au", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--allow-unbound", action="store_true")
    parser.add_argument(
        "--output-dir", type=Path, default=Path("halley_dust_output/gauss")
    )
    args = parser.parse_args()
    ages = sorted(set(args.ages))
    model = GaussianJupiter(args.quadrature, args.softening_au)
    rng = np.random.default_rng(args.seed)
    results = {}
    for age in ages:
        comet, comet_ok = integrate(model, HALLEY, 0.0, -age, args.step_years)
        if not comet_ok:
            raise RuntimeError(
                f"Halley Gaussian-ring branch became invalid at {age:g} yr"
            )
        released, sizes, betas = release(
            comet,
            args.diameters,
            args.particles_per_size,
            args.density,
            args.q_pr,
            args.ejection_speed,
            rng,
        )
        bound = (
            np.isfinite(released[:, 0]) & (released[:, 0] > 0) & (released[:, 1] < 1)
        )
        if not args.allow_unbound and not np.all(bound):
            raise ValueError(
                f"Unbound release for diameters {np.unique(sizes[~bound]).tolist()} um; choose larger grains or pass --allow-unbound"
            )
        final = np.full_like(released, np.nan)
        alive = np.zeros(len(released), dtype=bool)
        for index in np.flatnonzero(bound):
            final[index], alive[index] = integrate(
                model, released[index], betas[index], age, args.step_years
            )
        results[age] = dict(
            elements=final,
            alive=alive,
            diameter_um=sizes,
            beta=betas,
            release_elements=released,
            comet_release_elements=comet,
        )
        print(f"{age / 1000:6g} kyr: {alive.sum():2d}/{len(alive)} grains retained")
    config = dict(
        model="softened double-averaged Gaussian Jupiter ring + Fitzpatrick orbit-averaged PR drag",
        references=["Fitzpatrick I.53--I.58", "Fitzpatrick 10.182--10.188"],
        ages_years=ages,
        diameters_um=args.diameters,
        particles_per_size=args.particles_per_size,
        density_kg_m3=args.density,
        q_pr=args.q_pr,
        ejection_speed_100um_m_s=args.ejection_speed,
        step_years=args.step_years,
        eccentric_anomaly_points_per_ring=args.quadrature,
        plummer_softening_au=args.softening_au,
        seed=args.seed,
        warning="Secular ring average smooths close encounters and removes mean-motion resonances; test quadrature, step, and softening convergence.",
    )
    write_outputs(args.output_dir.resolve(), results, config)
    print(f"Results written to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
