#!/usr/bin/env python3
"""Compare direct REBOUNDx and Gaussian orbit-averaged Halley dust models."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import h5py
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np

import halley_secular_model as common


AGES = [1e3, 5e3, 1e4, 2e4, 1e5]
SIZES = [100.0, 300.0, 1000.0]


def group(handle, age):
    return handle[f"age_{age:g}_yr"]


def q_from_elements(elements):
    return elements[..., 0] * (1.0 - elements[..., 1])


def Q_from_elements(elements):
    return elements[..., 0] * (1.0 + elements[..., 1])


def percentiles(values):
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    return np.percentile(values, [16, 50, 84]) if len(values) else np.full(3, np.nan)


def selected(group_handle, diameter, name="elements"):
    mask = np.asarray(group_handle["alive"][:], bool)
    mask &= np.isclose(group_handle["diameter_um"][:], diameter)
    return group_handle[name][:][mask], mask


def paired_Q(final_group, release_group, diameter):
    final, mask = selected(final_group, diameter)
    release = release_group["release_elements"][:][mask]
    return Q_from_elements(final), Q_from_elements(release)


def plot_Q_history(direct, release, gauss, output):
    mpl.rcParams.update({"font.size": 9, "axes.labelsize": 9, "legend.fontsize": 7.5})
    colours = mpl.colormaps["plasma"](mpl.colors.LogNorm(min(SIZES), max(SIZES))(SIZES))
    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(3.35, 5.25), sharex=True, constrained_layout=True
    )
    for diameter, colour in zip(SIZES, colours):
        for model, handles, release_handles, style, marker in (
            ("REBOUNDx", direct, release, "-", "o"),
            ("Gaussian", gauss, gauss, "--", "s"),
        ):
            present_stats, delta_stats = [], []
            for age in AGES:
                final_group = group(handles, age)
                release_group = group(release_handles, age)
                present, initial = paired_Q(final_group, release_group, diameter)
                present_stats.append(percentiles(present))
                delta_stats.append(percentiles(present - initial))
            present_stats = np.asarray(present_stats)
            delta_stats = np.asarray(delta_stats)
            label = rf"{diameter:g} $\mu$m, {model}"
            top.plot(
                np.asarray(AGES) / 1000,
                present_stats[:, 1],
                style,
                marker=marker,
                ms=3.2,
                lw=1.05,
                color=colour,
                label=label,
            )
            top.fill_between(
                np.asarray(AGES) / 1000,
                present_stats[:, 0],
                present_stats[:, 2],
                color=colour,
                alpha=0.10 if model == "REBOUNDx" else 0.05,
            )
            bottom.plot(
                np.asarray(AGES) / 1000,
                delta_stats[:, 1],
                style,
                marker=marker,
                ms=3.2,
                lw=1.05,
                color=colour,
            )
            bottom.fill_between(
                np.asarray(AGES) / 1000,
                delta_stats[:, 0],
                delta_stats[:, 2],
                color=colour,
                alpha=0.10 if model == "REBOUNDx" else 0.05,
            )
    top.set(ylabel=r"Present-day $Q$ (au)")
    bottom.axhline(0, color="0.25", lw=0.7)
    bottom.set(
        xlabel="Propagation time (kyr)", ylabel=r"$Q_{\rm now}-Q_{\rm release}$ (au)"
    )
    for ax in (top, bottom):
        ax.set_xscale("log")
        ax.set_xticks([1, 5, 10, 20, 100], labels=["1", "5", "10", "20", "100"])
        ax.grid(alpha=0.2, lw=0.4)
    top.legend(ncol=1, loc="best", handlelength=2.4)
    fig.savefig(output / "halley_Q_vs_time.pdf")
    plt.close(fig)


def crossings(diameters, delta):
    order = np.argsort(diameters)
    x, y = np.asarray(diameters)[order], np.asarray(delta)[order]
    found = []
    for index in range(len(x) - 1):
        if y[index] == 0:
            found.append(x[index])
        elif y[index] * y[index + 1] < 0:
            fraction = -y[index] / (y[index + 1] - y[index])
            found.append(
                np.exp(np.log(x[index]) + fraction * np.log(x[index + 1] / x[index]))
            )
    return found


def plot_size_threshold(direct, release, sweep, output):
    fig, axes = plt.subplots(3, 2, figsize=(7.1, 8.0), constrained_layout=True)
    axes = axes.ravel()
    rows = []
    age_colours = mpl.colormaps["viridis"](np.linspace(0.1, 0.9, len(AGES)))
    for ax, age, colour in zip(axes, AGES, age_colours):
        secular = group(sweep, age)
        diameter = secular["diameter_um"][:]
        final_Q = Q_from_elements(secular["elements"][:])
        release_Q = Q_from_elements(secular["release_elements"][:])
        delta = final_Q - release_Q
        order = np.argsort(diameter)
        ax.plot(diameter[order], delta[order], color=colour, lw=1.25, label="Gaussian")
        direct_group = group(direct, age)
        release_group = group(release, age)
        for size in SIZES:
            present, initial = paired_Q(direct_group, release_group, size)
            stat = percentiles(present - initial)
            ax.errorbar(
                size,
                stat[1],
                yerr=[[stat[1] - stat[0]], [stat[2] - stat[1]]],
                fmt="o",
                ms=4,
                color="black",
                capsize=2,
            )
        changes = crossings(diameter, delta)
        for value in changes:
            ax.axvline(value, color="0.35", ls=":", lw=0.7)
            rows.append((age, value))
        if not changes:
            rows.append((age, np.nan))
        ax.axhline(0, color="0.35", lw=0.7)
        ax.set_xscale("log")
        ax.set(
            title=f"{age / 1000:g} kyr",
            xlabel=r"Diameter ($\mu$m)",
            ylabel=r"$\Delta Q$ (au)",
        )
        ax.grid(alpha=0.2, lw=0.4)
    axes[-1].set_visible(False)
    axes[0].legend(["Gaussian sweep", "REBOUNDx median"], fontsize=8)
    fig.savefig(output / "halley_delta_Q_vs_size.pdf")
    plt.close(fig)
    with (output / "Q_sign_crossings.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["propagation_age_yr", "diameter_crossing_um"])
        writer.writerows(rows)


def add_orbits(ax, elements, diameters, alive, norm, cmap):
    segments, colours = [], []
    for element, diameter, keep in zip(elements, diameters, alive):
        orbit = common.track(element) if keep else None
        if orbit is not None:
            segments.append(orbit)
            colours.append(diameter)
    if segments:
        collection = LineCollection(segments, cmap=cmap, norm=norm, lw=0.45, alpha=0.22)
        collection.set_array(np.asarray(colours))
        ax.add_collection(collection)


def plot_orbit_comparison(direct, release, gauss, output):
    norm = mpl.colors.LogNorm(min(SIZES), max(SIZES))
    cmap = mpl.colormaps["plasma"]
    fig, axes = plt.subplots(5, 2, figsize=(7.1, 15.0), constrained_layout=True)
    theta = np.linspace(0, 2 * np.pi, 500)
    for row, age in enumerate(AGES):
        dg, rg, gg = group(direct, age), group(release, age), group(gauss, age)
        panels = (
            (
                axes[row, 0],
                dg,
                rg["halley_release_elements"][:],
                dg["halley_elements"][:],
                "REBOUNDx",
            ),
            (
                axes[row, 1],
                gg,
                gg["comet_release_elements"][:],
                common.HALLEY,
                "Gaussian secular",
            ),
        )
        maxima = []
        for data in (dg, gg):
            keep = np.asarray(data["alive"][:], bool)
            maxima.extend(Q_from_elements(data["elements"][:][keep]))
        limit = max(6.0, 1.04 * np.nanmax(maxima))
        for ax, data, release_halley, present_halley, title in panels:
            add_orbits(
                ax,
                data["elements"][:],
                data["diameter_um"][:],
                np.asarray(data["alive"][:], bool),
                norm,
                cmap,
            )
            release_track = common.track(release_halley)
            present_track = common.track(present_halley)
            ax.plot(
                release_track[:, 0],
                release_track[:, 1],
                color="#009E73",
                ls="-.",
                lw=1.25,
                label="Halley at release",
            )
            ax.plot(
                present_track[:, 0],
                present_track[:, 1],
                color="black",
                lw=1.05,
                label="Halley today",
            )
            ax.plot(np.cos(theta), np.sin(theta), color="0.5", ls="--", lw=0.65)
            ax.plot(
                common.AJ * np.cos(theta),
                common.AJ * np.sin(theta),
                color="0.5",
                lw=0.65,
            )
            ax.scatter(0, 0, color="#f28e2b", s=14, zorder=5)
            ax.set(
                xlim=(-limit, limit),
                ylim=(-limit, limit),
                aspect="equal",
                xlabel="$x$ (au)",
                ylabel="$y$ (au)",
                title=f"{title}: {age / 1000:g} kyr",
            )
            ax.grid(alpha=0.18, lw=0.4)
    axes[0, 0].legend(fontsize=8, loc="best")
    fig.colorbar(
        mpl.cm.ScalarMappable(norm=norm, cmap=cmap),
        ax=list(axes.ravel()),
        pad=0.012,
        label=r"Diameter ($\mu$m)",
    )
    fig.savefig(output / "halley_reboundx_gaussian_orbits_full.pdf")
    plt.close(fig)


def write_summary(direct, release, gauss, output):
    with (output / "model_comparison_summary.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "model",
                "age_yr",
                "diameter_um",
                "survivors",
                "Q_release_p16",
                "Q_release_median",
                "Q_release_p84",
                "Q_now_p16",
                "Q_now_median",
                "Q_now_p84",
                "delta_Q_p16",
                "delta_Q_median",
                "delta_Q_p84",
            ]
        )
        for model, final_handle, release_handle in (
            ("REBOUNDx", direct, release),
            ("Gaussian", gauss, gauss),
        ):
            for age in AGES:
                for diameter in SIZES:
                    present, initial = paired_Q(
                        group(final_handle, age), group(release_handle, age), diameter
                    )
                    a, b, c = (
                        percentiles(initial),
                        percentiles(present),
                        percentiles(present - initial),
                    )
                    writer.writerow([model, age, diameter, len(present), *a, *b, *c])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--direct",
        type=Path,
        default=Path("halley_dust_output/bound_1_100k/halley_dust_results.h5"),
    )
    parser.add_argument(
        "--release",
        type=Path,
        default=Path("halley_dust_output/release_catalog/halley_release_catalog.h5"),
    )
    parser.add_argument(
        "--gauss",
        type=Path,
        default=Path(
            "halley_dust_output/gauss_from_rebound_release/halley_gauss_results.h5"
        ),
    )
    parser.add_argument(
        "--sweep",
        type=Path,
        default=Path(
            "halley_dust_output/gauss_exact_phase_size_sweep/halley_gauss_results.h5"
        ),
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("halley_dust_output/model_comparison")
    )
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with h5py.File(args.direct) as direct, h5py.File(
        args.release
    ) as release, h5py.File(args.gauss) as gauss, h5py.File(args.sweep) as sweep:
        write_summary(direct, release, gauss, output)
        plot_Q_history(direct, release, gauss, output)
        plot_size_threshold(direct, release, sweep, output)
        plot_orbit_comparison(direct, release, gauss, output)
    print(f"Comparison written to {output}")


if __name__ == "__main__":
    main()
