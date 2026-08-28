#!/usr/bin/env python3
"""Fast Jupiter-only secular Halley-dust model with averaged PR drag.

This is a quick diagnostic based on Fitzpatrick's linear Laplace--Lagrange
test-particle equations.  Halley's high-e, retrograde, Jupiter-crossing orbit
violates the theory's assumptions; use the result only to compare timescales.
"""
from __future__ import annotations
import argparse, csv, json
from pathlib import Path
import h5py
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np
from scipy.special import hyp2f1

MU = 4 * np.pi**2  # AU^3 yr^-2
C = 63241.07708426628  # AU yr^-1
MJ, AJ = 9.5458e-4, 5.20260
OBL = np.deg2rad(23.43928)
HALLEY = np.array([17.834, 0.96714, 162.2627, 111.3325, 58.4201])  # a,e,i,w,Omega
JUPITER = dict(e=0.04849, i=1.3033, varpi=14.331, node=100.464)


def beta_for(d, density, qpr):
    return 1.148 * qpr / (density / 1000.0) / d


def laplace(alpha, j):
    """Hypergeometric b^(j)_(3/2); small-alpha limits are 3a,15a^2/4."""
    if j == 1:
        return 3 * alpha * hyp2f1(1.5, 2.5, 2, alpha**2)
    return 3.75 * alpha**2 * hyp2f1(1.5, 3.5, 3, alpha**2)


def coefficients(a, beta):
    alpha = np.minimum(a, AJ) / np.maximum(a, AJ)
    baralpha = np.where(a < AJ, alpha, 1.0)
    # Radiation pressure reduces the central mass to (1-beta) M_sun.  Both the
    # mean motion and the planet/central-mass ratio enter the secular rate.
    pref = 0.25 * np.sqrt(MU * (1 - beta) / a**3) * (MJ / (1 - beta)) * alpha * baralpha
    return pref * laplace(alpha, 1), pref * laplace(alpha, 2)


def rhs(y, beta):
    a, h, k, p, q = y
    e = np.hypot(h, k)
    Csec, Dsec = coefficients(a, beta)
    vj = np.deg2rad(JUPITER["varpi"])
    oj = np.deg2rad(JUPITER["node"])
    hj, kj = JUPITER["e"] * np.sin(vj), JUPITER["e"] * np.cos(vj)
    sj = np.sin(np.deg2rad(JUPITER["i"]))
    pj, qj = sj * np.sin(oj), sj * np.cos(oj)
    om = np.maximum(1 - e**2, 1e-12)
    da = -(beta * MU / C) * (2 + 3 * e**2) / (a * om**1.5)
    de = -(5 * beta * MU / (2 * C)) * e / (a**2 * np.sqrt(om))
    damp = np.divide(de, e, out=np.zeros_like(e), where=e > 0)
    # z=k+ih: zdot=i*C*z-i*D*zJ; eta=q+ip: etadot=-i*C*eta+i*C*etaJ
    return np.array(
        [
            da,
            Csec * k - Dsec * kj + damp * h,
            -Csec * h + Dsec * hj + damp * k,
            -Csec * q + Csec * qj,
            Csec * p - Csec * pj,
        ]
    )


def valid(y):
    a, h, k, p, q = y
    e = np.hypot(h, k)
    s = np.hypot(p, q)
    return (
        np.all(np.isfinite(y), axis=0)
        & (a > 0)
        & (e < 0.999999)
        & (s <= 1)
        & (a * (1 - e) > 0.03)
        & (a * (1 + e) < 1000)
        & (np.abs(a - AJ) > 0.02 * AJ)
    )


def integrate(y, beta, duration, step):
    y = np.array(y, float, copy=True)
    scalar = y.ndim == 1
    if scalar:
        y = y[:, None]
    beta = np.broadcast_to(np.atleast_1d(beta), y.shape[1])
    alive = valid(y)
    n = max(1, int(np.ceil(abs(duration) / step)))
    dt = duration / n
    for _ in range(n):
        ii = np.flatnonzero(alive)
        if not len(ii):
            break
        x = y[:, ii]
        b = beta[ii]
        k1 = rhs(x, b)
        k2 = rhs(x + dt * k1 / 2, b)
        k3 = rhs(x + dt * k2 / 2, b)
        k4 = rhs(x + dt * k3, b)
        y[:, ii] = x + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        alive[ii] = valid(y[:, ii])
    return (y[:, 0] if scalar else y), alive


def elem_to_sec(el):
    a, e, inc, w, node = el
    varpi = np.deg2rad((w + node) % 360)
    o = np.deg2rad(node)
    s = np.sin(np.deg2rad(inc))
    return np.array(
        [a, e * np.sin(varpi), e * np.cos(varpi), s * np.sin(o), s * np.cos(o)]
    )


def sec_to_elem(y, retrograde=True):
    a, h, k, p, q = y
    e = np.hypot(h, k)
    varpi = np.arctan2(h, k) % (2 * np.pi)
    node = np.arctan2(p, q) % (2 * np.pi)
    base = np.arcsin(np.clip(np.hypot(p, q), 0, 1))
    retrograde = np.broadcast_to(np.asarray(retrograde, dtype=bool), np.shape(base))
    inc = np.where(retrograde, np.pi - base, base)
    return np.column_stack(
        [
            a,
            e,
            np.rad2deg(inc),
            np.rad2deg((varpi - node) % (2 * np.pi)),
            np.rad2deg(node),
        ]
    )


def peri_state(el, mu=MU):
    a, e, inc, w, node = el
    inc, w, node = np.deg2rad([inc, w, node])
    r = a * (1 - e)
    v = np.sqrt(mu * (1 + e) / (a * (1 - e)))
    cO, sO, co, so, ci, si = (
        np.cos(node),
        np.sin(node),
        np.cos(w),
        np.sin(w),
        np.cos(inc),
        np.sin(inc),
    )
    R = np.array(
        [
            [cO * co - sO * so * ci, -cO * so - sO * co * ci, sO * si],
            [sO * co + cO * so * ci, -sO * so + cO * co * ci, -cO * si],
            [so * si, co * si, ci],
        ]
    )
    return R @ np.array([r, 0, 0]), R @ np.array([0, v, 0])


def state_to_elem(r, v, mu):
    rn = np.linalg.norm(r)
    hv = np.cross(r, v)
    hn = np.linalg.norm(hv)
    ev = np.cross(v, hv) / mu - r / rn
    e = np.linalg.norm(ev)
    en = 0.5 * np.dot(v, v) - mu / rn
    a = -mu / (2 * en) if en else np.inf
    inc = np.arccos(np.clip(hv[2] / hn, -1, 1))
    nv = np.array([-hv[1], hv[0], 0])
    nn = np.linalg.norm(nv)
    node = np.arctan2(nv[1], nv[0]) % (2 * np.pi)
    w = (
        0
        if nn == 0 or e == 0
        else np.arctan2(
            np.dot(np.cross(nv, ev), hv) / (nn * e * hn), np.dot(nv, ev) / (nn * e)
        )
        % (2 * np.pi)
    )
    return np.array([a, e, np.rad2deg(inc), np.rad2deg(w), np.rad2deg(node)])


def release(comet, ds, n, density, qpr, v100, rng):
    r, v = peri_state(comet)
    els = []
    sizes = []
    betas = []
    conv = 365.25 * 86400 / 149597870700
    for d in ds:
        beta = beta_for(d, density, qpr)
        dirs = rng.normal(size=(n, 3))
        dirs /= np.linalg.norm(dirs, axis=1)[:, None]
        for u in dirs:
            els.append(
                state_to_elem(
                    r, v + u * v100 * np.sqrt(100 / d) * conv, MU * (1 - beta)
                )
            )
            sizes.append(d)
            betas.append(beta)
    return np.asarray(els), np.asarray(sizes), np.asarray(betas)


def track(el, n=500):
    a, e, inc, w, node = el
    if not np.all(np.isfinite(el)) or a <= 0 or not 0 <= e < 1:
        return None
    f = np.linspace(0, 2 * np.pi, n)
    r = a * (1 - e**2) / (1 + e * np.cos(f))
    inc, w, node = np.deg2rad([inc, w, node])
    u = w + f
    x = r * (np.cos(node) * np.cos(u) - np.sin(node) * np.sin(u) * np.cos(inc))
    y = r * (np.sin(node) * np.cos(u) + np.cos(node) * np.sin(u) * np.cos(inc))
    z = r * np.sin(u) * np.sin(inc)
    return np.c_[x, y * np.cos(OBL) - z * np.sin(OBL)]


def cstd(x):
    if not len(x):
        return np.nan
    R = abs(np.mean(np.exp(1j * np.deg2rad(x))))
    return np.rad2deg(np.sqrt(max(0, -2 * np.log(max(R, 1e-15)))))


def cmean(x):
    if not len(x):
        return np.nan
    return np.rad2deg(np.angle(np.mean(np.exp(1j * np.deg2rad(x))))) % 360


def draw(ax, res, age, norm, cmap, full_orbit=False):
    seg = []
    col = []
    for el, d, ok in zip(res["elements"], res["diameter_um"], res["alive"]):
        t = track(el) if ok else None
        if t is not None:
            seg.append(t)
            col.append(d)
    if seg:
        lc = LineCollection(seg, cmap=cmap, norm=norm, lw=0.5, alpha=0.25)
        lc.set_array(np.asarray(col))
        ax.add_collection(lc)
    ht = track(HALLEY)
    ax.plot(ht[:, 0], ht[:, 1], color="black", lw=1.1)
    th = np.linspace(0, 2 * np.pi, 400)
    for r, ls in [(1, "--"), (AJ, "-")]:
        ax.plot(r * np.cos(th), r * np.sin(th), color=".45", ls=ls, lw=0.7)
    ax.scatter(0, 0, color="#f28e2b", s=13, zorder=5)
    limit = 6.0
    if full_orbit and np.any(res["alive"]):
        bound_elements = res["elements"][res["alive"]]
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
        title=f"Secular age: {age:g} yr",
    )
    ax.grid(alpha=0.18, lw=0.4)


def outputs(out, results, cfg):
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    with h5py.File(out / "halley_secular_results.h5", "w") as f:
        f.attrs["config_json"] = json.dumps(cfg)
        for age, res in results.items():
            g = f.create_group(f"age_{age:g}_yr")
            for k, v in res.items():
                g.create_dataset(k, data=v, compression="gzip")
    with (out / "dispersion_summary.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "release_age_years",
                "diameter_um",
                "released",
                "surviving",
                "mean_node_deg",
                "node_circular_std_deg",
                "mean_inclination_deg",
                "inclination_std_deg",
            ]
        )
        for age, r in results.items():
            for d in np.unique(r["diameter_um"]):
                s = (r["diameter_um"] == d) & r["alive"]
                w.writerow(
                    [
                        age,
                        d,
                        np.sum(r["diameter_um"] == d),
                        np.sum(s),
                        cmean(r["elements"][s, 4]),
                        cstd(r["elements"][s, 4]),
                        np.mean(r["elements"][s, 2]) if np.any(s) else np.nan,
                        np.std(r["elements"][s, 2]) if np.any(s) else np.nan,
                    ]
                )
    ages = sorted(results)
    rows = int(np.ceil(len(ages) / 2))
    norm = mpl.colors.LogNorm(min(cfg["diameters_um"]), max(cfg["diameters_um"]))
    cmap = mpl.colormaps["plasma"]
    fig, axs = plt.subplots(
        rows, 2, figsize=(7.1, 3.25 * rows), constrained_layout=True
    )
    axs = np.atleast_1d(axs).ravel()
    for ax, age in zip(axs, ages):
        draw(ax, results[age], age, norm, cmap)
    for ax in axs[len(ages) :]:
        ax.set_visible(False)
    fig.colorbar(
        mpl.cm.ScalarMappable(norm=norm, cmap=cmap),
        ax=list(axs[: len(ages)]),
        pad=0.015,
        label=r"Diameter ($\mu$m)",
    )
    fig.savefig(out / "halley_secular_orbit_comparison.pdf")
    plt.close(fig)

    fig, axs = plt.subplots(
        rows, 2, figsize=(7.1, 3.25 * rows), constrained_layout=True
    )
    axs = np.atleast_1d(axs).ravel()
    for ax, age in zip(axs, ages):
        draw(ax, results[age], age, norm, cmap, full_orbit=True)
    for ax in axs[len(ages) :]:
        ax.set_visible(False)
    fig.colorbar(
        mpl.cm.ScalarMappable(norm=norm, cmap=cmap),
        ax=list(axs[: len(ages)]),
        pad=0.015,
        label=r"Diameter ($\mu$m)",
    )
    fig.savefig(out / "halley_secular_orbit_comparison_full.pdf")
    plt.close(fig)
    for age in ages:
        fig, ax = plt.subplots(figsize=(3.35, 3.35), constrained_layout=True)
        draw(ax, results[age], age, norm, cmap)
        fig.colorbar(
            mpl.cm.ScalarMappable(norm=norm, cmap=cmap),
            ax=ax,
            pad=0.015,
            label=r"Diameter ($\mu$m)",
        )
        fig.savefig(out / f"halley_secular_orbits_{age:g}yr.pdf")
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(3.35, 3.35), constrained_layout=True)
        draw(ax, results[age], age, norm, cmap, full_orbit=True)
        fig.colorbar(
            mpl.cm.ScalarMappable(norm=norm, cmap=cmap),
            ax=ax,
            pad=0.015,
            label=r"Diameter ($\mu$m)",
        )
        fig.savefig(out / f"halley_secular_orbits_{age:g}yr_full.pdf")
        plt.close(fig)
    fig, axs = plt.subplots(rows, 2, figsize=(7.1, 2.8 * rows), constrained_layout=True)
    axs = np.atleast_1d(axs).ravel()
    pts = None
    for ax, age in zip(axs, ages):
        r = results[age]
        s = r["alive"]
        pts = ax.scatter(
            r["elements"][s, 4],
            r["elements"][s, 2],
            c=r["diameter_um"][s],
            cmap=cmap,
            norm=norm,
            s=10,
        )
        ax.set(
            xlim=(0, 360),
            ylim=(0, 180),
            xlabel=r"$\Omega$ (deg)",
            ylabel=r"$i$ (deg)",
            title=f"Secular age: {age:g} yr",
        )
        ax.grid(alpha=0.2, lw=0.4)
    for ax in axs[len(ages) :]:
        ax.set_visible(False)
    if pts is not None:
        fig.colorbar(
            pts, ax=list(axs[: len(ages)]), pad=0.015, label=r"Diameter ($\mu$m)"
        )
    fig.savefig(out / "halley_secular_node_dispersion.pdf")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ages", nargs="+", type=float, default=[1e3, 1e4, 1e5, 5e5])
    p.add_argument("--diameters", nargs="+", type=float, default=[100.0, 300.0, 1000.0])
    p.add_argument("--particles-per-size", type=int, default=16)
    p.add_argument("--density", type=float, default=1000.0)
    p.add_argument("--q-pr", type=float, default=1.0)
    p.add_argument("--ejection-speed", type=float, default=10.0)
    p.add_argument("--step-years", type=float, default=50.0)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument(
        "--allow-unbound",
        action="store_true",
        help="allow requested sizes that are unbound under radiation pressure",
    )
    p.add_argument(
        "--output-dir", type=Path, default=Path("halley_dust_output/secular")
    )
    a = p.parse_args()
    ages = sorted(set(a.ages))
    rng = np.random.default_rng(a.seed)
    results = {}
    for age in ages:
        comet, ok = integrate(elem_to_sec(HALLEY), np.array([0.0]), -age, a.step_years)
        if not ok[0]:
            sizes = np.repeat(np.asarray(a.diameters), a.particles_per_size)
            betas = np.array([beta_for(d, a.density, a.q_pr) for d in sizes])
            empty = np.full((len(sizes), 5), np.nan)
            results[age] = dict(
                elements=empty,
                alive=np.zeros(len(sizes), bool),
                diameter_um=sizes,
                beta=betas,
                release_elements=empty.copy(),
                comet_release_elements=np.full(5, np.nan),
            )
            print(
                f"{age:9g} yr: linear Halley solution left its valid domain; branch flagged invalid"
            )
            continue
        ce = sec_to_elem(comet[:, None], True)[0]
        rel, sizes, betas = release(
            ce,
            a.diameters,
            a.particles_per_size,
            a.density,
            a.q_pr,
            a.ejection_speed,
            rng,
        )
        bound = np.isfinite(rel[:, 0]) & (rel[:, 0] > 0) & (rel[:, 1] < 1)
        if not a.allow_unbound and not np.all(bound):
            rejected_sizes = np.unique(sizes[~bound])
            raise ValueError(
                "Unbound grains were generated at release for diameters "
                f"{rejected_sizes.tolist()} um; choose larger grains or pass --allow-unbound"
            )
        initial = np.full((5, len(rel)), np.nan)
        initial[:, bound] = np.column_stack([elem_to_sec(x) for x in rel[bound]])
        final = initial.copy()
        alive = np.zeros(len(rel), bool)
        if np.any(bound):
            final[:, bound], survive = integrate(
                initial[:, bound], betas[bound], age, a.step_years
            )
            alive[np.flatnonzero(bound)] = survive
        retrograde = rel[:, 2] > 90
        els = np.full((len(rel), 5), np.nan)
        els[alive] = sec_to_elem(final[:, alive], retrograde[alive])
        results[age] = dict(
            elements=els,
            alive=alive,
            diameter_um=sizes,
            beta=betas,
            release_elements=rel,
            comet_release_elements=ce,
        )
        print(f"{age:9g} yr: {alive.sum():3d}/{len(alive)} grains retained")
    cfg = dict(
        model="Fitzpatrick linear Jupiter-only Laplace-Lagrange + orbit-averaged PR drag",
        ages_years=ages,
        diameters_um=a.diameters,
        particles_per_size=a.particles_per_size,
        density_kg_m3=a.density,
        q_pr=a.q_pr,
        ejection_speed_100um_m_s=a.ejection_speed,
        step_years=a.step_years,
        seed=a.seed,
        warning="Halley's high-e retrograde planet-crossing orbit violates linear secular theory",
    )
    outputs(a.output_dir.resolve(), results, cfg)
    print(f"Results written to {a.output_dir.resolve()}")


if __name__ == "__main__":
    main()
