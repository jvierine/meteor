"""

TODO: clean this up and add it to a big "plotting" library

Example run

python meteoroid_flux.py \
    -o ../figures/object_mass_size_ranges.png \
    -m /home/danielk/data/master_2009/celn_20090501_00.sim

"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from astropy import units as u
import matplotlib as mpl
import argparse

import colors

mpl.rcParams["figure.titlesize"] = 20
mpl.rcParams["axes.titlesize"] = 16
mpl.rcParams["axes.labelsize"] = 16
mpl.rcParams["xtick.labelsize"] = 14
mpl.rcParams["ytick.labelsize"] = 14
mpl.rcParams["legend.fontsize"] = 16
mpl.rcParams["font.size"] = 14


G100 = 1.445
R_earth = (6.3781e6 + 100e3) * u.m
Earth_surface_area = 4 * np.pi * R_earth**2

loglims = (-22, 11)
grun_lims = (1e-22 * u.kg, 1e-3 * u.kg)
brown_lims = (1309 * u.kg, 1e6 * u.kg)
stokes_lims = (1e6 * u.kg, 1e16 * u.kg)
drolsdhagen_lims = (grun_lims[1], brown_lims[0])

met_density = 2500 * u.kg / u.m**3
met_speed = 20e3 * u.m / u.s
kt = 4.185e12 * u.J


def sph_diam_to_mass(diam, density):
    return density * (4.0 / 3.0) * np.pi * (diam * 0.5) ** 3


dust_lim = sph_diam_to_mass(0.0001 * u.m, met_density)
met_lim = sph_diam_to_mass(1 * u.m, met_density)
space_deb_min_lim = sph_diam_to_mass(1e-6 * u.m, met_density)
space_deb_max_lim = 5e5 * u.kg

dust_detectors = (1e-20 * u.kg, 1e-10 * u.kg)  # ulyssus ect
radars_atm = (1e-12 * u.kg, 1e-1 * u.kg)  # arecibo to exotic in dbs
radars_space = (
    sph_diam_to_mass(1e-2 * u.m, met_density),
    10 ** loglims[1] * u.kg,
)  # goldstone to largest
camera = (1e-5 * u.kg, 1e7 * u.kg)  # cams limit to superbolide
sat_camera = (
    sph_diam_to_mass(1e2 * u.m, met_density),
    10 ** loglims[1] * u.kg,
)  # neo survey mission by nasa
telescopic_space = (
    sph_diam_to_mass(0.02e3 * u.m, met_density),
    10 ** (loglims[1]) * u.kg,
)  # lightcurves to largest
# telescopic_atm = (1e-8*u.kg, 1e-3*u.kg)  # tomoe
telescopic_atm = (
    sph_diam_to_mass(1e-4 * u.m, met_density),
    1e-3 * u.kg,
)  # tomoe + subaru
# zodiacal = (
#     sph_diam_to_mass(10e-6 * u.m, met_density),
#     sph_diam_to_mass(1000e-6 * u.m, met_density),
# )  # Nesvorny 2010
infrasound = (1e-2 * u.kg, sph_diam_to_mass(20 * u.m, met_density))  # papers, siber


def get_log_middle(a, b):
    return 10 ** (0.5 * (np.log10(a) + np.log10(b)))


# There is a typo in equation 1 of drolsdhagen2017,
# it should be 1.3e-16 not 1.3e16 and 1e6 not 106

# negate fluxes as they are derivatives of a reverse cumulative distribution
# function rather than a regular cumulative distribution function (derive from
# chain rule and second theorem of calc)


def cumflux_grun1985(mass):
    m = mass.to(u.g).value
    flux = (
        (2.2e3 * m**0.306 + 15) ** (-4.38)
        + 1.3e-9 * (m + 1e11 * m**2 + 1e27 * m**4) ** (-0.36)
        + 1.3e-16 * (m + 1e6 * m**2) ** (-0.85)
    )
    return flux / (u.s * u.m**2)


def cumflux_drolsdhagen2017(mass):
    mass = mass.to(u.kg).value
    flux = 5.59e4 * mass ** (-0.993)
    return flux / u.year


def cumflux_brown2002(E):
    E = (E / kt).value
    flux = 3.7 * E ** (-0.9)
    return flux / u.year


def cumflux_stokes2003(E):
    E = (E / kt).value
    flux = 2.4 * E ** (-0.79)
    return flux / u.year


def sph_mass_to_diam(mass, density):
    return 2 * ((3.0 / 4.0) * mass / (density * np.pi)) ** (1.0 / 3.0)


def kinetic(mass, speed):
    return 0.5 * mass * speed**2


def cumflux_model(mass):
    mass = mass.to(u.kg)

    ginds = np.logical_and(mass > grun_lims[0], mass <= grun_lims[1])
    if np.any(mass > grun_lims[1]):
        ginds[np.argmax(mass > grun_lims[1])] = True

    gflux = cumflux_grun1985(mass[ginds]) * Earth_surface_area * G100
    gflux = gflux.to(u.year ** (-1))

    dinds = np.logical_and(mass > drolsdhagen_lims[0], mass <= drolsdhagen_lims[1])
    if np.any(mass > drolsdhagen_lims[1]):
        dinds[np.argmax(mass > drolsdhagen_lims[1])] = True

    dflux = cumflux_drolsdhagen2017(mass[dinds])

    binds = np.logical_and(mass > brown_lims[0], mass <= brown_lims[1])
    if np.any(mass > brown_lims[1]):
        binds[np.argmax(mass > brown_lims[1])] = True

    bE = kinetic(mass[binds], met_speed).to(u.J)
    bflux = cumflux_brown2002(bE)

    sinds = np.logical_and(mass > stokes_lims[0], mass <= stokes_lims[1])
    sE = kinetic(mass[sinds], met_speed).to(u.J)
    sflux = cumflux_brown2002(sE)

    return (
        (mass[ginds], gflux),
        (mass[dinds], dflux),
        (mass[binds], bflux),
        (mass[sinds], sflux),
    )


def master_model(mass, path):
    master_raw = np.genfromtxt(path)
    factor = master_raw[:, 1]
    m = master_raw[:, 2]

    hist, bin_edges = np.histogram(m, bins=mass, weights=factor)

    return bin_edges, hist, np.min(m) * u.kg


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-m", "--master", default=None)
    parser.add_argument("-o", "--output", default="./meteoroid_flux.png")
    parser.add_argument("--mass", action="store_true")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    # TODO: this is hacky as hell - fix stuff!

    master_path = args.master

    loglims_diam = (
        np.log10(sph_mass_to_diam(10.0 ** loglims[0], met_density).value),
        np.log10(sph_mass_to_diam(10.0 ** loglims[1], met_density).value),
    )

    logmass = np.arange(loglims[0], loglims[1] + 2e-1, 2e-1)
    mass = 10**logmass
    mass *= u.kg
    (gmass, gcflux), (dmass, dcflux), (bmass, bcflux), (smass, scflux) = cumflux_model(
        mass
    )

    # mean mass of bin is
    gmmass = 0.5 * (gmass[1:] + gmass[:-1])
    dmmass = 0.5 * (dmass[1:] + dmass[:-1])
    bmmass = 0.5 * (bmass[1:] + bmass[:-1])
    smmass = 0.5 * (smass[1:] + smass[:-1])

    # second theorem of calc for reverse cdf gives
    # integral over a region is -(CDF(a1) - CDF(a0))
    gflux = -np.diff(gcflux)
    dflux = -np.diff(dcflux)
    bflux = -np.diff(bcflux)
    sflux = -np.diff(scflux)
    cum_mass_dist = [
        (gflux * gmmass).value,
        (dflux * dmmass).value,
        (bflux * bmmass).value,
        (sflux * smmass).value,
    ]
    cum_mass_dist = [np.cumsum(x / 365.25 / 1e3) for x in cum_mass_dist]
    for cind in range(1, len(cum_mass_dist)):
        cum_mass_dist[cind] += cum_mass_dist[cind - 1][-1]
    joined_dists = np.concatenate([
        (gflux * gmmass).value,
        (dflux * dmmass).value,
        (bflux * bmmass).value,
        (sflux * smmass).value,
    ])
    joind_mass = np.concatenate([
        gmmass.value,
        dmmass.value,
        bmmass.value,
        smmass.value,
    ])
    joind_mass_tpday = joined_dists / 365.25 / 1e3
    print(joined_dists.sum() / 365.25 / 1e3, " tonnes / day")

    # fig, ax = plt.subplots()
    # ax.loglog(joind_mass, (joined_dists / 365.25 / 1e3).cumsum())
    # plt.show()

    plot_ind = 1 if args.mass else 0
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    cset = colors.get_cset(colorset="muted")

    ax = axes[0]
    if plot_ind == 0:
        ax.loglog(gmass, gcflux, c=cset.teal, label="Grün (1985)")
        ax.loglog(dmass, dcflux, c=cset.indigo, label="Drolshagen (2017)")
        ax.loglog(bmass, bcflux, c=cset.sand, label="Brown (2002)")
        ax.loglog(smass, scflux, c=cset.purple, label="Stokes (2003)")
    elif plot_ind == 1:
        ax.semilogx(gmmass, cum_mass_dist[0], c=cset.teal, label="Grün (1985)")
        ax.semilogx(dmmass, cum_mass_dist[1], c=cset.indigo, label="Drolshagen (2017)")
        ax.semilogx(bmmass, cum_mass_dist[2], c=cset.sand, label="Brown (2002)")
        ax.semilogx(smmass, cum_mass_dist[3], c=cset.purple, label="Stokes (2003)")

    if master_path is not None:
        debmass, debcount, space_deb_min_lim = master_model(mass.value, master_path)

        axy = ax.twinx()
        axy.tick_params(axis="y", labelcolor=cset.wine)
        axy.set_ylabel("Count per bin", c=cset.wine)
        axy.bar(
            0.5 * (debmass[1:] + debmass[:-1]),
            debcount,
            label="MASTER 2009",
            lw=None,
            fc=cset.wine,
            log=True,
            width=np.diff(debmass) * 0.8,
            alpha=0.4,
        )
        axy.set_ylim([None, 1e15])
        axy.legend(loc="lower right")

    secax = ax.secondary_xaxis(
        "top",
        functions=(
            lambda x: sph_mass_to_diam(x, met_density).value,
            lambda x: sph_diam_to_mass(x, met_density).value,
        ),
    )
    secax.set_xlabel("Diameter [m]")

    if plot_ind == 0:
        ax.legend(loc="upper right")
    elif plot_ind == 1:
        ax.legend(loc="upper left")

    ax.axvline(dust_lim.value, ls="-.", c=cset.black)
    ax.axvline(met_lim.value, ls="-.", c=cset.black)

    if master_path is not None:
        ax.axvline(space_deb_min_lim.value, ls=":", c=cset.black)
        ax.axvline(space_deb_max_lim.value, ls=":", c=cset.black)
    if plot_ind == 0:
        arrow_y = {
            "dust": 1e6,
            "dust_text": 2e6,
            "ast": 1e4,
            "ast_text": 2e4,
            "met": 1e0,
            "met_text": 2e0,
        }
        ax.set_ylabel("Cumulative objects\nimpacting Earth [N/year]")
    elif plot_ind == 1:
        arrow_y = {
            "dust": 7,
            "dust_text": 9,
            "ast": 28,
            "ast_text": 30,
            "met": 15,
            "met_text": 17,
        }
        ax.set_ylabel("Cumulative mass\nimpacting Earth [tonnes/day]")

    if master_path is not None:
        arrow = mpatches.FancyArrowPatch(
            (space_deb_min_lim.value, 1e13),
            (space_deb_max_lim.value, 1e13),
            mutation_scale=10,
            arrowstyle="<->",
            color=cset.black,
        )
        ax.add_patch(arrow)
        ax.text(
            space_deb_min_lim.value * 1e1,
            2e13,
            "Space debris & artificial satellites",
        )

    arrow = mpatches.FancyArrowPatch(
        (dust_lim.value, arrow_y["dust"]),
        (1e-17, arrow_y["dust"]),
        mutation_scale=10,
        arrowstyle="->",
        color=cset.black,
    )
    ax.add_patch(arrow)
    ax.text(
        1e-14,
        arrow_y["dust_text"],
        "Dust",
    )

    arrow = mpatches.FancyArrowPatch(
        (dust_lim.value, arrow_y["met"]),
        (met_lim.value, arrow_y["met"]),
        mutation_scale=10,
        arrowstyle="<->",
        color=cset.black,
    )
    ax.add_patch(arrow)
    ax.text(
        get_log_middle(dust_lim.value, met_lim.value),
        arrow_y["met_text"],
        "Meteoroids",
    )

    arrow = mpatches.FancyArrowPatch(
        (met_lim.value, arrow_y["ast"]),
        (1e10, arrow_y["ast"]),
        mutation_scale=10,
        arrowstyle="->",
        color=cset.black,
    )
    ax.add_patch(arrow)
    ax.text(
        5e5,
        arrow_y["ast_text"],
        "Asteroids",
    )

    ax = axes[1]

    if plot_ind == 0:
        ax.loglog(gmmass, gflux * gmmass, c=cset.teal)
        ax.loglog(dmmass, dflux * dmmass, c=cset.indigo)
        ax.loglog(bmmass, bflux * bmmass, c=cset.sand)
        ax.loglog(smmass, sflux * smmass, c=cset.purple)
        ax.bar(
            gmmass.value,
            (gflux * gmmass).value,
            lw=None,
            fc=cset.teal,
            log=True,
            width=np.diff(gmass.value) * 0.8,
            alpha=0.2,
        )
        ax.bar(
            dmmass.value,
            (dflux * dmmass).value,
            lw=None,
            fc=cset.indigo,
            log=True,
            width=np.diff(dmass.value) * 0.8,
            alpha=0.2,
        )
        ax.bar(
            bmmass.value,
            (bflux * bmmass).value,
            lw=None,
            fc=cset.sand,
            log=True,
            width=np.diff(bmass.value) * 0.8,
            alpha=0.2,
        )
        ax.bar(
            smmass.value,
            (sflux * smmass).value,
            lw=None,
            fc=cset.purple,
            log=True,
            width=np.diff(smass.value) * 0.8,
            alpha=0.2,
        )
    elif plot_ind == 1:
        ax.loglog(gmass, gcflux, c=cset.teal)
        ax.loglog(dmass, dcflux, c=cset.indigo)
        ax.loglog(bmass, bcflux, c=cset.sand)
        ax.loglog(smass, scflux, c=cset.purple)

    ax.axvline(dust_detectors[1].value, ls="--", c=cset.wine)
    ax.axvline(radars_atm[0].value, ls=":", c=cset.green)
    ax.axvline(2.5, ls="--", c=cset.wine)  # smallest body in JPL small body database
    ax.axvline(camera[1].value, ls=":", c=cset.green)

    # trans = ax.transAxes.transform

    arrow = mpatches.FancyArrowPatch(
        (2.5, 1e2),
        (10**loglims[1], 1e2),
        mutation_scale=10,
        arrowstyle="->",
        color=cset.wine,
        ls="--",
    )
    ax.add_patch(arrow)
    arrow = mpatches.FancyArrowPatch(
        (radars_atm[0].value, 1e4),
        (camera[1].value, 1e4),
        mutation_scale=10,
        arrowstyle="<->",
        color=cset.green,
        ls=":",
    )
    ax.add_patch(arrow)
    arrow = mpatches.FancyArrowPatch(
        (dust_detectors[1].value, 1e2),
        (grun_lims[0].value, 1e2),
        mutation_scale=10,
        arrowstyle="->",
        color=cset.wine,
        ls="--",
    )
    ax.add_patch(arrow)
    ax.text(10**(loglims[1] - 3), 2e2, "Detect in space", horizontalalignment="center")
    ax.text(1e-6, 2e4, "Detect in atmosphere", horizontalalignment="center")
    ax.text(1e-14, 2e2, "Detect in space", horizontalalignment="center")

    ax.set_xlabel("Mass [kg]")
    if plot_ind == 0:
        ax.set_ylabel("Mass\nimpacting Earth [kg/year/bin]")
    elif plot_ind == 1:
        ax.set_ylabel("Objects\nimpacting Earth [N/year]")
    ax.set_ylim((1e-1, 1e23))

    arrow = mpatches.FancyArrowPatch(
        (dust_detectors[0].value, 1e12),
        (dust_detectors[1].value, 1e12),
        mutation_scale=10,
        arrowstyle="<->",
        color=cset.wine,
    )
    ax.add_patch(arrow)
    ax.text(
        1e-15, 2e12, "Satellite dust detectors", horizontalalignment="center"
    )

    arrow = mpatches.FancyArrowPatch(
        (radars_atm[0].value, 1e21),
        (radars_atm[1].value, 1e21),
        mutation_scale=10,
        arrowstyle="<->",
        color=cset.green,
    )
    ax.add_patch(arrow)
    ax.text(
        get_log_middle(radars_atm[0].value, radars_atm[1].value),
        2e21,
        "Radars",
        horizontalalignment="center",
    )
    arrow = mpatches.FancyArrowPatch(
        (radars_space[0].value, 5e19),
        (radars_space[1].value, 5e19),
        mutation_scale=10,
        arrowstyle="<->",
        color=cset.wine,
    )
    ax.add_patch(arrow)
    ax.text(
        get_log_middle(radars_space[0].value, radars_space[1].value) * 1e2,
        7e19,
        "Radars",
        horizontalalignment="center",
    )

    arrow = mpatches.FancyArrowPatch(
        (camera[0].value, 1e16),
        (camera[1].value, 1e16),
        mutation_scale=10,
        arrowstyle="<->",
        color=cset.green,
    )
    ax.add_patch(arrow)
    ax.text(
        get_log_middle(camera[0].value, camera[1].value) * 1e1,
        2e16,
        "Camera",
        horizontalalignment="center",
    )

    arrow = mpatches.FancyArrowPatch(
        (telescopic_space[0].value, 1e13),
        (telescopic_space[1].value, 1e13),
        mutation_scale=10,
        arrowstyle="<->",
        color=cset.wine,
    )
    ax.add_patch(arrow)
    ax.text(
        get_log_middle(telescopic_space[0].value, telescopic_space[1].value),
        2e13,
        "Telescopic",
        horizontalalignment="center",
    )
    arrow = mpatches.FancyArrowPatch(
        (telescopic_atm[0].value, 1e14),
        (telescopic_atm[1].value, 1e14),
        mutation_scale=10,
        arrowstyle="<->",
        color=cset.green,
    )
    ax.add_patch(arrow)
    ax.text(
        get_log_middle(telescopic_atm[0].value, telescopic_atm[1].value),
        2e14,
        "Telescopic",
        horizontalalignment="center",
    )

    # arrow = mpatches.FancyArrowPatch(
    #     (sat_camera[0].value, offset * 5e5),
    #     (sat_camera[1].value, offset * 5e5),
    #     mutation_scale=10,
    #     arrowstyle="<->",
    #     color=cset.green,
    # )
    # ax.add_patch(arrow)
    # ax.text(
    #     get_log_middle(sat_camera[0].value, sat_camera[1].value),
    #     offset * 6e5,
    #     "Satellite camera",
    #     horizontalalignment="center",
    # )

    arrow = mpatches.FancyArrowPatch(
        (infrasound[0].value, 1e11),
        (infrasound[1].value, 1e11),
        mutation_scale=10,
        arrowstyle="<->",
        color=cset.green,
    )
    ax.add_patch(arrow)
    ax.text(
        get_log_middle(infrasound[0].value, infrasound[1].value),
        2e11,
        "Infrasound",
        horizontalalignment="center",
    )
    ax.set_xlim((10**loglims[0], 10**loglims[1]))
    ax.set_xticks(
        np.concatenate(
            [
                10.0 ** np.arange(-22, -10, 3),
                10.0 ** np.arange(-10, 10, 2),
                # 10.0 ** np.arange(10, 13 + 3, 3),
            ]
        )
    )
    secax.set_xticks(
        10.0 ** np.arange(int(loglims_diam[0]), int(loglims_diam[1]) + 1, 1.0)
    )
    axes[0].grid(alpha=0.4)
    axes[1].grid(alpha=0.4)

    tot_mass_est = (
        np.sum(gflux * gmmass) + np.sum(dflux * dmmass) + np.sum(bflux * bmmass)
    )

    fig.savefig(args.output, format="png", dpi=300)
    if args.show:
        plt.show()
