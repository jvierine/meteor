import argparse
import glob
import sys

import h5py
import matplotlib.pyplot as plt
import numpy as np

# maarsy_config uses optparse at import time. Hide this script's command-line
# options from it, then restore them for argparse below.
script_argv = sys.argv[1:]
sys.argv = sys.argv[:1]
import maarsy_config as mc
sys.argv.extend(script_argv)


# The figure is drawn at its final two-column width. These sizes therefore
# remain at least as large as the 9-pt MNRAS body text after inclusion.
BODY_SIZE = 10.5
LABEL_SIZE = 11

plt.rc("font", family="Nimbus Roman", size=BODY_SIZE)
plt.rc("axes", titlesize=LABEL_SIZE, labelsize=LABEL_SIZE)
plt.rc("xtick", labelsize=BODY_SIZE)
plt.rc("ytick", labelsize=BODY_SIZE)
plt.rc("legend", fontsize=BODY_SIZE)


def load_residuals():
    files = sorted(glob.glob(f"{mc.data_path}/202312*.h5"))
    if not files:
        return None, None
    low_resolution = {name: [] for name in ("e", "n", "u", "a", "snr")}
    high_resolution = {name: [] for name in ("u", "snr")}

    for filename in files:
        with h5py.File(filename, "r") as handle:
            if "e_resid" not in handle:
                continue
            if handle["reso"][()] > 280:
                target = low_resolution
                keys = {
                    "e": "e_resid",
                    "n": "n_resid",
                    "u": "u_resid",
                    "a": "a_resid",
                    "snr": "resid_snr",
                }
            else:
                target = high_resolution
                keys = {"u": "u_resid", "snr": "resid_snr"}
            for name, key in keys.items():
                target[name].append(handle[key][()])

    low = {name: np.concatenate(values) for name, values in low_resolution.items()}
    high = {name: np.concatenate(values) for name, values in high_resolution.items()}
    return low, high


def residual_distribution(snr, residual, residual_limit, scale=1.0):
    snr_db = 10.0 * np.log10(snr)
    snr_edges = np.linspace(5, 40, num=25)
    residual_edges = np.linspace(0, residual_limit, num=100)
    density, _, _ = np.histogram2d(
        snr_db,
        np.abs(scale * residual),
        bins=(snr_edges, residual_edges),
    )

    model = []
    model_snr = []
    for index in range(density.shape[0]):
        peak = np.max(density[index, :])
        if peak > 0:
            density[index, :] /= peak
        selected = (snr_db > snr_edges[index]) & (snr_db < snr_edges[index + 1])
        low, median, high = np.percentile(residual[selected], [16, 50, 84])
        model.append(0.5 * abs(low - median) + 0.5 * abs(high - median))
        model_snr.append(0.5 * (snr_edges[index] + snr_edges[index + 1]))

    return (
        snr_edges,
        residual_edges,
        density,
        np.asarray(model_snr),
        scale * np.asarray(model),
    )


def make_figure(low, output_filename):
    horizontal_snr = np.concatenate((low["snr"], low["snr"]))
    horizontal_residual = np.concatenate((low["e"], low["n"]))
    phase_to_velocity = 3e8 / 1e-3 / 2 / 2 / np.pi / 53.5e6

    panels = [
        (
            horizontal_snr,
            horizontal_residual,
            800,
            1.0,
            "(a) Horizontal position",
            "Residual (m)",
        ),
        (
            low["snr"],
            low["u"],
            300,
            1.0,
            "(b) Vertical position (0.5 MHz)",
            "Residual (m)",
        ),
        (
            low["snr"],
            low["a"],
            150,
            phase_to_velocity,
            "(c) Doppler velocity",
            "Residual (m s$^{-1}$)",
        ),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.75), layout="constrained")
    image = None
    for axis, (snr, residual, limit, scale, title, ylabel) in zip(axes, panels):
        x_edges, y_edges, density, model_snr, model = residual_distribution(
            snr, residual, limit, scale=scale
        )
        image = axis.pcolormesh(
            x_edges,
            y_edges,
            density.T,
            vmin=0,
            vmax=1,
            shading="auto",
        )
        axis.plot(model_snr, model, color="red", linewidth=2.2, label="Error model")
        axis.set(xlabel="SNR (dB)", ylabel=ylabel, title=title, ylim=(0, limit))
        axis.tick_params(direction="out", length=3.5, width=0.8)

    axes[0].legend(frameon=False, loc="upper right")
    colorbar = fig.colorbar(image, ax=axes, pad=0.015, fraction=0.035)
    colorbar.set_label("Normalized density", fontsize=LABEL_SIZE)
    colorbar.ax.tick_params(labelsize=BODY_SIZE)
    fig.savefig(output_filename)
    plt.close(fig)


def make_figure_from_legacy(legacy_filename, output_filename):
    """Recompose the authoritative legacy rendering when raw storage is offline."""
    legacy = plt.imread(legacy_filename)
    # Pixel bounds of the data rectangles in the 1991 x 1499 server rendering.
    # Text, axes, and colour bars are deliberately excluded and redrawn below.
    crops = [
        legacy[44:614, 167:820],
        legacy[44:614, 1162:1815],
        legacy[787:1356, 1162:1815],
    ]
    limits = [800, 300, 150]
    titles = [
        "(a) Horizontal position",
        "(b) Vertical position (0.5 MHz)",
        "(c) Doppler velocity",
    ]
    ylabels = ["Residual (m)", "Residual (m)", "Residual (m s$^{-1}$)"]

    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.75), layout="constrained")
    for axis, crop, limit, title, ylabel in zip(
        axes, crops, limits, titles, ylabels
    ):
        axis.imshow(
            crop,
            origin="upper",
            extent=(5, 40, 0, limit),
            aspect="auto",
            interpolation="nearest",
        )
        axis.set(xlabel="SNR (dB)", ylabel=ylabel, title=title, ylim=(0, limit))
        axis.tick_params(direction="out", length=3.5, width=0.8)

    # Replace the small rasterized legacy legend with final-size vector text.
    axes[0].add_patch(
        plt.Rectangle(
            (0.48, 0.84),
            0.52,
            0.16,
            transform=axes[0].transAxes,
            facecolor="white",
            edgecolor="none",
            zorder=4,
        )
    )
    axes[0].plot([], [], color="red", linewidth=2.2, label="Error model")
    axes[0].legend(loc="upper right", frameon=True, framealpha=1.0)

    # The legacy panels use the same per-SNR normalized viridis scale.
    scalar_map = plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(0, 1))
    colorbar = fig.colorbar(scalar_map, ax=axes, pad=0.015, fraction=0.035)
    colorbar.set_label("Normalized density", fontsize=LABEL_SIZE)
    colorbar.ax.tick_params(labelsize=BODY_SIZE)
    fig.savefig(output_filename)
    plt.close(fig)


def write_model(low, high, output_filename):
    horizontal_snr = np.concatenate((low["snr"], low["snr"]))
    horizontal_residual = np.concatenate((low["e"], low["n"]))
    _, _, _, snr_db, horizontal_model = residual_distribution(
        horizontal_snr, horizontal_residual, 800
    )
    _, _, _, _, vertical_model = residual_distribution(low["snr"], low["u"], 300)
    _, _, _, _, vertical_model_1mhz = residual_distribution(high["snr"], high["u"], 60)
    _, _, _, _, doppler_phase_model = residual_distribution(low["snr"], low["a"], 150)

    with h5py.File(output_filename, "w") as handle:
        handle["snr_dB"] = snr_db
        handle["doppler_phase_std"] = doppler_phase_model
        handle["horizontal_std"] = horizontal_model
        handle["up_std_0.5MHz"] = vertical_model
        handle["up_std_1MHz"] = vertical_model_1mhz


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="figs/resid_model.pdf")
    parser.add_argument("--model-output", default="data/std_model.h5")
    parser.add_argument("--no-model-output", action="store_true")
    parser.add_argument("--legacy-image", default="figs/resid_model.png")
    args = parser.parse_args()

    low, high = load_residuals()
    if low is None:
        make_figure_from_legacy(args.legacy_image, args.output)
    else:
        make_figure(low, args.output)
    if low is not None and not args.no_model_output:
        write_model(low, high, args.model_output)


if __name__ == "__main__":
    main()
