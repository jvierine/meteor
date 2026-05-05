#!/usr/bin/env python3
import argparse

import h5py
import matplotlib.pyplot as plt
from matplotlib.path import Path
from matplotlib.widgets import Button, PolygonSelector
import numpy as n


DEFAULT_KEY = "user_defined_region_range"


def load_polygon(h_or_fname, key=DEFAULT_KEY):
    """Return the stored polygon as [[time_s, range_m], ...], or None.

    h_or_fname may be an open h5py File/Group or a filename. A missing
    polygon means that all measurements should be considered valid.
    """
    if isinstance(h_or_fname, (str, bytes)):
        with h5py.File(h_or_fname, "r") as h:
            return h[key][()] if key in h else None
    return h_or_fname[key][()] if key in h_or_fname else None


def user_region_mask(time_s, range_m, polygon=None):
    """Return a boolean mask selecting measurements inside the polygon.

    time_s and range_m must be arrays with matching shape. If polygon is
    None or has fewer than three vertices, all measurements are valid.
    """
    time_s = n.asarray(time_s)
    range_m = n.asarray(range_m)
    if time_s.shape != range_m.shape:
        raise ValueError("time_s and range_m must have the same shape")
    if polygon is None or len(polygon) < 3:
        return n.ones(time_s.shape, dtype=bool)

    points = n.column_stack([time_s.ravel(), range_m.ravel()])
    inside = Path(n.asarray(polygon, dtype=n.float64)).contains_points(points)
    return inside.reshape(time_s.shape)


def user_region_mask_from_file(h_or_fname, time_s, range_m, key=DEFAULT_KEY):
    """Return valid-measurement mask using polygon stored in h_or_fname."""
    return user_region_mask(time_s, range_m, polygon=load_polygon(h_or_fname, key=key))


def user_region_mask_for_gidx(h_or_fname, gidx=None, ipp=1e-3, key=DEFAULT_KEY):
    """Return valid-measurement mask for an event file's gidx measurements.

    This helper matches the data layout used by simple_image.py and
    msis_trajectory.py. It uses t_idx[gidx]*ipp for time and r[gidx] for
    range. If no polygon exists, the returned mask is all True.
    """
    close_file = False
    if isinstance(h_or_fname, (str, bytes)):
        h = h5py.File(h_or_fname, "r")
        close_file = True
    else:
        h = h_or_fname

    try:
        if gidx is None:
            if "gidx" not in h:
                raise KeyError("gidx was not supplied and is not present in file")
            gidx = h["gidx"][()]
        else:
            gidx = n.asarray(gidx)
        t_idx = h["t_idx"][()]
        ranges = h["r"][()]
        return user_region_mask_from_file(h, t_idx[gidx]*ipp, ranges[gidx], key=key)
    finally:
        if close_file:
            h.close()


def read_event(fname, key=DEFAULT_KEY):
    with h5py.File(fname, "r") as h:
        if "snr_array" not in h:
            raise KeyError("%s does not contain snr_array" % (fname))
        if "rvec" not in h:
            raise KeyError("%s does not contain rvec" % (fname))

        snr_array = h["snr_array"][()]
        rvec = h["rvec"][()]
        if "t_idx" in h and "r" in h:
            t_idx = h["t_idx"][()]
            ranges = h["r"][()]
            if "gidx" in h:
                point_idx = h["gidx"][()]
            else:
                point_idx = n.arange(min(len(t_idx), len(ranges)))
            point_idx = point_idx[(point_idx >= 0) & (point_idx < min(len(t_idx), len(ranges)))]
            point_t = t_idx[point_idx] * 1e-3
            point_r = ranges[point_idx]
        else:
            point_t = n.array([])
            point_r = n.array([])

        polygon = load_polygon(h, key=key)

    return snr_array, rvec, point_t, point_r, polygon


def save_polygon(fname, vertices, key=DEFAULT_KEY):
    with h5py.File(fname, "a") as h:
        if key in h:
            del h[key]
        if vertices is None or len(vertices) == 0:
            print("removed %s from %s" % (key, fname))
            return

        dset = h.create_dataset(key, data=n.asarray(vertices, dtype=n.float64))
        dset.attrs["columns"] = "time_s,range_m"
        dset.attrs["description"] = (
            "User drawn valid range-time polygon. Points inside this "
            "polygon may be used by later processing to exclude outliers."
        )
        print("saved %s with %d vertices in %s" % (key, len(vertices), fname))


class RegionEditor:
    def __init__(self, fname, key=DEFAULT_KEY, vmin=None, vmax=None):
        self.fname = fname
        self.key = key
        self.vertices = None

        snr_array, rvec, point_t, point_r, polygon = read_event(fname, key=key)
        self.point_t = point_t
        self.point_r = point_r

        nt = snr_array.shape[0]
        self.time_s = n.arange(nt) * 1e-3
        power_db = 10.0 * n.log10(n.maximum(snr_array, 1e-12))

        self.fig, self.ax = plt.subplots(figsize=(10, 6))
        plt.subplots_adjust(bottom=0.18)
        self.mesh = self.ax.pcolormesh(
            self.time_s,
            rvec / 1e3,
            power_db.T,
            shading="auto",
            cmap="turbo",
            vmin=vmin,
            vmax=vmax,
        )
        self.fig.colorbar(self.mesh, ax=self.ax, label="SNR (dB)")
        self.ax.set_xlabel("Time after event start (s)")
        self.ax.set_ylabel("Range (km)")
        self.ax.set_title(fname)

        self.initial_xlim = self.ax.get_xlim()
        self.initial_ylim = self.ax.get_ylim()

        self.all_points = None
        self.selected_points = None
        self.rejected_points = None
        if len(point_t) > 0:
            self.all_points = self.ax.scatter(
                point_t,
                point_r / 1e3,
                s=8,
                c="white",
                edgecolors="black",
                linewidths=0.3,
                label="measurements",
                zorder=4,
            )
            self.selected_points = self.ax.scatter(
                [],
                [],
                s=12,
                c="lime",
                edgecolors="black",
                linewidths=0.3,
                label="inside region",
                zorder=5,
            )
            self.rejected_points = self.ax.scatter(
                [],
                [],
                s=12,
                c="red",
                edgecolors="black",
                linewidths=0.3,
                label="outside region",
                zorder=5,
            )
            self.ax.legend(loc="upper right")

        self.region_line, = self.ax.plot([], [], color="black", linewidth=2, zorder=6)

        ax_save = self.fig.add_axes([0.62, 0.04, 0.10, 0.06])
        ax_clear = self.fig.add_axes([0.74, 0.04, 0.10, 0.06])
        ax_reset = self.fig.add_axes([0.86, 0.04, 0.10, 0.06])
        self.save_button = Button(ax_save, "Save")
        self.clear_button = Button(ax_clear, "Clear")
        self.reset_button = Button(ax_reset, "Reset view")
        self.save_button.on_clicked(self.on_save)
        self.clear_button.on_clicked(self.on_clear)
        self.reset_button.on_clicked(self.on_reset_view)

        try:
            self.selector = PolygonSelector(
                self.ax,
                self.on_select,
                useblit=True,
                props=dict(color="black", linewidth=2, alpha=0.8),
            )
        except TypeError:
            self.selector = PolygonSelector(
                self.ax,
                self.on_select,
                useblit=True,
                lineprops=dict(color="black", linewidth=2, alpha=0.8),
            )

        self.fig.canvas.mpl_connect("key_press_event", self.on_key)

        if polygon is not None and len(polygon) > 0:
            self.set_vertices(polygon)

        self.print_help()

    def print_help(self):
        print("")
        print("Draw a polygon around the valid range-time region.")
        print("Buttons/keys:")
        print("  Save or s       save polygon to %s" % (self.key))
        print("  Clear or c      clear current polygon")
        print("  Reset view or r reset zoom/pan")
        print("  q               close window")
        print("")

    def on_select(self, vertices):
        vertices = n.asarray(vertices, dtype=n.float64)
        # The plot y-axis is in km; store HDF5 polygon ranges in meters.
        vertices[:, 1] *= 1e3
        self.set_vertices(vertices)

    def set_vertices(self, vertices):
        self.vertices = n.asarray(vertices, dtype=n.float64)
        if len(self.vertices) == 0:
            self.region_line.set_data([], [])
        else:
            closed = n.vstack([self.vertices, self.vertices[0]])
            self.region_line.set_data(closed[:, 0], closed[:, 1] / 1e3)
        self.update_point_colors()
        self.fig.canvas.draw_idle()

    def update_point_colors(self):
        if self.vertices is None or len(self.vertices) < 3 or len(self.point_t) == 0:
            if self.selected_points is not None:
                self.selected_points.set_offsets(n.empty((0, 2)))
                self.rejected_points.set_offsets(n.empty((0, 2)))
            return

        path = Path(self.vertices)
        points = n.column_stack([self.point_t, self.point_r])
        inside = path.contains_points(points)
        self.selected_points.set_offsets(n.column_stack([self.point_t[inside], self.point_r[inside] / 1e3]))
        self.rejected_points.set_offsets(n.column_stack([self.point_t[~inside], self.point_r[~inside] / 1e3]))
        print("region contains %d/%d measurement points" % (n.count_nonzero(inside), len(inside)))

    def on_save(self, event=None):
        save_polygon(self.fname, self.vertices, key=self.key)

    def on_clear(self, event=None):
        self.vertices = None
        self.region_line.set_data([], [])
        self.update_point_colors()
        self.fig.canvas.draw_idle()

    def on_reset_view(self, event=None):
        self.ax.set_xlim(self.initial_xlim)
        self.ax.set_ylim(self.initial_ylim)
        self.fig.canvas.draw_idle()

    def on_key(self, event):
        if event.key == "s":
            self.on_save()
        elif event.key == "c":
            self.on_clear()
        elif event.key == "r":
            self.on_reset_view()
        elif event.key == "q":
            plt.close(self.fig)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Interactively draw and save a valid range-time polygon in a MAARSY event HDF5 file."
    )
    parser.add_argument(
        "fname",
        nargs="?",
        default="debug_data/20181116_131044838_event.ud3.h5",
        help="Event HDF5 file to edit.",
    )
    parser.add_argument(
        "--key",
        default=DEFAULT_KEY,
        help="HDF5 dataset name used to store the polygon.",
    )
    parser.add_argument("--vmin", type=float, default=None, help="Minimum SNR dB for the color scale.")
    parser.add_argument("--vmax", type=float, default=None, help="Maximum SNR dB for the color scale.")
    return parser.parse_args()


def main():
    args = parse_args()
    RegionEditor(args.fname, key=args.key, vmin=args.vmin, vmax=args.vmax)
    plt.show()


if __name__ == "__main__":
    main()
