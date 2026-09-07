#!/usr/bin/env python3
"""
Check MAARSY raw/analysis database coverage.

Raw data files are expected at:
    /mnt/data/juha/maarsy/2*/*/*.ud3

Analysis products are expected next to them as:
    <raw>.h5

The current orbit products should contain root-level HDF5 keys:
    kepler
    above_atmos_kepler
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import traceback
from typing import Any

# Shared MAARSY storage can leave HDF5 opens waiting on file locks. This checker
# only reads root keys, so disabling locking avoids stalls without modifying files.
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


DEFAULT_ROOT = "/mnt/data/juha/maarsy"
DEFAULT_GLOB = f"{DEFAULT_ROOT}/2*/*/*.ud3"
DEFAULT_REMOTE = "j@revontuli.uit.no"
REQUIRED_KEYS = ("kepler", "above_atmos_kepler")


def rel_folder(fname: str, root: str) -> str:
    """Return the year/month folder used for grouping."""
    parent = Path(fname).parent
    try:
        return str(parent.relative_to(root))
    except ValueError:
        return str(parent)


def dataset_info(h5: h5py.File, key: str) -> dict[str, Any] | None:
    if key not in h5:
        return None
    obj = h5[key]
    shape = getattr(obj, "shape", None)
    dtype = getattr(obj, "dtype", None)
    return {
        "shape": list(shape) if shape is not None else None,
        "dtype": str(dtype) if dtype is not None else None,
    }


def inspect_h5(fname: str) -> dict[str, Any]:
    info: dict[str, Any] = {
        "h5_exists": os.path.exists(fname),
        "h5_open_ok": False,
        "h5_error": "",
        "keys": [],
        "has_kepler": False,
        "has_above_atmos_kepler": False,
        "has_required_keys": False,
        "aliased": False,
        "key_info": {},
    }
    if not info["h5_exists"]:
        return info

    try:
        with h5py.File(fname, "r") as h5:
            keys = sorted(list(h5.keys()))
            info["h5_open_ok"] = True
            info["keys"] = keys
            info["has_kepler"] = "kepler" in h5
            info["has_above_atmos_kepler"] = "above_atmos_kepler" in h5
            info["has_required_keys"] = all(key in h5 for key in REQUIRED_KEYS)
            if "aliased" in h5:
                try:
                    info["aliased"] = bool(h5["aliased"][()])
                except Exception:
                    info["aliased"] = True
            info["key_info"] = {
                key: dataset_info(h5, key)
                for key in REQUIRED_KEYS
                if dataset_info(h5, key) is not None
            }
    except Exception as exc:
        info["h5_error"] = f"{type(exc).__name__}: {exc}"
    return info


def summarize_files(raw_glob: str, root: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    raw_files = sorted(glob.glob(raw_glob))
    raw_set = set(raw_files)
    h5_files = sorted(glob.glob(f"{raw_glob}.h5"))
    h5_set = set(h5_files)

    rows: list[dict[str, Any]] = []
    for raw in raw_files:
        h5_name = f"{raw}.h5"
        h5_info = inspect_h5(h5_name)
        rows.append(
            {
                "folder": rel_folder(raw, root),
                "raw_file": raw,
                "h5_file": h5_name,
                "raw_exists": True,
                **h5_info,
            }
        )

    # Track orphaned analysis files too. These do not affect raw-file coverage,
    # but they are useful when a cleanup or move left HDF5 products behind.
    for h5_name in sorted(h5_set - {f"{raw}.h5" for raw in raw_set}):
        raw = h5_name[:-3]
        h5_info = inspect_h5(h5_name)
        rows.append(
            {
                "folder": rel_folder(raw, root),
                "raw_file": raw,
                "h5_file": h5_name,
                "raw_exists": False,
                **h5_info,
            }
        )

    folders: dict[str, dict[str, Any]] = {}
    for row in rows:
        folder = row["folder"]
        if folder not in folders:
            folders[folder] = {
                "folder": folder,
                "raw_files": 0,
                "raw_with_h5": 0,
                "h5_files": 0,
                "missing_h5": 0,
                "orphan_h5": 0,
                "h5_open_ok": 0,
                "h5_open_error": 0,
                "has_kepler": 0,
                "has_above_atmos_kepler": 0,
                "has_required_keys": 0,
                "missing_required_keys": 0,
                "aliased": 0,
            }
        stats = folders[folder]
        if row["raw_exists"]:
            stats["raw_files"] += 1
            if not row["h5_exists"]:
                stats["missing_h5"] += 1
            else:
                stats["raw_with_h5"] += 1
        else:
            stats["orphan_h5"] += 1
        if row["h5_exists"]:
            stats["h5_files"] += 1
        if row["h5_open_ok"]:
            stats["h5_open_ok"] += 1
            stats["has_kepler"] += int(row["has_kepler"])
            stats["has_above_atmos_kepler"] += int(row["has_above_atmos_kepler"])
            stats["has_required_keys"] += int(row["has_required_keys"])
            stats["missing_required_keys"] += int(not row["has_required_keys"])
            stats["aliased"] += int(row["aliased"])
        elif row["h5_exists"]:
            stats["h5_open_error"] += 1

    folder_rows = [folders[key] for key in sorted(folders)]
    for stats in folder_rows:
        raw_count = stats["raw_files"]
        opened = stats["h5_open_ok"]
        stats["h5_coverage_fraction"] = stats["raw_with_h5"] / raw_count if raw_count else np.nan
        stats["required_key_fraction"] = stats["has_required_keys"] / opened if opened else np.nan
    return rows, folder_rows


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w") as fh:
        for row in rows:
            fh.write(json.dumps(row, sort_keys=True) + "\n")


def save_outputs(rows: list[dict[str, Any]], folder_rows: list[dict[str, Any]], outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    write_csv(
        outdir / "maarsy_database_folders.csv",
        folder_rows,
        [
            "folder",
            "raw_files",
            "raw_with_h5",
            "h5_files",
            "missing_h5",
            "orphan_h5",
            "h5_open_ok",
            "h5_open_error",
            "has_kepler",
            "has_above_atmos_kepler",
            "has_required_keys",
            "missing_required_keys",
            "aliased",
            "h5_coverage_fraction",
            "required_key_fraction",
        ],
    )
    write_csv(
        outdir / "maarsy_database_files.csv",
        rows,
        [
            "folder",
            "raw_file",
            "h5_file",
            "raw_exists",
            "h5_exists",
            "h5_open_ok",
            "has_kepler",
            "has_above_atmos_kepler",
            "has_required_keys",
            "aliased",
            "h5_error",
        ],
    )
    write_jsonl(outdir / "maarsy_database_files.jsonl", rows)
    write_jsonl(outdir / "maarsy_database_folders.jsonl", folder_rows)


def plot_counts(folder_rows: list[dict[str, Any]], outdir: Path) -> None:
    if not folder_rows:
        return
    labels = [row["folder"] for row in folder_rows]
    x = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(max(10, len(labels) * 0.25), 5))
    ax.plot(x, [row["raw_files"] for row in folder_rows], label="raw .ud3", lw=1.5)
    ax.plot(x, [row["h5_files"] for row in folder_rows], label=".ud3.h5", lw=1.5)
    ax.plot(x, [row["has_required_keys"] for row in folder_rows], label="both required keys", lw=1.5)
    ax.bar(x, [row["missing_h5"] for row in folder_rows], label="missing .h5", alpha=0.35)
    ax.set_ylabel("files")
    ax.set_title("MAARSY database coverage by folder")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(outdir / "maarsy_database_counts.png", dpi=180)
    plt.close(fig)


def plot_fractions(folder_rows: list[dict[str, Any]], outdir: Path) -> None:
    if not folder_rows:
        return
    labels = [row["folder"] for row in folder_rows]
    x = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(max(10, len(labels) * 0.25), 4))
    ax.plot(x, [row["h5_coverage_fraction"] for row in folder_rows], label=".h5 coverage")
    ax.plot(x, [row["required_key_fraction"] for row in folder_rows], label="required-key coverage")
    ax.set_ylim(-0.02, 1.02)
    ax.set_ylabel("fraction")
    ax.set_title("MAARSY database completeness fractions")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(outdir / "maarsy_database_fractions.png", dpi=180)
    plt.close(fig)


def plot_outputs(folder_rows: list[dict[str, Any]], outdir: Path) -> None:
    plot_counts(folder_rows, outdir)
    plot_fractions(folder_rows, outdir)


def print_summary(folder_rows: list[dict[str, Any]], outdir: Path) -> None:
    totals: dict[str, float] = {}
    for key in (
        "raw_files",
        "raw_with_h5",
        "h5_files",
        "missing_h5",
        "orphan_h5",
        "h5_open_ok",
        "h5_open_error",
        "has_kepler",
        "has_above_atmos_kepler",
        "has_required_keys",
        "missing_required_keys",
        "aliased",
    ):
        totals[key] = sum(float(row[key]) for row in folder_rows)
    print(json.dumps({"output_dir": str(outdir), "totals": totals}, indent=2, sort_keys=True))


def run_remote(args: argparse.Namespace) -> int:
    script = Path(__file__).resolve()
    remote_args = [
        "--root",
        args.root,
        "--glob",
        args.raw_glob,
        "--output-dir",
        args.output_dir,
        "--no-remote",
    ]
    if args.no_plots:
        remote_args.append("--no-plots")
    remote_cmd = " ".join(
        [
            "tmp=$(mktemp /tmp/check_database.XXXXXX.py)",
            "&&",
            'cat > "$tmp"',
            "&&",
            "HDF5_USE_FILE_LOCKING=FALSE",
            shlex.quote(args.python),
            '"$tmp"',
            *(shlex.quote(arg) for arg in remote_args),
            ";",
            "status=$?",
            ";",
            'rm -f "$tmp"',
            ";",
            "exit $status",
        ]
    )
    cmd = ["ssh", args.remote, remote_cmd]
    print(" ".join(shlex.quote(part) for part in cmd))
    proc = subprocess.run(cmd, input=script.read_text(), text=True)
    return proc.returncode


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=DEFAULT_ROOT, help="MAARSY database root")
    parser.add_argument("--glob", dest="raw_glob", default=DEFAULT_GLOB, help="raw .ud3 glob")
    parser.add_argument(
        "--output-dir",
        default="database_check",
        help="directory for CSV/JSON summaries and plots",
    )
    parser.add_argument(
        "--remote",
        nargs="?",
        const=DEFAULT_REMOTE,
        default=None,
        help=f"run this checker over ssh, optionally specifying host (default {DEFAULT_REMOTE})",
    )
    parser.add_argument("--python", default="python3", help="Python command to use in SSH mode")
    parser.add_argument("--no-remote", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--no-plots", action="store_true", help="skip matplotlib plots")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.remote and not args.no_remote:
        return run_remote(args)

    outdir = Path(args.output_dir)
    try:
        rows, folder_rows = summarize_files(args.raw_glob, args.root)
        save_outputs(rows, folder_rows, outdir)
        if not args.no_plots:
            plot_outputs(folder_rows, outdir)
        print_summary(folder_rows, outdir)
    except Exception:
        traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
