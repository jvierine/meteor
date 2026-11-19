"""Orchestrate native Rust uncertainty-range tests; no numerical or HDF5 processing."""
import argparse
import json
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["summary", "geometry", "legacy", "reference", "output", "analyzer", "renderer"]:
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    ranges = [("all", 0, None), ("lt025", 0, .25), ("025to05", .25, .5),
              ("05to1", .5, 1), ("1to2", 1, 2), ("ge2", 2, None)]
    specs = []
    for label, lo, hi in ranges:
        dest = args.output / label
        command = [str(args.analyzer.resolve()), "--output", str(dest), "--sigma-min", str(lo)]
        for key in ["summary", "geometry", "legacy", "reference"]:
            command += ["--" + key, str(getattr(args, key).resolve())]
        if hi is not None:
            command += ["--sigma-max", str(hi)]
        subprocess.run(command, check=True)
        subprocess.run([str(args.renderer.resolve()), "--elevation", str(dest / "plot_spec.json"),
                        str(dest / "figures")], check=True)
        spec = json.loads((dest / "plot_spec.json").read_text())
        spec["range_label"] = label
        specs.append(spec)
    (args.output / "sweep_spec.json").write_text(json.dumps({"ranges": specs}, indent=2))
    print(args.output / "sweep_spec.json", flush=True)


if __name__ == "__main__":
    main()
