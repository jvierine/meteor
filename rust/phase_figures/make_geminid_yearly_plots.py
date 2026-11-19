"""Orchestrate native scientific rendering of completed yearly Geminid results."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--renderer", type=Path, default=Path(__file__).resolve().parents[1] / "catalogue_figures/target/release/maarsy-catalogue-figures")
    args = parser.parse_args()
    reports = json.loads((args.root / "years.json").read_text())
    if any(report["status"] == "error" for report in reports):
        raise RuntimeError("Resolve failed years before publishing the comparison")
    pngs, pdfs = [], []
    for report in reports:
        if report["status"] != "ready":
            continue
        folder = args.root / str(report["year"])
        subprocess.run([str(args.renderer), "--pointing-elevation", str(folder / "plot_spec.json"), str(folder / "figures"), str(args.reference)], check=True)
        pngs.append(str(folder / "figures/pointing_elevation_latitude.png"))
        pdfs.append(str(folder / "figures/pointing_elevation_latitude.pdf"))
    if not pdfs:
        raise RuntimeError("No completed yearly plots")
    subprocess.run([shutil.which("magick") or "magick", "montage", *pngs, "-tile", "2x", "-geometry", "+12+12", "-background", "white", str(args.root / "yearly_geminid_receiver_correction.png")], check=True)
    subprocess.run([shutil.which("gs") or "gs", "-q", "-dBATCH", "-dNOPAUSE", "-sDEVICE=pdfwrite", "-dCompatibilityLevel=1.7", "-dPDFSETTINGS=/prepress", f"-sOutputFile={args.root / 'yearly_geminid_receiver_correction.pdf'}", *pdfs], check=True)
    print(f"Rendered {len(pdfs)} year-specific plots")


if __name__ == "__main__":
    main()
