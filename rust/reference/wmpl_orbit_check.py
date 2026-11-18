"""Secondary, unmodified WMPL orbit correction check; no HDF5 or production DSP.

Input is emitted by the Rust maarsy_wmpl_bundle executable. This compares orbit
corrections for the SAME fitted states. It is not an independent trajectory fit.
Run in base conda with WMPL on PYTHONPATH and an existing DE430 ephemeris.
"""
import argparse
import contextlib
import io
import json
from pathlib import Path
import subprocess

import numpy as np
from wmpl.Config import config
from wmpl.Trajectory.Orbit import calcOrbit
from wmpl.Utils.TrajConversions import jd2LST, jd2DynamicalTimeJD


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ephemeris", required=True, type=Path)
    parser.add_argument("--wmpl-root", required=True, type=Path)
    args = parser.parse_args()
    config.jpl_ephem_file = str(args.ephemeris.resolve())
    payload = json.loads(args.input.read_text())
    rows, errors = [], []
    for source in payload["rows"]:
        try:
            jd = source["jd_utc"]
            # WMPL's documented ECI frame is equatorial of date. Use its own
            # sidereal convention, and request the ground-state rotation correction
            # exactly once. The Rust SOFA/GCRS comparison is separately retained.
            theta = np.radians(jd2LST(jd, 0.0)[1])
            c, s = np.cos(theta), np.sin(theta)
            rotation = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
            position = rotation @ np.array(source["position_ecef_m"])
            velocity = rotation @ np.array(source["velocity_ecef_mps"])
            speed = np.linalg.norm(velocity)
            with contextlib.redirect_stdout(io.StringIO()):
                orbit = calcOrbit(-velocity/speed, speed, speed, position, jd,
                                  stations_fixed=True, reference_init=True,
                                  rotation_correction=True)
            wmpl = np.array([np.degrees(orbit.ra_g), np.degrees(orbit.dec_g),
                             orbit.v_g, np.degrees(orbit.L_g-orbit.la_sun),
                             np.degrees(orbit.B_g), np.degrees(orbit.la_sun)])
            wmpl[3] = (wmpl[3] + 180.0) % 360.0 - 180.0
            native = np.array(source["rust_radiant"])
            ra1, de1, ra2, de2 = np.radians([native[0], native[1], wmpl[0], wmpl[1]])
            cosine = np.sin(de1)*np.sin(de2) + np.cos(de1)*np.cos(de2)*np.cos(ra1-ra2)
            separation = np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))*60.0
            if not np.all(np.isfinite(wmpl)):
                raise ValueError("nonfinite WMPL orbit")
            rows.append({**source, "wmpl_radiant": wmpl.tolist(),
                         "wmpl_minus_rust_Vg_mps": float(wmpl[2]-native[2]),
                         "radiant_separation_arcmin": float(separation),
                         "wmpl_minus_rust_solar_longitude_deg": float((wmpl[5]-native[5]+180)%360-180),
                         "tt_minus_utc_s": float((jd2DynamicalTimeJD(jd)-jd)*86400.0)})
        except Exception as error:
            errors.append({"event": source["event"], "case": source["case"], "error": str(error)})
    summary = {}
    for case in sorted({row["case"] for row in rows}):
        subset = [row for row in rows if row["case"] == case]
        summary[case] = {"events": len(subset)}
        for key in ["wmpl_minus_rust_Vg_mps", "radiant_separation_arcmin",
                    "wmpl_minus_rust_solar_longitude_deg"]:
            values = np.array([row[key] for row in subset])
            summary[case][key+"_q025_q50_q975"] = np.quantile(values, [0.025, 0.5, 0.975]).tolist()
    output = {"kind": "wmpl_orbit_reference", "comparison": "same fitted radar states; orbit corrections only, no independent WMPL trajectory fit",
              "wmpl_commit": subprocess.check_output(["git", "-C", str(args.wmpl_root), "rev-parse", "HEAD"], text=True).strip(),
              "ephemeris": str(args.ephemeris.resolve()), "summary": summary, "errors": errors, "rows": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".partial.json")
    temporary.write_text(json.dumps(output, allow_nan=False))
    temporary.replace(args.output)
    print(json.dumps({"summary": summary, "errors": len(errors)}, indent=2))


if __name__ == "__main__":
    main()
