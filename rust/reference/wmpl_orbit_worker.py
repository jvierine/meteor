"""Resident, unmodified-WMPL orbit adapter; Rust owns refits, ensembles and HDF5.

One JSON line in/out is an ephemeral pipe, never the catalogue format. Inputs
are physical ground-relative ENU or ECEF states at the radar fit epoch UTC.
"""
import argparse
import contextlib
import json
import sys
import types
from pathlib import Path

import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wmpl-root", type=Path, required=True)
    p.add_argument("--ephemeris", type=Path, required=True)
    a = p.parse_args()
    # Avoid the package's eager import of unrelated camera/network utilities;
    # the orbit/coordinate modules below remain upstream, unmodified WMPL.
    package = types.ModuleType("wmpl")
    package.__path__ = [str(a.wmpl_root / "wmpl")]
    sys.modules["wmpl"] = package
    with contextlib.redirect_stdout(sys.stderr):
        from wmpl.Config import config
        from wmpl.Trajectory.Orbit import calcOrbit
        from wmpl.Utils.TrajConversions import jd2LST
    config.jpl_ephem_file = str(a.ephemeris.resolve())
    lat, lon = np.radians([69.29836217360676, 16.04139069818655])
    enu = np.array([[-np.sin(lon), -np.sin(lat)*np.cos(lon), np.cos(lat)*np.cos(lon)],
                    [np.cos(lon), -np.sin(lat)*np.sin(lon), np.cos(lat)*np.sin(lon)],
                    [0., np.cos(lat), np.sin(lat)]])
    e2 = 6.6943799901413165e-3
    n = 6378137. / np.sqrt(1. - e2*np.sin(lat)**2)
    origin = np.array([(n+1.)*np.cos(lat)*np.cos(lon),
                       (n+1.)*np.cos(lat)*np.sin(lon), (n*(1.-e2)+1.)*np.sin(lat)])
    for line in sys.stdin:
        try:
            request = json.loads(line)
            if request.get("frame", "enu") not in {"enu", "ecef"}:
                raise ValueError("unsupported state frame")
            ecef = request.get("frame", "enu") == "ecef"
            jd = 2440587.5 + request["epoch"] / 86400.
            theta = np.radians(jd2LST(jd, 0.)[1])
            c, s = np.cos(theta), np.sin(theta)
            spin = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
            rows, errors = [], []
            for state in request["states"]:
                try:
                    state = np.asarray(state, dtype=float)
                    r = spin @ (state[:3] if ecef else origin + enu @ state[:3])
                    v = spin @ (state[3:6] if ecef else enu @ state[3:6])
                    speed = np.linalg.norm(v)
                    with contextlib.redirect_stdout(sys.stderr):
                        o = calcOrbit(-v/speed, speed, speed, r, jd,
                                      stations_fixed=True, reference_init=True,
                                      rotation_correction=True)
                    if o.jd_ref != jd:
                        raise ValueError("WMPL changed the supplied state epoch")
                    if o.v_g is None or not np.isfinite(o.v_g):
                        raise ValueError("no unbound geocentric asymptote")
                    deg = lambda x: float(np.degrees(x)) if x is not None else None
                    row = [o.a, o.e, deg(o.i), deg(o.peri), deg(o.node), deg(o.mean_anomaly),
                           o.v_g, (deg(o.L_g-o.la_sun)+180.) % 360. - 180., deg(o.B_g),
                           deg(o.ra_g), deg(o.dec_g), deg(o.la_sun), o.q,
                           1./o.a if o.a else None, speed,
                           float(np.degrees(np.arcsin(np.clip(-np.dot(state[3:6], enu[:, 2])/speed if ecef else -state[5]/speed, -1., 1.))))]
                    if o.e is not None and o.e >= 1:
                        row[5] = None
                    rows.append([float(x) if x is not None and np.isfinite(x) else None for x in row])
                    errors.append(None)
                except Exception as error:
                    if ecef:
                        # Ground-speed uncertainty remains defined for Earth-bound draws.
                        partial = [None] * 16
                        if np.all(np.isfinite(state)):
                            partial[14] = float(np.linalg.norm(state[3:6]))
                        rows.append(partial)
                    else:
                        rows.append(None)
                    errors.append(str(error))
            result = {"rows": rows, "errors": errors, "epoch_jd_utc": jd}
        except Exception as error:
            result = {"error": str(error)}
        print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
