"""Python MAARSY fitted-state -> unmodified WMPL -> HDF5 orbit pipeline.

Consumes msis_xhat/msis_cov/t0 from msis_trajectory.py. No Rust, REBOUND,
dasst or pyorb is used. Output files are derived sidecars; inputs stay read-only.
Monte Carlo errors propagate the supplied fit covariance, conditional on its
calibration, alias choice, pulse selection and trajectory model.
"""
from __future__ import annotations

import argparse
import configparser
import contextlib
import hashlib
import importlib
import os
from pathlib import Path
import subprocess
import sys
import types

import h5py
import numpy as np

SITE = (69.29836217360676, 16.04139069818655, 1.0)
PARAMETERS = ("a", "e", "i", "argperi", "node", "M", "vg", "sun_long",
              "beta", "ra", "dec", "solar_longitude", "q", "inv_a",
              "v_ground", "radiant_elevation")
UNITS = ("AU", "1", "deg", "deg", "deg", "deg", "m/s", "deg", "deg",
         "deg", "deg", "deg", "AU", "AU^-1", "m/s", "deg")
ANGULAR = (3, 4, 5, 7, 9, 11)
SIGMA_NAMES = {"sun_long": "sun_sigma_long", "beta": "sigma_beta"}
SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def station_geometry(site=SITE):
    lat, lon = np.radians(site[:2])
    sl, cl, sp, cp = np.sin(lon), np.cos(lon), np.sin(lat), np.cos(lat)
    rotation = np.array([[-sl, -sp*cl, cp*cl], [cl, -sp*sl, cp*sl], [0., cp, sp]])
    e2 = 6.6943799901413165e-3
    n = 6378137. / np.sqrt(1. - e2*sp*sp)
    origin = np.array([(n+site[2])*cp*cl, (n+site[2])*cp*sl,
                       (n*(1.-e2)+site[2])*sp])
    return origin, rotation


class WMPL:
    def __init__(self, ephemeris, root=None):
        if root is None:
            root = os.environ.get("WMPL_ROOT")
        project = Path(__file__).resolve().parent
        for name in ("WesternMeteorPyLib", "wmpl_orbit_reference"):
            sibling = project.parent / name
            if root is None and (sibling / "wmpl").is_dir():
                root = sibling
        self.root = Path(root).resolve() if root else None
        if self.root:
            package_path = self.root / "wmpl"
            if not package_path.is_dir():
                raise ValueError(f"WMPL source directory missing: {package_path}")
            # Bypass only the eager package importer for unrelated camera tools.
            # All orbit, ephemeris and coordinate routines remain upstream WMPL.
            if "wmpl" not in sys.modules:
                package = types.ModuleType("wmpl")
                package.__path__ = [str(package_path)]
                sys.modules["wmpl"] = package
            elif str(package_path) not in list(sys.modules["wmpl"].__path__):
                raise ValueError("a different WMPL source tree is already imported")
        with contextlib.redirect_stdout(sys.stderr):
            config = importlib.import_module("wmpl.Config").config
            self.calc_orbit = importlib.import_module("wmpl.Trajectory.Orbit").calcOrbit
            self.lst = importlib.import_module("wmpl.Utils.TrajConversions").jd2LST
        selected = Path(ephemeris or config.jpl_ephem_file).expanduser()
        if ephemeris is None and not selected.is_file():
            for candidate in (project/"daniel/de430.bsp", project.parent/"rebound_examples/data/de430.bsp"):
                if candidate.is_file():
                    selected = candidate
                    break
        self.ephemeris = selected.resolve()
        if not self.ephemeris.is_file():
            raise FileNotFoundError("Supply --ephemeris /path/to/de430.bsp")
        config.jpl_ephem_file = str(self.ephemeris)
        self.origin, self.enu = station_geometry()
        self.commit = "installed-package"
        if self.root:
            result = subprocess.run(["git", "-C", str(self.root), "rev-parse", "HEAD"],
                                    capture_output=True, text=True)
            if result.returncode == 0:
                self.commit = result.stdout.strip()

    def orbit(self, state, epoch):
        state = np.asarray(state, dtype=float)
        if state.shape != (6,) or not np.all(np.isfinite(state)):
            raise ValueError("six finite ENU position/ground-velocity components required")
        jd = 2440587.5 + float(epoch)/86400.
        theta = np.radians(self.lst(jd, 0.)[1])
        c, s = np.cos(theta), np.sin(theta)
        spin = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
        position = spin @ (self.origin + self.enu @ state[:3])
        velocity = spin @ self.enu @ state[3:]
        speed = float(np.linalg.norm(velocity))
        if speed <= 0:
            raise ValueError("zero ground-relative velocity")
        with contextlib.redirect_stdout(sys.stderr):
            orbit = self.calc_orbit(-velocity/speed, speed, speed, position, jd,
                                    stations_fixed=True, reference_init=True,
                                    rotation_correction=True)
        if orbit.jd_ref != jd:
            raise ValueError("WMPL changed the fitted-state reference epoch")
        if orbit.v_g is None or not np.isfinite(orbit.v_g):
            raise ValueError("no unbound geocentric asymptote")
        deg = lambda x: np.degrees(x) if x is not None else np.nan
        result = np.array([orbit.a, orbit.e, deg(orbit.i), deg(orbit.peri),
                           deg(orbit.node), deg(orbit.mean_anomaly), orbit.v_g,
                           (deg(orbit.L_g-orbit.la_sun)+180.) % 360.-180.,
                           deg(orbit.B_g), deg(orbit.ra_g), deg(orbit.dec_g),
                           deg(orbit.la_sun), orbit.q, 1./orbit.a, speed,
                           deg(np.arcsin(np.clip(-state[5]/speed, -1., 1.)))], dtype=float)
        if orbit.e >= 1.:
            result[5] = np.nan  # Elliptic mean anomaly is undefined here.
        return result


def covariance_factor(covariance):
    covariance = np.asarray(covariance, dtype=float)
    if covariance.ndim != 2 or covariance.shape[0] != covariance.shape[1] or not np.all(np.isfinite(covariance)):
        raise ValueError("nonfinite supplied fit covariance")
    variance = np.diag(covariance)
    if np.any(variance < 0):
        raise ValueError("supplied fit covariance is not positive semidefinite")
    scale = np.sqrt(variance)
    zero = scale == 0
    if np.any(covariance[zero, :] != 0) or np.any(covariance[:, zero] != 0):
        raise ValueError("zero-variance parameter has nonzero cross covariance")
    safe = np.where(zero, 1., scale)
    correlation = covariance / np.outer(safe, safe)
    if not np.allclose(correlation, correlation.T, rtol=1e-10, atol=1e-12):
        raise ValueError("supplied fit covariance is not symmetric")
    # Validate in dimensionless coordinates; mixed m, m/s and kg/m^2 units
    # must not make a bad small-variance parameter look like round-off.
    values, vectors = np.linalg.eigh((correlation+correlation.T)/2.)
    tolerance = 100*np.finfo(float).eps*np.max(np.abs(values))
    if np.min(values) < -tolerance:
        raise ValueError("supplied fit covariance is not positive semidefinite")
    # Only negative round-off at machine precision is removed, not bad modes.
    return scale[:, None] * vectors * np.sqrt(np.maximum(values, 0.))[None, :]


def ensemble_statistics(nominal, samples):
    samples = np.asarray(samples, dtype=float).copy()
    for i in ANGULAR:
        samples[:, i] = nominal[i] + (samples[:, i]-nominal[i]+180.) % 360.-180.
    covariance = np.full((16, 16), np.nan)
    counts = np.zeros((16, 16), dtype=np.uint64)
    quantiles = np.full((16, 3), np.nan)
    for i in range(16):
        finite = samples[np.isfinite(samples[:, i]), i]
        if len(finite):
            quantiles[i] = np.quantile(finite, [0.025, 0.5, 0.975])
        for j in range(i, 16):
            good = np.isfinite(samples[:, i]) & np.isfinite(samples[:, j])
            counts[i, j] = counts[j, i] = np.count_nonzero(good)
            if counts[i, j] > 1:
                value = np.cov(samples[good, i], samples[good, j], ddof=1)[0, 1]
                covariance[i, j] = covariance[j, i] = value
    sigma = np.sqrt(np.diag(covariance))
    good = np.all(np.isfinite(samples[:, 7:9]), axis=1)
    beta, lon = np.radians(samples[good, 8]), np.radians(samples[good, 7])
    # atan2 of cross/dot remains stable for very small angular uncertainties.
    directions = np.column_stack([np.cos(beta)*np.cos(lon), np.cos(beta)*np.sin(lon), np.sin(beta)])
    b, l = np.radians(nominal[[8, 7]])
    unit = np.array([np.cos(b)*np.cos(l), np.cos(b)*np.sin(l), np.sin(b)])
    angles = np.degrees(np.arctan2(np.linalg.norm(np.cross(directions, unit), axis=1), directions @ unit))
    radii = np.quantile(angles, [.68, .95]) if len(angles) else np.full(2, np.nan)
    return covariance, sigma, counts, quantiles, radii


def _legacy_atmosphere(epoch):
    # The existing fitter parses its own CLI on import. Give it an isolated,
    # harmless argument list; no fit is rerun and no source event is opened.
    argv, cwd = sys.argv[:], Path.cwd()
    try:
        sys.argv = ["msis_trajectory.py", "-d", ".", "-o", "."]
        os.chdir(Path(__file__).resolve().parent)
        # The legacy height-cache constructor prints its entire 40^3 grid.
        # Keep diagnostics from that helper out of batch logs.
        with open(os.devnull, "w") as quiet, contextlib.redirect_stdout(quiet):
            module = importlib.import_module("msis_trajectory")
            if tuple(module.mc.coords[k] for k in ("lat", "lon", "alt")) != SITE:
                raise ValueError("Python MSIS fitter station differs from the WMPL station")
            model = module.msis_trajectory(*SITE)
            model.set_date_unix(epoch)
        return model
    finally:
        sys.argv = argv
        os.chdir(cwd)


def atmospheric_state(model, fit, fixed_dt=None):
    if fit[6] <= 0:
        raise ValueError("nonpositive density-times-radius sample")
    if fixed_dt == 0 or (fixed_dt is None and fit[2] >= 140e3):
        return fit[:6].copy(), 0.
    kwargs = {} if fixed_dt is None else {"max_t": abs(fixed_dt)+.002, "max_height": np.inf}
    times, positions, speeds, direction = model.reverse_model(fit[:3], fit[3:6], fit[6], **kwargs)
    if len(times) < 2:
        raise ValueError("empty reverse atmospheric propagation")
    if fixed_dt is None:
        if positions[-1, 2] < 139e3:
            raise ValueError("reverse atmosphere did not reach the entry altitude")
        return np.r_[positions[-1], speeds[-1]*direction], float(times[-1])
    if times[-1] > fixed_dt:
        raise ValueError("reverse atmospheric sample does not cover the common epoch")
    position = [np.interp(fixed_dt, times[::-1], positions[::-1, k]) for k in range(3)]
    speed = np.interp(fixed_dt, times[::-1], speeds[::-1])
    return np.r_[position, speed*direction], float(fixed_dt)


def _put(h, name, value, **attrs):
    if isinstance(value, str):
        value = np.array(value, dtype=h5py.string_dtype("utf-8"))
    array = np.asarray(value)
    options = {"compression": "gzip", "compression_opts": 4, "shuffle": True} if array.dtype.kind in "fibu" and array.size > 64 else {}
    dataset = h.create_dataset(name, data=value, **options)
    for key, val in attrs.items():
        dataset.attrs[key] = val
    return dataset


def _same_file(a, b):
    a, b = Path(a).resolve(), Path(b).resolve()
    return a == b or (a.exists() and b.exists() and a.samefile(b))


def _write_stage(h, prefix, epoch, nominal, states, draws, valid, statistics):
    cov, sigma, counts, quantiles, radii = statistics
    _put(h, prefix+"parameters", nominal, column_order=",".join(PARAMETERS), units=",".join(UNITS))
    _put(h, prefix+"parameter_cov", cov)
    _put(h, prefix+"parameter_sigma", sigma)
    _put(h, prefix+"parameter_quantiles_025_50_975", quantiles)
    _put(h, prefix+"covariance_draw_count", counts)
    _put(h, prefix+"kep", nominal[:6], order="a,e,i,argperi,node,M", units="AU,1,deg,deg,deg,deg")
    _put(h, prefix+"kep_cov", cov[:6, :6])
    _put(h, prefix+"kep_sigma", sigma[:6])
    for i, name in enumerate(PARAMETERS[6:], 6):
        _put(h, prefix+name, nominal[i], units=UNITS[i])
        _put(h, prefix+SIGMA_NAMES.get(name, "sigma_"+name), sigma[i], units=UNITS[i])
    _put(h, prefix+"orbit_t0", epoch, units="Unix UTC seconds; common fitted-state epoch for nominal and every draw")
    _put(h, prefix+"radiant_radius_68_95_deg", radii)
    tangent = np.diag([np.cos(np.radians(nominal[8])), 1.])
    _put(h, prefix+"radiant_tangent_cov_deg2", tangent @ cov[7:9, 7:9] @ tangent,
         axes="cos(beta)*delta(lambda),delta(beta)")
    _put(h, prefix+"mc_requested", len(draws))
    _put(h, prefix+"mc_valid", valid)
    _put(h, prefix+"uncertainty_flags", np.uint32(0 if valid >= .9*len(draws) else 1), definition="1: fewer than 90 percent of draws yielded an unbound geocentric radiant")
    if len(states):
        _put(h, prefix+"mc_fit_samples", draws)
        _put(h, prefix+"mc_orbit_samples", states)


def od_file(fname, n_samps=256, extrapolate_atmospheric_entry=False, *,
            converter=None, ephemeris=None, wmpl_root=None, output=None,
            seed=8745, include_rejected=False, save_samples=False):
    """Read an existing MSIS fit and write a derived WMPL HDF5 sidecar."""
    source = Path(fname).resolve()
    destination = Path(output).resolve() if output else source.parent / "wmpl" / source.name
    if _same_file(destination, source):
        raise ValueError("WMPL output must differ from the read-only source event")
    if n_samps < 32:
        raise ValueError("at least 32 Monte Carlo samples required")
    with h5py.File(source, "r") as h:
        if not include_rejected and ("do_orbit" not in h or not bool(h["do_orbit"][()])):
            return None
        fit = np.asarray(h["msis_xhat"][()], dtype=float).reshape(-1)
        covariance = np.asarray(h["msis_cov"][()], dtype=float)
        epoch = float(h["t0"][()])
        fit_version = str(h["msis_xhat"].attrs.get("fit_version", "unspecified source fit"))
    if fit.shape != (7,) or covariance.shape != (7, 7) or not np.all(np.isfinite(fit)) or not np.isfinite(epoch):
        raise ValueError("expected finite msis_xhat[7], msis_cov[7,7], t0 Unix UTC")
    covariance_factor(covariance)
    converter = converter or WMPL(ephemeris, wmpl_root)
    digest = hashlib.sha256(f"{seed}|{source.name}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
    model = _legacy_atmosphere(epoch) if extrapolate_atmospheric_entry else None
    stages = [("wmpl_", fit[:6], 0.)]
    if model:
        entry, dt = atmospheric_state(model, fit)
        stages.append(("wmpl_above_atmos_", entry, dt))
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = destination.with_name(destination.name+f".{os.getpid()}.partial")
    try:
        with h5py.File(temp, "w") as h:
            h.attrs["schema"] = "maarsy-python-wmpl-v1"
            h.attrs["source_event"] = str(source)
            h.attrs["source_fit_version"] = fit_version
            h.attrs["source_fit_sha256"] = hashlib.sha256(fit.tobytes()+covariance.tobytes()+np.float64(epoch).tobytes()).hexdigest()
            h.attrs["wmpl_commit"] = converter.commit
            h.attrs["pipeline_source_sha256"] = SOURCE_SHA256
            h.attrs["ephemeris"] = str(converter.ephemeris)
            h.attrs["uncertainty"] = ("Monte Carlo propagation of supplied msis_cov, not resampled trajectory fits. Conditional on its calibration, alias, pulse mask, model and timestamps. Not a validated total error; no clock, calibration or atmospheric-density uncertainty added.")
            h.attrs["angular_statistics"] = "unwrap around nominal; pairwise finite covariance counts; undefined elliptic M stays NaN; sigma is ensemble spread, not divided by sqrt(N)"
            h.attrs["state_convention"] = "physical ENU position in m and ground-relative velocity in m/s; Earth rotation corrected once by stock WMPL"
            h.attrs["atmosphere"] = "optional legacy Python straight-line MSIS reverse drag; every draw propagated to the nominal entry epoch"
            _put(h, "msis_xhat", fit)
            _put(h, "msis_cov", covariance)
            _put(h, "t0", epoch)
            _put(h, "wmpl_detect_t0", epoch, units="Unix UTC seconds at source voltage/fit reference epoch")
            _put(h, "station_lat_lon_height", SITE, units="deg,deg,m")
            _put(h, "wmpl_mc_seed", np.uint64(int.from_bytes(digest[:8], "little")))
            if model is not None:
                _put(h, "wmpl_atmosphere_height_m", model.rhof.x)
                _put(h, "wmpl_atmosphere_density_kg_m3", model.rho)
            for prefix, state, dt in stages:
                nominal = converter.orbit(state, epoch+dt)
                dimension = 7 if dt != 0 else 6
                factor = covariance_factor(covariance[:dimension, :dimension])
                draws = fit[:dimension] + rng.standard_normal((n_samps, dimension)) @ factor.T
                values = np.full((n_samps, 16), np.nan)
                for i, draw in enumerate(draws):
                    try:
                        physical = atmospheric_state(model, draw, fixed_dt=dt)[0] if dt != 0 else draw[:6]
                        values[i] = converter.orbit(physical, epoch+dt)
                    except (ValueError, ArithmeticError, RuntimeError):
                        # A failed/unbound draw remains missing, never replaced
                        # with the nominal solution or silently redrawn.
                        if dt == 0:
                            values[i, 14] = np.linalg.norm(draw[3:6])
                valid = int(np.count_nonzero(np.all(np.isfinite(values[:, 6:11]), axis=1)))
                stats = ensemble_statistics(nominal, values)
                _write_stage(h, prefix, epoch+dt, nominal, values if save_samples else [], draws,
                             valid, stats)
                _put(h, prefix+"state_enu", state, units="m,m,m,m/s,m/s,m/s")
                _put(h, prefix+"atmospheric_dt", dt, units="s relative to wmpl_detect_t0")
            h.flush()
        os.replace(temp, destination)
    except BaseException:
        temp.unlink(missing_ok=True)
        raise
    return destination


def write_catalogue(records, destination):
    """One row per requested source, including skipped and failed events."""
    records = sorted(records)
    destination = Path(destination).resolve()
    if any(_same_file(destination, source) or (result and _same_file(destination, result))
           for _, source, result, _ in records):
        raise ValueError("catalogue must differ from all source and event-output files")
    template = next((Path(result) for _, _, result, _ in records if result), None)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = destination.with_name(destination.name+f".{os.getpid()}.partial")
    try:
        with h5py.File(temp, "w") as out:
            out.attrs["schema"] = "maarsy-python-wmpl-catalogue-v1"
            out.attrs["uncertainty"] = "Conditional propagation of supplied msis_cov; no resampled fits or total calibration/alias/model uncertainty"
            dtype = h5py.string_dtype("utf-8")
            _put(out, "fn", np.array([r[1] for r in records], dtype=dtype))
            _put(out, "wmpl_event_name", np.array([Path(r[1]).name for r in records], dtype=dtype))
            _put(out, "status", np.array([r[3] for r in records], dtype=dtype))
            fields = {}
            if template:
                with h5py.File(template, "r") as source:
                    for key in source:
                        if ((key.startswith("wmpl_") or key in {"msis_xhat", "msis_cov", "t0"})
                                and "samples" not in key and not key.startswith("wmpl_atmosphere_")
                                and source[key].dtype.kind in "fibu"):
                            dataset = source[key]
                            fill = np.nan if dataset.dtype.kind == "f" else 0
                            array = np.full((len(records),)+dataset.shape, fill, dtype=dataset.dtype)
                            fields[key] = (array, dict(dataset.attrs))
                    for key in ("wmpl_commit", "pipeline_source_sha256", "ephemeris", "state_convention", "angular_statistics"):
                        out.attrs[key] = source.attrs[key]
            for i, (_, _, result, _) in enumerate(records):
                if result:
                    with h5py.File(result, "r") as source:
                        for key, (array, _) in fields.items():
                            array[i] = source[key][()]
            for key, (array, attrs) in fields.items():
                _put(out, key, array, **attrs)
            out.flush()
        os.replace(temp, destination)
    except BaseException:
        temp.unlink(missing_ok=True)
        raise
    return destination


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-f", "--file", type=Path)
    parser.add_argument("-d", "--data-path", "--data_path", type=Path)
    parser.add_argument("-o", "--output-path", "--output_path", type=Path)
    parser.add_argument("--catalogue", type=Path, help="combined HDF5; defaults to wmpl/catalogue.h5 for a directory run")
    parser.add_argument("-c", "--config-file", "--config_file", type=Path)
    parser.add_argument("--wmpl-root", type=Path)
    parser.add_argument("--ephemeris", default=os.environ.get("WMPL_EPHEMERIS"), type=Path)
    parser.add_argument("--orbit-mc-samples", type=int, default=256)
    parser.add_argument("--orbit-mc-seed", type=int, default=8745)
    parser.add_argument("--above-atmosphere", action="store_true")
    parser.add_argument("--include-rejected", action="store_true")
    parser.add_argument("--save-samples", action="store_true")
    args = parser.parse_args(argv)
    for key in ("file", "data_path", "output_path", "config_file", "wmpl_root", "ephemeris", "catalogue"):
        value = getattr(args, key)
        if value is not None:
            setattr(args, key, Path(value).expanduser())
    if args.config_file:
        config = configparser.ConfigParser()
        if not config.read(args.config_file):
            parser.error("config file not readable")
        if args.data_path is None and config.has_option("radar", "data_path"):
            args.data_path = Path(config["radar"]["data_path"]).expanduser()
        for key, option in (("wmpl_root", "wmpl_root"), ("ephemeris", "wmpl_ephemeris")):
            if getattr(args, key) is None and config.has_option("radar", option):
                setattr(args, key, Path(config["radar"][option]).expanduser())
    if not args.file and not args.data_path:
        parser.error("specify -f FILE or -d DIRECTORY")
    files = [args.file] if args.file else sorted(args.data_path.glob("2*.h5"))
    if not files:
        parser.error("no event HDF5 files found")
    if args.orbit_mc_samples < 32:
        parser.error("--orbit-mc-samples must be at least 32")
    rank, size, comm = 0, 1, None
    if any(int(os.environ.get(k, "1")) > 1 for k in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "MV2_COMM_WORLD_SIZE")):
        from mpi4py import MPI
        comm = MPI.COMM_WORLD
        rank, size = comm.Get_rank(), comm.Get_size()
    converter = WMPL(args.ephemeris, args.wmpl_root)
    failures, records = 0, []
    for index in range(rank, len(files), size):
        path = files[index]
        destination = (args.output_path / path.name) if args.output_path else None
        try:
            result = od_file(path, args.orbit_mc_samples, args.above_atmosphere,
                             converter=converter, output=destination, seed=args.orbit_mc_seed,
                             include_rejected=args.include_rejected, save_samples=args.save_samples)
            print(f"{path}: {result if result else 'skipped (not accepted for orbit)'}", flush=True)
            records.append((index, str(path.resolve()), str(result) if result else None,
                            "ok" if result else "skipped: not accepted for orbit"))
        except Exception as error:
            failures += 1
            print(f"{path}: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
            records.append((index, str(path.resolve()), None, f"failed: {type(error).__name__}: {error}"))
    if comm is not None:
        from mpi4py import MPI
        failures = comm.allreduce(failures, op=MPI.SUM)
        gathered = comm.gather(records, root=0)
        if rank == 0:
            records = [r for batch in gathered for r in batch]
    catalogue_failed = False
    if rank == 0 and (args.catalogue or not args.file):
        destination = args.catalogue or (args.output_path or files[0].parent/"wmpl")/"catalogue.h5"
        try:
            print(f"Catalogue: {write_catalogue(records, destination)}", flush=True)
        except Exception as error:
            catalogue_failed = True
            print(f"Catalogue failed: {error}", file=sys.stderr, flush=True)
    if comm is not None:
        catalogue_failed = comm.bcast(catalogue_failed, root=0)
    return 1 if failures or catalogue_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
