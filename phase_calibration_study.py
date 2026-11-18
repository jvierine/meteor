"""Read-only monthly/Geminid phase-calibration study, one independent day per MPI task.

The direction-gradient gauge is set by training-event peak-SNR beam centering.
It is an assumption, not an external absolute phase calibration. Held-out events
never enter self-calibration. Original event HDF5 files are opened read-only.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import traceback

import h5py
import numpy as np
from mpi4py import MPI
from scipy.optimize import least_squares

from rust.native import image, line_fit, cross_phases
from rust.fitting import fit_pulses, write_fit

C = 299792458.0
K = 2*np.pi*53.5e6/C
IPP = 0.001
PHASE_DEG = np.array([160.706296,17.715985,5.499101,0.,-5.865708,-12.842389,4.229617,-8.033325,
                      123.543139,76.720319,100.305434,59.669542,48.753974,108.650792,60.193235,76.198433])
COMM = MPI.COMM_WORLD


def text(a):
    return a.decode() if isinstance(a, bytes) else str(a)


def inventory(root, months=None):
    jobs = []
    for p in sorted(root.glob("20??/??/kep_collect.h5")):
        ym = p.parent.parent.name+p.parent.name
        if months and ym not in months:
            continue
        with h5py.File(p, "r") as h:
            names = [Path(text(f)).name for f in h["fn"][()]]
        counts = Counter(n[:8] for n in names if n[:8].isdigit())
        if not counts:
            continue
        # Choose by calendar date and sample availability, never by inferred direction.
        eligible = [d for d, n in counts.items() if n >= 100] or list(counts)
        day = min(eligible, key=lambda d: (abs(int(d[-2:])-15), d))
        jobs.append(("monthly", day, str(p.parent), [n for n in names if n.startswith(day)]))
        if p.parent.name == "12":
            for dd in range(12, 17):
                d = ym+f"{dd:02d}"
                if d in counts:
                    jobs.append(("geminids", d, str(p.parent), [n for n in names if n.startswith(d)]))
    return jobs


def read_events(folder, names, max_samples):
    events, errors = [], []
    for name in names:
        f = Path(folder)/name
        try:
            with h5py.File(f, "r") as h:
                # Membership in kep_collect AND explicit accepted flag are required.
                if "do_orbit" not in h or not bool(h["do_orbit"][()]):
                    continue
                pairs = h["pairs"][()].astype(int)
                z = h["zxc"][()]
                snr_all = h["snr"][()]
                # zxc is NaN when the matched-filter pulse selection rejected it.
                # Do not reuse imaging gidx: it depends on the old phase calibration.
                g = np.arange(min(len(z),len(snr_all)),dtype=int)
                valid = np.all(np.isfinite(z[g]), axis=1) & np.isfinite(snr_all[g]) & (snr_all[g] > 0)
                g = g[valid]
                if len(g) < 1:
                    continue
                peak = int(g[np.argmax(snr_all[g])])
                xy = np.column_stack([h["x"][()], h["y"][()]])
                phase = np.deg2rad(PHASE_DEG)
                raw_z = z[g].copy()
                z = z[g]*np.exp(1j*(phase[pairs[:, 1]]-phase[pairs[:, 0]]))
                times=h["t_idx"][()][g]*IPP
                fit_mask=np.isin(np.rint(times*1e9).astype(np.int64),np.rint(h["msis_timevec"][()]*1e9).astype(np.int64))
                range_vec=h["rvec"][()]
                original_parameters=h["msis_xhat"][()] if "msis_xhat" in h else np.full(7,np.nan)
                events.append(dict(name=name, t0=float(h["t0"][()]),
                    t=h["t_idx"][()][g]*IPP, r=h["r"][()][g], snr=snr_all[g], z=z,
                    original_gidx=np.isin(g,h["gidx"][()]),
                    raw_z=raw_z,source_row_index=g,pulse_index=h["t_idx"][()][g],
                    raw_background=h["zxc_bg"][()][g] if "zxc_bg" in h else np.full_like(raw_z,np.nan),
                    raw_std=h["zxc_std"][()][g] if "zxc_std" in h else np.full(raw_z.shape,np.nan),
                    source_path=str(f),source_mtime_ns=f.stat().st_mtime_ns,
                    fit_mask=fit_mask, doppler_phase=np.angle(h["zpp"][()][0,g]),
                    range_gate=float(range_vec[1]-range_vec[0]),minimum_range=float(range_vec[0]),
                    original_parameters=original_parameters,
                    pairs=pairs, xy=xy, peak=int(np.flatnonzero(g == peak)[0]),
                    train=int(hashlib.sha256(name.encode()).hexdigest()[:8],16)%5 != 0,
                    original_state=original_parameters[:6]))
        except Exception as ex:
            errors.append(f"{name}: {type(ex).__name__}: {ex}")
    return events, errors


def group_geometry(events, pair_indices, channels, reference):
    pairs = events[0]["pairs"][pair_indices]
    xy = events[0]["xy"]
    baseline = K*(xy[pairs[:, 1]]-xy[pairs[:, 0]])
    free = [ch for ch in channels if ch != reference]
    design = np.array([[int(b == ch)-int(a == ch) for ch in free] for a,b in pairs], float)
    return pairs, xy, baseline, free, design


def calibrate(events, pair_indices, channels, reference, iterations, radius=0.105):
    pairs, xy, baseline, free, design = group_geometry(events,pair_indices,channels,reference)
    z = np.concatenate([e["z"][:, pair_indices] for e in events])
    lengths = np.array([len(e["t"]) for e in events])
    eid = np.repeat(np.arange(len(events)), lengths)
    train_ev = np.array([e["train"] for e in events])
    train = train_ev[eid]
    w = np.concatenate([e["snr"] for e in events]).astype(float)
    w /= np.mean(w[train])
    starts = np.r_[0,np.cumsum(lengths)[:-1]]
    peaks = starts+np.array([e["peak"] for e in events])
    if train_ev.sum() < 20 or (~train_ev).sum() < 5:
        raise ValueError("too few independent training/validation events")
    phase = np.zeros(len(free))
    before = image(z, baseline, radius=radius)
    history = []
    for _ in range(iterations):
        current = image(z*np.exp(1j*(design@phase)),baseline,radius=radius)
        model = current[:, :2]@baseline.T
        unit = z/np.maximum(np.abs(z),1e-30)
        summed = np.sum(w[train,None]*unit[train]*np.exp(-1j*model[train]),axis=0)
        magnitude = np.abs(summed)
        unit_sum = summed/np.maximum(magnitude,1e-30)
        def resid(p):
            q = (unit_sum*np.exp(1j*(design@p))-1.)*np.sqrt(magnitude)
            return np.r_[q.real,q.imag]
        result = least_squares(resid, phase, max_nfev=100, ftol=1e-9, xtol=1e-9, gtol=1e-9)
        if not result.success:
            raise RuntimeError("channel phase optimisation did not converge")
        phase = result.x
        current = image(z*np.exp(1j*(design@phase)),baseline,radius=radius)
        # Centre the actual SNR-weighted pulse distribution, not event peaks.
        center = np.array([weighted_median(current[train,j],w[train]) for j in range(2)])
        phase -= K*((xy[free]-xy[reference])@center)
        history.append(np.r_[phase, center, np.mean(current[train,2])])
    after = image(z*np.exp(1j*(design@phase)),baseline,radius=radius)
    full_phase = np.zeros(16)
    full_phase[free] = np.angle(np.exp(1j*phase))
    return dict(before=before, after=after, phase=full_phase, history=np.array(history),
                eid=eid, peaks=peaks, train=train_ev, baseline=baseline)


def weighted_median(values, weights):
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    return values[order[np.searchsorted(cumulative,cumulative[-1]/2)]]


def write_sidecar(job,events,errors,args):
    """All uncalibrated observables, before fitting or new coherence selection."""
    mode,day,folder,names=job
    destination=args.output/"sidecars"/f"{mode}_{day}_cross_phases.h5"
    if destination.exists() and not args.overwrite:return
    destination.parent.mkdir(parents=True,exist_ok=True)
    temporary=destination.with_suffix(f".rank{COMM.rank}.partial.h5")
    with h5py.File(temporary,"w") as h:
        h.attrs.update(schema="maarsy-calibration-observations-v1",date=day,purpose=mode,
            source_catalogue=str(Path(folder)/"kep_collect.h5"),catalogue_entries=len(names),
            accepted_event_rule="kep_collect membership AND do_orbit=True",
            pulse_rule="every finite-cross-correlation pulse with positive stored linear SNR; no old imaging coherence cut or pulse subsampling",
            phase_convention="angle(z_a*conj(z_b)); raw, no receiver phase correction applied",
            calibration_application="corrected_phase=raw_phase+phase_b-phase_a",
            processing_backend="Rust phase extraction; mpi4py scheduling and h5py serialization",
            mpi_size=COMM.size,mpi_rank=COMM.rank,frequency_hz=53.5e6,ipp_s=IPP,
            source_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip())
        string=h5py.string_dtype("utf-8")
        h.create_dataset("read_errors",data=errors,dtype=string)
        h.create_dataset("event_name",data=[e["name"] for e in events],dtype=string)
        h.create_dataset("source_event_path",data=[e["source_path"] for e in events],dtype=string)
        h["source_mtime_ns"]=np.array([e["source_mtime_ns"] for e in events],dtype=np.int64)
        h["event_epoch_unix_s"]=np.array([e["t0"] for e in events],dtype=np.float64)
        h["event_train"]=np.array([e["train"] for e in events],dtype=bool)
        offsets=np.r_[0,np.cumsum([len(e["t"]) for e in events])]
        h["event_pulse_offset"]=offsets
        h["event_accepted"]=np.ones(len(events),dtype=bool)
        h["reference_receiver_phase_rad"]=np.deg2rad(PHASE_DEG)
        if events:
            if any(not np.array_equal(e["pairs"],events[0]["pairs"]) or not np.allclose(e["xy"],events[0]["xy"]) for e in events):
                raise ValueError("cannot flatten changing antenna geometry into one sidecar")
            h["pairs"]=events[0]["pairs"]
            h["antenna_xy_m"]=events[0]["xy"]
            raw=np.concatenate([e["raw_z"] for e in events])
            phase,valid=cross_phases(raw)
            data=dict(raw_cross_correlation=raw.astype(np.complex64),cross_phase_rad=phase.astype(np.float32),
                baseline_valid=valid,event_index=np.repeat(np.arange(len(events)),np.diff(offsets)),
                relative_time_s=np.concatenate([e["t"] for e in events]),
                pulse_index=np.concatenate([e["pulse_index"] for e in events]),
                source_row_index=np.concatenate([e["source_row_index"] for e in events]),
                snr_linear=np.concatenate([e["snr"] for e in events]),
                range_m=np.concatenate([e["r"] for e in events]),
                old_imaging_retained=np.concatenate([e["original_gidx"] for e in events]),
                original_trajectory_retained=np.concatenate([e["fit_mask"] for e in events]),
                raw_cross_correlation_background=np.concatenate([e["raw_background"] for e in events]),
                raw_cross_correlation_std=np.concatenate([e["raw_std"] for e in events]),
                doppler_phase_rad=np.concatenate([e["doppler_phase"] for e in events]))
            for name,value in data.items():
                h.create_dataset(name,data=value,compression="gzip",shuffle=True)
            h["cross_phase_rad"].attrs["units"]="rad"
            h["snr_linear"].attrs["meaning"]="stored per-pulse matched-filter SNR in linear units; not dB, no event normalisation"
            h["relative_time_s"].attrs["epoch"]="event_epoch_unix_s[event_index]"
            h.attrs["accepted_events"]=len(events)
            h.attrs["valid_pulses"]=len(raw)
    temporary.replace(destination)
    print(json.dumps(dict(stage="sidecar",rank=COMM.rank,day=day,mode=mode,events=len(events),
        pulses=sum(len(e["t"]) for e in events),file=str(destination))),flush=True)


def run_day(job, args):
    mode, day, folder, names = job
    output = args.output/f"{mode}_{day}.h5"
    if output.exists() and not args.overwrite:
        return
    events, errors = read_events(folder,names,0)
    write_sidecar(job,events,errors,args)
    if len(events) < 30:
        raise ValueError(f"{day}: only {len(events)} usable accepted events")
    if any(not np.array_equal(e["pairs"],events[0]["pairs"]) or not np.allclose(e["xy"],events[0]["xy"]) for e in events):
        raise ValueError("geometry/pair ordering changes within one day")
    ant = calibrate(events,np.arange(3,24),list(range(1,8)),3,args.iterations)
    hexa = calibrate(events,np.arange(3),[9,10,15],9,args.iterations,radius=0.305)
    temporary = output.with_suffix(".partial.h5")
    with h5py.File(temporary,"w") as h:
        h.attrs.update(schema="maarsy-phase-study-v1", date=day, mode=mode,
            source_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
            calibration_gauge="training SNR-weighted all-pulse median direction is zenith",
            event_selection="kep_collect membership AND do_orbit=True; fixed before recalibration",
            direction_convention="native l=east,m=north; physical ENU=(-l,-m,+n)*range (legacy convention)",
            caution="centering is assumed; coherence cannot identify a phase gradient; no production catalogue changed",
            mpi_size=COMM.size, pulse_selection="all finite cross-correlations with positive SNR; no resampling or new coherence cut",iterations=args.iterations,
            histogram_weight="linear per-pulse matched-filter SNR, not dB",
            atmosphere_coordinates=args.atmosphere_coordinates)
        string = h5py.string_dtype("utf-8")
        h.create_dataset("event_name",data=[e["name"] for e in events],dtype=string)
        h.create_dataset("read_errors",data=errors,dtype=string)
        for k in ["t0","train","original_state"]:
            h[k] = np.array([e[k] for e in events])
        for k in ["t","r","snr","original_gidx"]:
            h.create_dataset(k,data=np.concatenate([e[k] for e in events]),compression="gzip")
        h["event_index"] = ant["eid"]
        h["peak_index"] = ant["peaks"]
        h["pairs"] = events[0]["pairs"]
        h["antenna_xy_m"] = events[0]["xy"]
        h["baseline_phase_deg"] = PHASE_DEG
        for key,res in [("anemone",ant),("hexagon",hexa)]:
            group = h.create_group(key)
            for k in ["before","after","phase","history"]:
                group.create_dataset(k,data=res[k],compression="gzip" if res[k].ndim>1 else None)
        h["height_coefficients"] = args.height_coeff
        for label in ["before","after"]:
            fits=h.create_group(f"native_drag_{label}")
            for i,e in enumerate(events):
                event_group=fits.create_group(str(i))
                try:
                    directions=ant[label][ant["eid"] == i,:2]
                    fit=fit_pulses(e,directions,args.height_coeff,args.max_starts,args.atmosphere_coordinates)
                    write_fit(event_group,fit)
                except Exception as ex:
                    event_group.attrs["error"] = f"{type(ex).__name__}: {ex}"
        # Same pulse masks and same native diagnostic trajectory in both cases.
        for label, directions in [("before",ant["before"]),("after",ant["after"])]:
            states = np.full((len(events),6),np.nan)
            rms = np.full((len(events),3),np.nan)
            for i,e in enumerate(events):
                mask = ant["eid"] == i
                lm = directions[mask,:2]
                p = np.column_stack([-lm[:,0],-lm[:,1],np.sqrt(np.maximum(0.,1.-np.sum(lm**2,axis=1)))])*e["r"][:,None]
                if np.all(np.isfinite(p)):
                    state = line_fit(e["t"],p,np.ones(len(p)))
                    states[i] = state
                    rms[i] = np.sqrt(np.mean((p-state[:3]-e["t"][:,None]*state[3:])**2,axis=0))
            h[f"diagnostic_line_state_{label}"] = states
            h[f"diagnostic_line_rms_{label}"] = rms
    temporary.replace(output)
    print(json.dumps(dict(rank=COMM.rank, day=day,mode=mode,accepted=len(events),read_errors=len(errors),
        heldout=int((~ant["train"]).sum()),file=str(output))),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("/mnt/data/juha/maarsy"))
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--months",nargs="*")
    parser.add_argument("--iterations",type=int,default=5)
    parser.add_argument("--height-model",type=Path,required=True)
    parser.add_argument("--max-starts",type=int,default=9)
    parser.add_argument("--atmosphere-coordinates",choices=["site","reference"],default="site")
    parser.add_argument("--overwrite",action="store_true")
    parser.add_argument("--sidecars-only",action="store_true")
    args = parser.parse_args()
    with h5py.File(args.height_model,"r") as h:
        args.height_coeff = h["xhat"][()]
    args.output.mkdir(parents=True,exist_ok=True)
    jobs = COMM.bcast(inventory(args.root,args.months) if COMM.rank == 0 else None,root=0)
    if COMM.rank == 0:
        with h5py.File(args.output/"manifest.h5","w") as h:
            h.attrs.update(mpi_size=COMM.size,selection="calendar-nearest day to 15 with >=100 catalogue events, otherwise nearest available")
            h.create_dataset("day",data=[j[1] for j in jobs],dtype=h5py.string_dtype())
            h.create_dataset("mode",data=[j[0] for j in jobs],dtype=h5py.string_dtype())
            h["catalogue_events"] = [len(j[3]) for j in jobs]
        print(f"{len(jobs)} independent daily jobs on {COMM.size} MPI ranks",flush=True)
    failed = 0
    for job in jobs[COMM.rank::COMM.size]:
        try:
            if args.sidecars_only:
                events,errors=read_events(job[2],job[3],0)
                write_sidecar(job,events,errors,args)
            else:
                # Also create sidecars for days whose fit product already exists.
                output=args.output/f"{job[0]}_{job[1]}.h5"
                sidecar=args.output/"sidecars"/f"{job[0]}_{job[1]}_cross_phases.h5"
                if output.exists() and not sidecar.exists():
                    events,errors=read_events(job[2],job[3],0)
                    write_sidecar(job,events,errors,args)
                run_day(job,args)
        except Exception:
            failed += 1
            message = traceback.format_exc()
            (args.output/f"{job[0]}_{job[1]}.error.txt").write_text(message)
            print(message,flush=True)
    failures = COMM.reduce(failed,root=0)
    if COMM.rank == 0:
        print(f"Daily jobs finished; failures={failures}",flush=True)


if __name__ == "__main__":
    main()
