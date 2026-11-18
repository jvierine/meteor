"""MPI native MAARSY imaging and drag refits; Python handles file/atmosphere I/O.

Writes complete new event HDF5 files. Never modifies the source catalogue.
"""
import argparse
from pathlib import Path
import shutil
import traceback
import h5py
import numpy as np
from mpi4py import MPI
from phase_calibration_study import inventory,read_events,K
from rust.native import image
from rust.fitting import fit_pulses,write_fit


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("/mnt/data/juha/maarsy"))
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--height-model",type=Path,required=True)
    p.add_argument("--months",nargs="*")
    p.add_argument("--full-months",action="store_true")
    p.add_argument("--calibration-dir",type=Path)
    p.add_argument("--max-starts",type=int,default=9)
    p.add_argument("--atmosphere-coordinates",choices=["site","reference"],default="site")
    p.add_argument("--overwrite",action="store_true")
    args=p.parse_args();comm=MPI.COMM_WORLD
    with h5py.File(args.height_model) as h:coeff=h["xhat"][()]
    jobs=[]
    if comm.rank==0:
        if args.full_months:
            for catalogue in sorted(args.root.glob("20??/??/kep_collect.h5")):
                ym=catalogue.parent.parent.name+catalogue.parent.name
                if args.months and ym not in args.months:continue
                with h5py.File(catalogue) as h:
                    names=[Path(f.decode() if isinstance(f,bytes) else str(f)).name for f in h["fn"][()]]
                jobs.extend((str(catalogue.parent),name) for name in names)
        else:
            jobs=sorted(set((folder,name) for _,_,folder,names in inventory(args.root,args.months) for name in names))
        print(f"Native imaging/drag fits: {len(jobs)} accepted catalogue entries, {comm.size} MPI ranks",flush=True)
    jobs=comm.bcast(jobs,root=0)
    count,fail=0,0
    for folder,name in jobs[comm.rank::comm.size]:
        relative=Path(folder).relative_to(args.root)/name
        output=args.output/relative
        if output.exists() and not args.overwrite:continue
        try:
            events,errors=read_events(folder,[name],0)
            if not events:raise ValueError(str(errors) or "event no longer accepted or lacks usable data")
            e=events[0];pairs=e["pairs"][3:24];xy=e["xy"]
            z=e["z"][:,3:24]
            if args.calibration_dir:
                choices=[args.calibration_dir/f"geminids_{name[:8]}.h5"]
                choices+=sorted(args.calibration_dir.glob(f"monthly_{name[:6]}*.h5"))
                cf=next((f for f in choices if f.exists()),None)
                if cf is None:raise ValueError("no phase calibration for this month/day")
                with h5py.File(cf) as h:phase=h["anemone/phase"][()]
                z=z*np.exp(1j*(phase[pairs[:,1]]-phase[pairs[:,0]]))
            directions=image(z,K*(xy[pairs[:,1]]-xy[pairs[:,0]]))
            result=fit_pulses(e,directions[:,:2],coeff,args.max_starts,args.atmosphere_coordinates)
            output.parent.mkdir(parents=True,exist_ok=True)
            temporary=output.with_suffix(".partial.h5")
            shutil.copy2(Path(folder)/name,temporary)
            with h5py.File(temporary,"a") as h:
                if "native_fit" in h:del h["native_fit"]
                write_fit(h.create_group("native_fit"),result)
                for key,data in [("msis_xhat",result["xhat"]),("msis_cov",result["cov"]),("msis_resid_std",result["resid_std"])]:
                    if key in h:del h[key]
                    h[key]=data
                    h[key].attrs["fit_backend"]="maarsy-native-v1"
                h.attrs["source_event"]=str(Path(folder)/name)
                h.attrs["atmosphere_coordinates"]=args.atmosphere_coordinates
                h.attrs["native_fit_converged"]=result["converged"]
                h.attrs["native_covariance_valid"]=result["covariance_valid"]
                h.attrs["retained_measurement_mask"]="original MSIS fit times, fixed before recalibration"
                # Do not leave old position products alongside new trajectory parameters.
                selected=result["pulse_mask"]
                times=e["t"][selected]
                for key,data in [("msis_timevec",times),("msis_pos_e",result["predicted"][:,0]),
                                 ("msis_pos_n",result["predicted"][:,1]),("msis_pos_u",result["predicted"][:,2])]:
                    if key in h:del h[key]
                    h[key]=data
                if "native_pulse_positions" in h:del h["native_pulse_positions"]
                group=h.create_group("native_pulse_positions")
                group["time_s"]=e["t"];group["l_m_coherence"]=directions;group["snr_linear"]=e["snr"]
                # Old orbital/RCS products are stale after changing a trajectory.
                for key in list(h):
                    if key.startswith(("above_atmos_","kepler","msis_rcs")) or key in ["slat","slon","sun_lon","kep_t0","e_resid","n_resid","u_resid","a_resid"]:
                        del h[key]
                h.attrs["derived_products_pending"]="orbit and RCS require regeneration from native fit"
            temporary.replace(output)
            count+=1
            if count%25==0:print(f"rank={comm.rank} fitted={count} failed={fail}",flush=True)
        except Exception:
            fail+=1
            output.parent.mkdir(parents=True,exist_ok=True)
            output.with_suffix(".error.txt").write_text(traceback.format_exc())
    counts=comm.reduce(np.array([count,fail]),root=0)
    if comm.rank==0:print(f"Native refits complete: fitted={counts[0]} failed={counts[1]}",flush=True)


if __name__=="__main__":main()
