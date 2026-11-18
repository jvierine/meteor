"""Summarise all-pulse SNR-weighted calibration results; export HDF5 and plot JSON.

JSON is a transient Rustplotlib plotting specification, not the scientific data
product. All numerical results and event membership are retained in HDF5.
"""
import argparse
from pathlib import Path
import json
import h5py
import numpy as np
from scipy.optimize import least_squares


def radiants(states, epochs):
    """Incoming Earth two-body asymptote in GCRS and mean ecliptic J2000."""
    from astropy import units as u
    from astropy.coordinates import (EarthLocation,CartesianRepresentation,CartesianDifferential,
        ITRS,GCRS,SkyCoord,GeocentricMeanEcliptic,get_sun)
    from astropy.time import Time
    from astropy.utils import iers
    iers.conf.auto_download=False
    lat,lon=np.deg2rad([69.29836217360676,16.04139069818655])
    rotation=np.array([[-np.sin(lon),-np.sin(lat)*np.cos(lon),np.cos(lat)*np.cos(lon)],
                       [np.cos(lon),-np.sin(lat)*np.sin(lon),np.cos(lat)*np.sin(lon)],
                       [0,np.cos(lat),np.sin(lat)]])
    origin=np.array([q.to_value(u.m) for q in EarthLocation.from_geodetic(np.rad2deg(lon),np.rad2deg(lat),1*u.m).geocentric])
    r=origin+states[:,:3]@rotation.T;v=states[:,3:6]@rotation.T
    time=Time(epochs,format="unix")
    rep=CartesianRepresentation(r.T*u.m,differentials=CartesianDifferential(v.T*u.m/u.s))
    state=ITRS(rep,obstime=time).transform_to(GCRS(obstime=time)).cartesian
    r=state.xyz.to_value(u.m).T;v=state.differentials["s"].d_xyz.to_value(u.m/u.s).T
    mu=3.986004418e14
    radius=np.linalg.norm(r,axis=1)
    angular=np.cross(r,v);h=np.linalg.norm(angular,axis=1)
    ecc=np.cross(v,angular)/mu-r/radius[:,None]
    e=np.linalg.norm(ecc,axis=1)
    p=ecc/e[:,None];q=np.cross(angular/h[:,None],p)
    nu=-np.arccos(np.clip(-1/e,-1,1))
    velocity=-np.sin(nu)[:,None]*p+(e+np.cos(nu))[:,None]*q
    radiant=-velocity/np.linalg.norm(velocity,axis=1)[:,None]
    ra=np.mod(np.rad2deg(np.arctan2(radiant[:,1],radiant[:,0])),360)
    dec=np.rad2deg(np.arcsin(radiant[:,2]))
    speed=np.sqrt(np.maximum(0,np.sum(v*v,axis=1)-2*mu/radius))
    sky=SkyCoord(ra=ra*u.deg,dec=dec*u.deg,frame=GCRS(obstime=time))
    frame=GeocentricMeanEcliptic(equinox=Time("J2000"),obstime=time)
    ecliptic=sky.transform_to(frame)
    sun=get_sun(time).transform_to(frame).lon.deg
    longitude=(ecliptic.lon.deg-sun+180)%360-180
    result=np.column_stack([ra,dec,speed,longitude,ecliptic.lat.deg,sun])
    result[e<=1]=np.nan
    return result


def harmonic(epochs,solar,values,years,bootstrap=200):
    hour=(epochs/3600+16.04139069818655/15)%24
    season=solar-np.median(solar)
    year_values=np.unique(years)
    intercept=np.column_stack([years==year for year in year_values]).astype(float)
    design=np.column_stack([intercept,season,np.cos(2*np.pi*hour/24),np.sin(2*np.pi*hour/24)])
    initial=np.linalg.lstsq(design,values,rcond=None)[0]
    fit=least_squares(lambda q:design@q-values,initial,loss="soft_l1",f_scale=.3,max_nfev=1000)
    residual=values-design[:,:-2]@fit.x[:-2]
    rng=np.random.default_rng(20261118)
    draws=[]
    for _ in range(bootstrap):
        sample=np.concatenate([rng.choice(np.flatnonzero(years==year),size=np.sum(years==year),replace=True) for year in year_values])
        q=least_squares(lambda q:design[sample]@q-values[sample],fit.x,loss="soft_l1",f_scale=.3,max_nfev=200).x
        draws.append(np.hypot(q[-2],q[-1]))
    binned=[]
    for h in range(24):
        x=residual[(hour>=h)&(hour<h+1)]
        if len(x)<5:continue
        means=np.median(rng.choice(x,size=(200,len(x)),replace=True),axis=1)
        binned.append([h+.5,float(np.median(x)),*np.quantile(means,[.025,.975]),len(x)])
    return dict(amplitude=float(np.hypot(*fit.x[-2:])),interval=np.quantile(draws,[.025,.975]).tolist(),
                coefficients=fit.x.tolist(),bins=binned,n=len(values),hours=hour,residual=residual)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("input",type=Path);p.add_argument("--output",type=Path,required=True)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    files=sorted([*args.input.glob("monthly_*.h5"),*args.input.glob("geminids_*.h5")])
    files=[f for f in files if ".partial." not in f.name]
    plot=dict(months=[],geminids={});gems=[]
    bins=np.linspace(-6.1,6.1,62)
    with h5py.File(args.output/"summary.h5","w") as out:
        out.attrs.update(definition="all detected finite-cross-correlation pulses of fixed accepted events; histogram weighted by linear per-pulse SNR",
                         complete_daily_products=len(files),radiant_model="native MSIS drag; Earth two-body incoming asymptote, GCRS to mean ecliptic J2000")
        for file in files:
            with h5py.File(file) as h:
                if "histogram_weight" not in h.attrs:raise ValueError("refusing sampled pilot result")
                day=str(h.attrs["date"]);mode=str(h.attrs["mode"])
                old=h["anemone/before"][()];new=h["anemone/after"][()]
                snr=h["snr"][()].astype(float);eid=h["event_index"][()];train=h["train"][()].astype(bool)
                w=snr/snr.sum();test=~train[eid]
                degrees=[np.rad2deg(np.arcsin(np.clip(-a[:,:2],-1,1))) for a in [old,new]]
                hist=[np.histogram2d(a[:,0],a[:,1],bins=[bins,bins],weights=w)[0].T for a in degrees]
                phase=h["anemone/phase"][()]+h["hexagon/phase"][()]
                row=dict(day=day,events=len(train),pulses=len(snr),hist_before=hist[0].ravel().tolist(),hist_after=hist[1].ravel().tolist(),
                         edges=bins.tolist(),phase_deg=np.rad2deg(phase).tolist(),heldout_events=int(np.sum(~train)),
                         coherence=[float(np.average(a[test,2],weights=snr[test])) for a in [old,new]],
                         centroid=[np.average(a[test],axis=0,weights=snr[test]).tolist() for a in degrees])
                group=out.create_group(file.stem)
                for key,data in row.items():
                    if key=="day":group.attrs[key]=data
                    else:group[key]=data
                group["event_name"]=h["event_name"][()]
                if mode=="monthly":plot["months"].append(row)
                if mode!="geminids":continue
                states=[];mask=np.ones(len(train),bool)
                for label in ["before","after"]:
                    arr=np.full((len(train),6),np.nan)
                    for i in range(len(train)):
                        f=h[f"native_drag_{label}/{i}"]
                        if "xhat" in f and bool(f["converged"][()]):arr[i]=f["xhat"][()][:6]
                    mask &= np.all(np.isfinite(arr),axis=1)
                    states.append(arr)
                # Validation is event-held-out; calibrations never use these meteors.
                mask &= ~train
                indices=np.flatnonzero(mask)
                if len(indices)<1:continue
                epochs=h["t0"][()][indices]
                reference=radiants(h["original_state"][()][indices],epochs)
                ra,dec=np.deg2rad(reference[:,0]),np.deg2rad(reference[:,1])
                separation=np.rad2deg(np.arccos(np.clip(np.sin(dec)*np.sin(np.deg2rad(32.5))+np.cos(dec)*np.cos(np.deg2rad(32.5))*np.cos(ra-np.deg2rad(113.2)),-1,1)))
                members=(separation<10)&(reference[:,2]>28000)&(reference[:,2]<42000)
                before=radiants(states[0][indices],epochs);after=radiants(states[1][indices],epochs)
                members &= np.all(np.isfinite(before),axis=1)&np.all(np.isfinite(after),axis=1)
                group["heldout_valid_fit_indices"]=indices
                group["geminid_member"]=members
                group["radiant_before"]=before;group["radiant_after"]=after;group["reference_radiant"]=reference
                gems.append((epochs[members],before[members],after[members],np.repeat(int(day[:4]),members.sum())))
        if gems:
            epochs=np.concatenate([g[0] for g in gems]);before=np.concatenate([g[1] for g in gems]);after=np.concatenate([g[2] for g in gems]);years=np.concatenate([g[3] for g in gems])
            for j,label in [(3,"longitude"),(4,"latitude")]:
                plot["geminids"][label]={}
                for name,radiant in [("before",before),("after",after)]:
                    result=harmonic(epochs,radiant[:,5],radiant[:,j],years)
                    group=out.create_group(f"geminid_harmonics/{label}/{name}")
                    for key,value in result.items():group[key]=value
                    plot["geminids"][label][name]={k:v for k,v in result.items() if k not in ["hours","residual"]}
    (args.output/"plot_spec.json").write_text(json.dumps(plot,allow_nan=False))
    print(f"Summarised {len(files)} complete days; monthly distributions={len(plot['months'])}")
    for axis,res in plot["geminids"].items():
        print(axis,{k:(v["amplitude"],v["interval"],v["n"]) for k,v in res.items()})


if __name__=="__main__":main()
