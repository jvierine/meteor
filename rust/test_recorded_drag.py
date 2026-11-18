"""Parity against the actual Python model methods on a recorded event."""
import ast
from pathlib import Path
from types import SimpleNamespace
import argparse
import json
import time
import h5py
import numpy as np
import scipy.constants as constants
from scipy import interpolate
from native import DragFitter


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("event",type=Path)
    parser.add_argument("--height-model",type=Path,required=True)
    parser.add_argument("--source",type=Path,default=Path(__file__).resolve().parents[1]/"msis_trajectory.py")
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    from pymsis import msis
    with h5py.File(args.event) as h:
        x=h["msis_xhat"][()];t=h["msis_timevec"][()];t0=float(h["t0"][()])
        # Freeze the existing reference fit's measurement times.
        g=h["gidx"][()].astype(int);all_t=h["t_idx"][()][g]*.001
        idx=np.array([np.argmin(np.abs(all_t-ti)) for ti in t])
        assert np.max(np.abs(all_t[idx]-t))<1e-9
        xyz=np.column_stack([-h["pos_n"][()][idx],-h["pos_e"][()][idx],h["pos_u"][()][idx]])
        phase=np.angle(h["zpp"][()][0,g[idx]]);snr=h["snr"][()][g[idx]]
        rvec=h["rvec"][()]
    with h5py.File(args.height_model) as h:a=h["xhat"][()]
    heights=np.linspace(10,200,200)
    # Compatibility check deliberately reproduces the reference coordinate order.
    rho=msis.run([np.datetime64(int(t0*1e6),"us")],69.29836217360676,16.04139069818655,
                 heights,geomagnetic_activity=1)[0,0,0,:,0]
    fitter=DragFitter(a,heights*1000,rho,range_gate=rvec[1]-rvec[0],minimum_range=rvec[0],snr_roughness=rvec[1]-rvec[0]>290)
    def height(p):
        xx,yy,zz=(p-np.array([0,0,95000]))/1000
        return 1000*(a@np.array([1,xx,yy,zz,xx*xx,yy*yy,zz*zz,xx*yy,xx*zz,yy*zz]))
    model=SimpleNamespace(enu2h=height,rho_a=lambda h:np.interp(np.clip(h,0,200000),heights*1000,rho))
    tree=ast.parse(args.source.read_text())
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=="msis_trajectory")
    namespace=dict(n=np,interp=interpolate,c=constants,mc=SimpleNamespace(ipp=.001,lam=299792458./53.5e6))
    # Execute unmodified model method ASTs without CLI parsing or side effects.
    for name in ["forward_model","forward_model_maarsy"]:
        node=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name==name)
        exec(compile(ast.Module(body=[node],type_ignores=[]),str(args.source),"exec"),namespace)
        setattr(model,name,namespace[name].__get__(model))
    expected=model.forward_model_maarsy(x[:3],x[3:6],x[6],t)
    expected=np.column_stack([expected["pos_e"],expected["pos_n"],expected["pos_u"],np.angle(expected["zpp"][0])])
    native=fitter.forward(x,t)
    delta=native-expected;delta[:,3]=np.angle(np.exp(1j*delta[:,3]))
    assert np.max(abs(delta[:,:3]))<1e-5,np.max(abs(delta[:,:3]))
    # Python reference rounds its complex phase to complex64.
    assert np.max(abs(delta[:,3]))<3e-7,np.max(abs(delta[:,3]))
    before=time.perf_counter()
    fit=fitter.fit(t,xyz,phase,snr,[x,np.r_[x[:6],.1]],maxeval=10000)
    elapsed=time.perf_counter()-before
    w=np.minimum(snr,100)
    old_cost=np.sum(w[:,None]*(native[:,:3]-xyz)**2*[1,1,16])+np.sum(1e6*w*np.angle(np.exp(1j*(phase-native[:,3])))**2)
    if fitter.config[4]>.5:
        gate=(np.linalg.norm(native[:,:3],axis=1)-rvec[0])/fitter.config[2]
        frac=np.minimum(np.ceil(gate)-gate,gate-np.floor(gate))
        old_cost+=1e6*np.sum(np.abs(np.diff(10*np.log10(snr/(1-frac)**2))))
    assert fit["cost"]<=old_cost*1.001,(fit["cost"],old_cost)
    result=dict(event=args.event.name,max_position_difference_m=float(np.max(abs(delta[:,:3]))),
        max_phase_difference_rad=float(np.max(abs(delta[:,3]))),native_fit_seconds=elapsed,
        cost_before=float(old_cost),cost_after=fit["cost"],native_converged=fit["converged"],evaluations=fit["evaluations"])
    with h5py.File(args.output,"w") as h:
        for k,v in result.items():h.attrs[k]=v
        h["reference_parameters"]=x;h["native_parameters"]=fit["xhat"];h["model_difference"]=delta;h["native_covariance"]=fit["cov"]
    print(json.dumps(result,indent=2))


if __name__=="__main__":main()
