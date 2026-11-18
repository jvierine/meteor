"""Full native drag objective/fit parity, recovery and paired CPU timings."""
import argparse
import json
import time
import h5py
import numpy as np
from scipy.interpolate import interp1d
from scipy.optimize import minimize
from native import DragFitter


def reference_forward(fitter, x, t):
    dt, wavelength = fitter.config[:2]
    speed = np.linalg.norm(x[3:6])
    direction = x[3:6]/speed
    p = x[:3].copy()
    ps, ts = [], []
    now = 0.
    rhof = interp1d(fitter.heights, fitter.rho)
    while now <= np.max(t)+10*dt:
        ps.append(p.copy())
        ts.append(now)
        xx, yy, zz = (p-np.array([0.,0.,95000.]))/1000
        a = fitter.coeff
        h = 1000*(a@np.array([1,xx,yy,zz,xx**2,yy**2,zz**2,xx*yy,xx*zz,yy*zz]))
        k = .75*float(rhof(np.clip(h,0,200000)))/x[6]
        speed = 1/(1/speed+k*dt)
        distance = np.log(k*dt*speed+1)/k
        p += direction*distance
        now += dt
    pf = interp1d(ts,np.array(ps),axis=0)
    raw = pf(t)
    r = np.linalg.norm(raw,axis=1)
    shifted = pf(t+r/299792458.)
    rnext = np.linalg.norm(pf(t+dt),axis=1)
    phase = np.angle(np.exp(1j*4*np.pi*(rnext-r)/wavelength))
    return np.column_stack([shifted,phase])


def objective(fitter, x, t, xyz, phase, snr, forward):
    model = forward(fitter,x,t)
    w = np.minimum(snr,100)
    cost = np.sum(w[:,None]*(model[:,:3]-xyz)**2*[1,1,16])
    cost += np.sum(1e6*w*np.angle(np.exp(1j*(phase-model[:,3])))**2)
    if fitter.config[4] > .5:
        gate = (np.linalg.norm(model[:,:3],axis=1)-fitter.config[3])/fitter.config[2]
        frac = np.minimum(np.ceil(gate)-gate,gate-np.floor(gate))
        corrected_snr = snr/(1-frac)**2
        cost += 1e6*np.sum(np.abs(np.diff(10*np.log10(corrected_snr))))
    return float(cost)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output")
    args=parser.parse_args()
    rng=np.random.default_rng(20261118)
    heights=np.linspace(10000,200000,200)
    rho=1e-7*np.exp(-(heights-100000)/7000)
    coeff=np.array([95.001,0,0,1.,.000077,.000077,0,0,0,0])
    fitter=DragFitter(coeff,heights,rho)
    truth=np.array([1000.,-1200.,105000.,12000.,19000.,-33000.,.05])
    t=np.linspace(.02,.25,100)
    actual=fitter.forward(truth,t)
    ref=reference_forward(fitter,truth,t)
    np.testing.assert_allclose(actual[:,:3],ref[:,:3],atol=2e-6,rtol=0)
    np.testing.assert_allclose(np.angle(np.exp(1j*(actual[:,3]-ref[:,3]))),0,atol=2e-7)
    xyz=ref[:,:3]+rng.normal(size=(len(t),3))*[60,60,15]
    phase=ref[:,3]+rng.normal(size=len(t))*.015
    snr=rng.uniform(10,100,len(t))
    native_forward=lambda f,x,t:f.forward(x,t)
    parity=[]
    for roughness in [False,True]:
        fitter.config[4]=float(roughness)
        for _ in range(10):
            x=truth*np.r_[np.ones(6),rng.uniform(.8,1.2)]
            a=objective(fitter,x,t,xyz,phase,snr,reference_forward)
            b=objective(fitter,x,t,xyz,phase,snr,native_forward)
            np.testing.assert_allclose(a,b,rtol=2e-7)
            parity.append(abs(a-b)/a)
    fitter.config[4]=0.
    timings=[]
    # Paired repeats on the same observations, without file or atmosphere setup.
    for _ in range(3):
        pair=[]
        for fn in [reference_forward,native_forward]:
            start=time.perf_counter()
            for _ in range(30):objective(fitter,truth,t,xyz,phase,snr,fn)
            pair.append((time.perf_counter()-start)/30)
        timings.append(pair)
    start_x=truth+np.array([100,-100,30,300,-300,300,.03])
    started=time.perf_counter()
    fit=fitter.fit(t,xyz,phase,snr,[start_x],maxeval=12000)
    native_seconds=time.perf_counter()-started
    native_cost=objective(fitter,fit["xhat"],t,xyz,phase,snr,reference_forward)
    np.testing.assert_allclose(native_cost,fit["cost"],rtol=2e-7)
    bounds=[(-30000,30000),(-30000,30000),(50000,150000),(-700000,700000),(-700000,700000),(-1e6,1e6),(.0001,1)]
    started=time.perf_counter()
    ref_fit=minimize(lambda x:objective(fitter,x,t,xyz,phase,snr,reference_forward),start_x,
                     method="Nelder-Mead",bounds=bounds,options=dict(maxfev=12000))
    python_seconds=time.perf_counter()-started
    assert fit["cost"] < ref_fit.fun*1.01, (fit["cost"],ref_fit.fun)
    assert np.linalg.norm(fit["xhat"][3:6]-truth[3:6])<1000
    assert fit["covariance_valid"],fit
    # Independent Jacobian/covariance parity, including the reference phase wrap.
    x=fit["xhat"]
    base=reference_forward(fitter,x,t)
    steps=np.r_[np.repeat(50.,6),.1*x[6]+1e-4]
    jac=[]
    for j,step in enumerate(steps):
        dp=x.copy();dp[j]+=step
        diff=reference_forward(fitter,dp,t)-base
        diff[:,3]=np.angle(np.exp(1j*diff[:,3]))
        jac.append((diff/step/fit["resid_std"]).ravel())
    jac=np.array(jac).T
    covariance=np.linalg.inv(jac.T@jac)
    np.testing.assert_allclose(fit["cov"],covariance,rtol=2e-4,atol=1e-5)
    result=dict(max_objective_relative_difference=max(parity),native_fit_seconds=native_seconds,
                python_fit_seconds=python_seconds,native_cost=fit["cost"],python_cost=float(ref_fit.fun),
                native_evaluations=fit["evaluations"],native_converged=fit["converged"],
                objective_speedup=float(np.median(np.array(timings)[:,0]/np.array(timings)[:,1])),
                fit_speedup=python_seconds/native_seconds)
    if args.output:
        with h5py.File(args.output,"w") as h:
            for k,v in result.items():h.attrs[k]=v
            h["truth"]=truth;h["native_xhat"]=fit["xhat"];h["python_xhat"]=ref_fit.x
            h["covariance"]=fit["cov"];h["paired_objective_seconds"]=timings
    print(json.dumps(result,indent=2))
    print("PASS: forward/objective, SNR roughness, recovery, optimisation and covariance parity")


if __name__=="__main__":main()
