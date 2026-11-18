"""Native production drag fitting, with Python used only for atmosphere/I/O setup."""
from pathlib import Path
import h5py
import numpy as np
from pymsis import msis
from .native import DragFitter, line_fit

LATITUDE = 69.29836217360676
LONGITUDE = 16.04139069818655


def fit_pulses(event, lm, height_coeff, max_starts=9, atmosphere_coordinates="site"):
    """Fit the frozen original trajectory pulse mask; retain the full event epoch."""
    mask = event["fit_mask"]
    if np.count_nonzero(mask) < 5:
        raise ValueError("fewer than five original trajectory measurements available")
    t, ranges, lm = event["t"][mask], event["r"][mask], lm[mask]
    xyz = np.column_stack([-lm[:,0],-lm[:,1],np.sqrt(1-np.sum(lm**2,axis=1))])*ranges[:,None]
    phase = event["doppler_phase"][mask]
    snr = event["snr"][mask]
    date = np.datetime64(int(round(event["t0"]*1e6)),"us")
    heights = np.linspace(10,200,200)
    # The legacy reference passes latitude in the longitude argument. Make the
    # compatibility choice explicit; never silently mix atmosphere conventions.
    lon,lat = (LONGITUDE,LATITUDE) if atmosphere_coordinates == "site" else (LATITUDE,LONGITUDE)
    rho = msis.run([date],lon,lat,heights,geomagnetic_activity=1)[0,0,0,:,0]
    fitter = DragFitter(height_coeff,heights*1000,rho,range_gate=event["range_gate"],
                        minimum_range=event["minimum_range"],snr_roughness=event["range_gate"]>290)
    original = event["original_parameters"]
    guess = line_fit(t,xyz,np.ones(len(t)))
    starts = [original.copy(),np.r_[guess,.1]]
    for scale in [.6,.8,1.2,1.5]:
        starts.append(np.r_[guess[:3],guess[3:]*scale,.1])
    for direction in np.eye(3):
        starts.append(np.r_[guess[:3],guess[3:]+direction*15000,.1])
        starts.append(np.r_[guess[:3],guess[3:]-direction*15000,.1])
    starts = [s for s in starts if np.all(np.isfinite(s))]
    result = fitter.fit(t,xyz,phase,snr,starts[:max_starts])
    result["pulse_mask"] = mask
    result["atmosphere_heights_m"] = heights*1000
    result["atmosphere_density_kg_m3"] = rho
    return result


def write_fit(group,result):
    for key,value in result.items():
        group.create_dataset(key,data=value)
    group.attrs.update(model="MSIS drag: k=0.75*rho_a/(rho_m*r)",
        backend="Rust propagation/objective, NLopt bounded Nelder-Mead, native finite-difference covariance",
        parameter_order="east,north,up,v_east,v_north,v_up,rho_m_radius",
        uncertainty="reference residual-scaled conditional local covariance; not total calibration uncertainty")
