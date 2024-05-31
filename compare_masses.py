
import maarsy_config as mc
import numpy as n
import matplotlib.pyplot as plt
import h5py
from cartopy import crs as ccrs, feature as cfeature
import astropy.coordinates as ac
from astropy.time import Time
import sys
import metecho
import mass_estimation as me
import re

#plt.style.use('dark_background')

h_rcs=h5py.File("tarnecki/maarsy_perseids_fdtd_masses.h5","r")
print(h_rcs.keys())


h=h5py.File("perseids_2023/combined_full.h5","a")
print(h.keys())
acc=h["acc"][()]
vel=h["vels"][()]
hgt=h["hgts"][()]
fids=h["file_ids"][()]

for fi,et in enumerate(fids):
    et=et.decode('utf-8')
    et2=re.search(".*/(2.*event.ud3)",et).group(1)
    fids[fi]=et2

rcs_mass=n.zeros(len(vel))
rcs_mass_error=n.zeros(len(vel))
rcs_mass[:]=n.nan
rcs_mass_error[:]=n.nan

print("copy rcs mass")
rcs_mass_in=n.copy(h_rcs["mass"][()][0,:])
rcs_err_in=n.copy(h_rcs["mass_error"][()][0,:])
print("copy rcs mass done")

for ei,et in enumerate(h_rcs["event_tag"][()]):
    et=et.decode("utf-8")
    match_idx=n.where(et == fids)[0]
    print(match_idx)
    rcs_mass[match_idx]=rcs_mass_in[ei]*1e-6
    rcs_mass_error[match_idx]=rcs_err_in[ei]*1e-6

dynamic_mass=me.mass_estimate(vel,n.abs(acc),hgt)
dynamic_radius=me.radius_estimate(vel,n.abs(acc),hgt)

if "dynamic_mass" in h.keys():
    del(h["dynamic_mass"])
h["dynamic_mass"]=dynamic_mass

    
#gidx=n.where( n.isnan(rcs_mass) != True)[0]
#dynamic_mass=dynamic_mass[gidx]
#rcs_mass=rcs_mass[gidx]

if "rcs_mass" in h.keys():
    del(h["rcs_mass"])
h["rcs_mass"]=rcs_mass
if "rcs_mass_error" in h.keys():
    del(h["rcs_mass_error"])
h["rcs_mass_error"]=rcs_mass_error


vel_err_std=h["vel_error_std"][()]
acc_err_std=h["acc_error_std"][()]
if False:
    plt.hist(vel_err_std,bins=n.linspace(0,10e3,num=100))
    plt.show()
    plt.hist(acc_err_std,bins=n.linspace(0,10e3,num=100))
    plt.show()
    
gidx=n.where( (vel_err_std < 2000) & (acc_err_std < 2000) & (acc_err_std > 100) )[0]


bins=n.linspace(-14,0,num=100)
rcs_mass_hc,rcs_mass_hx=n.histogram(n.log10(rcs_mass),bins=bins,density=True)
dyn_mass_hc,dyn_mass_hx=n.histogram(n.log10(dynamic_mass),bins=bins,density=True)


rcs_mass_hc1,rcs_mass_hx1=n.histogram(n.log10(rcs_mass[gidx]),bins=bins,density=True)
dyn_mass_hc1,dyn_mass_hx1=n.histogram(n.log10(dynamic_mass[gidx]),bins=bins,density=True)


plt.plot(0.5*(rcs_mass_hx[0:-1]+rcs_mass_hx[1::]),rcs_mass_hc,label="RCS mass")
plt.plot(0.5*(dyn_mass_hx[0:-1]+dyn_mass_hx[1::]),dyn_mass_hc,label="Dynamic mass")

plt.plot(0.5*(rcs_mass_hx1[0:-1]+rcs_mass_hx1[1::]),rcs_mass_hc1,label="RCS mass (low error)")
plt.plot(0.5*(dyn_mass_hx1[0:-1]+dyn_mass_hx1[1::]),dyn_mass_hc1,label="Dynamic mass (low error)")


plt.xlabel("Mass (log10 kg)")
plt.ylabel("Density")
plt.legend()
plt.show()

rcs_mass_0=n.nanmedian(rcs_mass)
dynamic_mass_0=n.nanmedian(dynamic_mass)
corr=n.nanmedian((dynamic_mass-dynamic_mass_0)/(rcs_mass-rcs_mass_0))


plt.loglog(rcs_mass,dynamic_mass,".",alpha=0.2)
plt.loglog(rcs_mass[gidx],dynamic_mass[gidx],".",alpha=0.4)
plt.loglog(10**bins,corr*(10**bins))
plt.title("Correlation coefficient %1.2f (mean masses %1.2g,%1.2g)"%(corr,rcs_mass_0,dynamic_mass_0))
plt.xlabel("RCS mass (kg)")
plt.ylabel("Dynamic mass (kg)")
plt.show()


h.close()
