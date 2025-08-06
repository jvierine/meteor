import glob
import matplotlib.pyplot as plt
import h5py
import numpy as n


import maarsy_config as mc
import os

import radiant_est as rest
import kep2radiant as k2r
import scipy.interpolate as sint

#
# Collect level 3 data products (high level)
# to be used for population studies
#

fl=glob.glob("%s/2*.h5"%(mc.data_path))
fl.sort()

keps=[]
kep_std=[]
kep_t0s=[]

a_keps=[]
a_kep_std=[]
a_kep_t0s=[]

bcs=[]
vels=[]
rcss=[]
t0s=[]
path_lengths=[]
h0s=[]
fn=[]
slons=[]
slats=[]
sun_lons=[]

pose=[]
posn=[]
posu=[]

msis_xhat=[]
msis_std=[]

a_xhat=[]

# interpolated positions
rcs_interp=[]
e_interp=[]
n_interp=[]
u_interp=[]

# interpolate RCS with 64 points in time for each event
int_len=64
int_mint=[]
int_maxt=[]


zenith_angles=[]
#zenith_angles=[]


for fi in range(len(fl)):
    f=fl[fi]
    h=h5py.File(f,"r")
    kep_b="kepler" in h.keys()
    do_b=("do_orbit" in h.keys()) and (h["do_orbit"][()]==True)
    has_hill_epoch="kepler_epoch_unix" in h.keys()
    n_gidx=0
    n_pos=0
    
    if "gidx" in h.keys():
        n_gidx=len(h["gidx"][()])
    if "pos_e" in h.keys():
        n_pos=len(h["pos_e"][()])


    print("gidx %03d n_pos %03d kep %d orb %d he %d %s"%(n_gidx,n_pos,kep_b,do_b,has_hill_epoch,f))


    if "kepler" in h.keys() and "do_orbit" in h.keys() and "above_atmos_state" in h.keys():
 #       if h["do_orbit"][()] == False:
#            print("no orbit %s"%(f))
#            print(h.keys())
        if h["do_orbit"][()] == True:
#            print("collecting %s"%(f))
            
            kep=h["kepler"][()]
            xhat=h["msis_xhat"][()]            

            vhor=n.sqrt(xhat[3]**2.0 + xhat[4]**2.0)
            vz=xhat[5]
            za=180*n.arctan(n.abs(vz)/vhor)/n.pi
            
            vg=n.linalg.norm(xhat[3:6])/1e3
            
            C=h["msis_cov"][()]
            vel_std=n.linalg.norm(n.sqrt(n.diag(C)[3:6]))
#            print(vel_std)
            if vel_std < 3e3 and len(kep)==6:
                slat3,slon3=rest.get_radiant_enu(xhat[0:3],h["t0"][()],xhat[3:6]/n.linalg.norm(xhat[3:6]))
#
 #               slat,slon=rest.get_radiant_enu(xhat[0:3],h["t0"][()],xhat[3:6]/n.linalg.norm(xhat[3:6]))
                t0=h["t0"][()]
                kept0=t0
                if "kepler_epoch_unix" in h.keys():
                    kept0=h["kepler_epoch_unix"][()]
                
                slon,slat=k2r.get_radiant(kep,kept0)
                slon=180*slon/n.pi
                slat=180*slat/n.pi
                slon2,slat2=k2r.get_radiant(kep,t0)
                slon2=180*slon2/n.pi
                slat2=180*slat2/n.pi

                sun_lon=k2r.get_sun_lon(t0)
                slats.append(slat)
                slons.append(slon)
                sun_lons.append(sun_lon)

                # use sampled std if it exists.
                if "kepler_sample_std" in h.keys():
                    kep_std.append(h["kepler_sample_std"][()])
                elif "kepler_cov" in h.keys():
                    kep_std.append(n.sqrt(n.diag(h["kepler_cov"][()])))
                else:
                    kep_std.append(n.array([0,0,0,0,0,0]))


                msis_xhat.append(h["msis_xhat"][()])
                msis_std.append(n.sqrt(n.diag(h["msis_cov"][()])))
                
                a_xhat.append(h["above_atmos_state"][()])

                a_keps.append(h["above_atmos_kepler"][()])
                a_kep_std.append(n.sqrt(n.diag(h["above_atmos_kepler_cov"][()])))
                a_kep_t0s.append(n.sqrt(n.diag(h["above_atmos_kepler_epoch_unix"][()])))

                pos_e=h["msis_pos_e"][()]
                pos_n=h["msis_pos_n"][()]
                pos_u=h["msis_pos_u"][()]

                msis_timevec=h["msis_timevec"][()]
                rcs=h["msis_rcs"][()]

                rcsfun=sint.interp1d(msis_timevec,rcs)
                efun=sint.interp1d(msis_timevec,pos_e)
                nfun=sint.interp1d(msis_timevec,pos_n)
                ufun=sint.interp1d(msis_timevec,pos_u)

                min_time=n.min(msis_timevec)
                max_time=n.max(msis_timevec)
                int_mint.append(min_time)
                int_maxt.append(max_time)

                interp_time=n.linspace(min_time, max_time,num=int_len)
                rcs_interpolated = rcsfun(interp_time)
                rcs_interp.append(rcs_interpolated)
                e_interpolated = efun(interp_time)
                e_interp.append(e_interpolated)
                n_interpolated = nfun(interp_time)
                n_interp.append(n_interpolated)
                u_interpolated = ufun(interp_time)
                u_interp.append(u_interpolated)

                fn.append(n.bytes_(f))

                h0=n.max(pos_u)
                h0s.append(h0)
                zenith_angles.append(za)
#                print(za)
 #               dist=n.sqrt(pos_e**2.0+pos_n**2+pos_u**2.0)
                path_length=n.sqrt((pos_e[-1]-pos_e[0])**2.0+(pos_n[-1]-pos_n[0])**2.0+(pos_u[-1]-pos_u[0])**2.0)
                path_lengths.append(path_length)
  #              dcos=n.sqrt(pos_e**2.0+pos_n**2.0)/dist
                #                idx=n.where(n.abs(dcos)<0.05)[0]
                #             if len(idx) > 0:
                rcss.append(n.nanmax(rcs))
                mi=n.nanargmax(rcs)
                pose.append(pos_e[mi])
                posn.append(pos_n[mi])
                posu.append(pos_u[mi])
#                else:
 #                   rcss.append(n.nan)
                
                vels.append(vg)
                kep.shape=(6,)
                keps.append(kep)

                t0s.append(t0)
                kep_t0s.append(kept0)
                bcs.append(xhat[6])
    else:
        pass
#        print("no kep %s"%(f))
#        print(h.keys())
    
#                if kep[1] > 0.9:
 #                   os.system("feh -dZ %sbest_fit.png"%(f))

#    else:
 #       pass
#        print("no kepler")
    h.close()

keps=n.array(keps)
kep_std=n.array(kep_std)
msis_std=n.array(msis_std)
msis_xhat=n.array(msis_xhat)
kep_t0s=n.array(kep_t0s)
vels=n.array(vels)
bcs=n.array(bcs)
t0s=n.array(t0s)
zenith_angles=n.array(zenith_angles)
slats=n.array(slats)
slons=n.array(slons)
pose=n.array(pose)
posn=n.array(posn)
posu=n.array(posu)

"""
ho=h5py.File("%s/kep_collect_std.h5"%(mc.data_path),"w")
# time of initial detection (unix seconds)
ho["t0"]=t0s
# keplerian parameters from rebound (after zenithal attraction
# semimajor axis (m), eccentricity, inclination (deg), angle of periapsis (deg), 
ho["kepler"]=keps
ho["kepler_std"]=kep_std
# initial pos, vel, ballistic coeff
ho["msis_xhat"]=msis_xhat
# std estimate for above
ho["msis_std"]=msis_std
# epoch for keplerian (outside of Earth-Sun Hill sphere)
ho["kep_t0"]=kep_t0s
# ballistic coeff kg/m^2
"""
rcs_interp=n.array(rcs_interp)
e_interp=n.array(e_interp)
n_interp=n.array(n_interp)
u_interp=n.array(u_interp)
int_mint=n.array(int_mint)
int_maxt=n.array(int_maxt)


a_xhat = n.array(a_xhat)
a_keps=n.array(a_keps)
a_kep_std=n.array(a_kep_std)
a_kep_t0s=n.array(a_kep_t0s)

ho=h5py.File("%s/kep_collect.h5"%(mc.data_path),"w")
# keplerian elements based in initial detection position and velocity
ho["kepler"]=keps
ho["kepler_std"]=kep_std
ho["kepler_t0"]=kep_t0s

# kepler elements based on extrapolated position above atmosphere
ho["above_atmos_kepler"]=a_keps
ho["above_atmos_kepler_std"]=a_kep_std
ho["above_atmos_kepler_t0"]=a_kep_t0s

# time of initial detection
ho["t0"]=t0s
# state parameters at initial detection (pos, vel, mass/area)
ho["msis_xhat"]=msis_xhat
# state parameters above atmosphere (pos,vel)
ho["above_atmos_msis_xhat"]=a_xhat
# std of initial state parameters
ho["msis_std"]=msis_std

#>>>>>>> 510190785fbb26458fe1d96367c27640d5da23e1
ho["bc"]=bcs
# vg
ho["vels"]=vels
# peak rcs
ho["rcs"]=rcss
# path length
ho["path_length"]=path_lengths
# initial height
ho["h0"]=h0s
# filename for datafile
ho["fn"]=fn
# zenith angle
ho["zenith_angle"]=zenith_angles
# sun-centered ecliptic longitude
ho["slon"]=slons
# sun-centered ecliptic latitude
ho["slat"]=slats
# eclipting longitude of the center (earth centered ecliptic true mean)
ho["sun_lon"]=sun_lons
# position of meteor at maximum rcs
ho["pose"]=pose
ho["posn"]=posn
ho["posu"]=posu

# rcs and position interpolated
ho["rcs_interp"]=rcs_interp
ho["e_interp"]=e_interp
ho["n_interp"]=n_interp
ho["u_interp"]=u_interp
# min and max time of interpolation range
ho["mint_interp"]=int_mint
ho["maxt_interp"]=int_maxt
# how many interpolation points
ho["num_interp"]=int_len

ho.close()
