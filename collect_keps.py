import glob
import matplotlib.pyplot as plt
import h5py
import numpy as n


import maarsy_config as mc
import os

import radiant_est as rest
import kep2radiant as k2r

#
# Collect level 3 data products (high level)
# to be used for population studies
#

fl=glob.glob("%s/2*.h5"%(mc.data_path))
fl.sort()

keps=[]
kep_std=[]
kep_t0s=[]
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


    if "kepler" in h.keys() and "do_orbit" in h.keys():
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
#                print("%f %f"%(slat,slon))
 #               print("%f %f"%(slat2,slon2))
  #              print("%f %f"%(slat3,slon3))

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
                
                
                    
                #            fns.append(n.bytes_(f))
                fn.append(n.bytes_(f))
                pos_e=h["msis_pos_e"][()]
                pos_n=h["msis_pos_n"][()]
                pos_u=h["msis_pos_u"][()]
                h0=n.max(pos_u)
                h0s.append(h0)
                zenith_angles.append(za)
#                print(za)
 #               dist=n.sqrt(pos_e**2.0+pos_n**2+pos_u**2.0)
                path_length=n.sqrt((pos_e[-1]-pos_e[0])**2.0+(pos_n[-1]-pos_n[0])**2.0+(pos_u[-1]-pos_u[0])**2.0)
                path_lengths.append(path_length)
  #              dcos=n.sqrt(pos_e**2.0+pos_n**2.0)/dist
                rcs=h["msis_rcs"][()]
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
ho.close()
