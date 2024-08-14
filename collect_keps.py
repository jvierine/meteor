import glob
import matplotlib.pyplot as plt
import h5py
import numpy as n


import maarsy_config as mc
import os

fl=glob.glob("%s/2*.h5"%(mc.data_path))
fl.sort()

keps=[]
kep_std=[]
bcs=[]
vels=[]
rcss=[]
t0s=[]
path_lengths=[]
h0s=[]
fn=[]

for fi in range(len(fl)):
    f=fl[fi]
    h=h5py.File(f,"r")
    if "kepler" in h.keys() and "do_orbit" in h.keys():
        print(f)
        if h["do_orbit"][()] == True:
            
            kep=h["kepler"][()]

                
            xhat=h["msis_xhat"][()]
            
            vg=n.linalg.norm(xhat[3:6])/1e3
            
            C=h["msis_cov"][()]
            vel_std=n.linalg.norm(n.sqrt(n.diag(C)[3:6]))
#            print(vel_std)
            if vel_std < 3e3 and len(kep)==6:

                if "kepler_cov" in h.keys():
                    kep_std.append(n.sqrt(n.diag(h["kepler_cov"][()])))
                else:
                    kep_std.append(n.array([0,0,0,0,0,0]))
                    
                #            fns.append(n.bytes_(f))
                fn.append(n.bytes_(f))
                pos_e=h["msis_pos_e"][()]
                pos_n=h["msis_pos_n"][()]
                pos_u=h["msis_pos_u"][()]
                h0=n.max(pos_u)
                h0s.append(h0)
 #               dist=n.sqrt(pos_e**2.0+pos_n**2+pos_u**2.0)
                path_length=n.sqrt((pos_e[-1]-pos_e[0])**2.0+(pos_n[-1]-pos_n[0])**2.0+(pos_u[-1]-pos_u[0])**2.0)
                path_lengths.append(path_length)
  #              dcos=n.sqrt(pos_e**2.0+pos_n**2.0)/dist
                rcs=h["msis_rcs"][()]
                #                idx=n.where(n.abs(dcos)<0.05)[0]
                #             if len(idx) > 0:
                rcss.append(n.nanmax(rcs))
#                else:
 #                   rcss.append(n.nan)
                
                vels.append(vg)
                kep.shape=(6,)
                keps.append(kep)
                print(kep)
                t0s.append(h["t0"][()])
                bcs.append(xhat[6])
#                if kep[1] > 0.9:
 #                   os.system("feh -dZ %sbest_fit.png"%(f))

    else:
        pass
#        print("no kepler")
    h.close()
keps=n.array(keps)
kep_std=n.array(kep_std)
vels=n.array(vels)
bcs=n.array(bcs)
t0s=n.array(t0s)

ho=h5py.File("%s/kep_collect.h5"%(mc.data_path),"w")
ho["t0"]=t0s
ho["kepler"]=keps
ho["kepler_std"]=kep_std
ho["bc"]=bcs
ho["vels"]=vels
ho["rcs"]=rcss
ho["path_length"]=path_lengths
ho["h0"]=h0s
ho["fn"]=fn
ho.close()
