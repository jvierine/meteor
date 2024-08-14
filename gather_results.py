import glob
import matplotlib.pyplot as plt
import h5py
import numpy as n
#import radiant_calc as rc
import maarsy_config as mc


def get_results(dirname):
    fl=glob.glob("%s/2*.h5"%(dirname))
    fl.sort()

    path_lengths=[]
    resid_std=[]
    xhats=[]
#    dcoss=[]
    rcss=[]
    vels=[]
    vel_stds=[]
    rcss=[]
    bcs=[]
    t0s=[]    
    fns=[]
    for fi in range(len(fl)):
        f=fl[fi]
        h=h5py.File(f,"r")
        if "msis_rcs" in h.keys() and "msis_pos_u" in h.keys():
            print(f)
            # best fit model
            pos_e=h["msis_pos_e"][()]
            pos_n=h["msis_pos_n"][()]
            pos_u=h["msis_pos_u"][()]
            dist=n.sqrt(pos_e**2.0+pos_n**2+pos_u**2.0)
            path_length=n.sqrt((pos_e[-1]-pos_e[0])**2.0+(pos_n[-1]-pos_n[0])**2.0+(pos_u[-1]-pos_u[0])**2.0)
            dcos=n.sqrt(pos_e**2.0+pos_n**2.0)/dist
            rcs=h["msis_rcs"][()]
            idx=n.where(n.abs(dcos)<0.05)[0]
            if len(idx) > 0:
                rcss.append(n.nanmax(rcs[idx]))
            else:
                rcss.append(n.nan)
            xhat=h["msis_xhat"][()]
            cov=h["msis_cov"][()]
            std=n.sqrt(n.diag(cov))
            vel_std=n.linalg.norm(std[3:6])/1e3
            vel = n.linalg.norm(xhat[3:6])/1e3
            resid_std0=h["msis_resid_std"][()]

            xhats.append(xhat)
            bcs.append(xhat[6])
            resid_std.append(resid_std0)
            vels.append(vel)
            vel_stds.append(vel_std)
            t0s.append(h["t0"][()])
            fns.append(n.bytes_(f))
            path_lengths.append(path_length)
#            dcoss.append(dcos)
        else:
            pass
#            print("no rcs")
        h.close()
    resid_std=n.array(resid_std)
    xhats=n.array(xhats)
    bcs=n.array(bcs)
    rcss=n.array(rcss)
    path_lengths=n.array(path_lengths)
    vels=n.array(vels)
    vel_stds=n.array(vel_stds)
    t0s=n.array(t0s)
    fns=n.array(fns)
    
    ho=h5py.File("%s/collect.h5"%(dirname),"w")
    ho["t0"]=t0s
    ho["resid_std"]=resid_std
    ho["xhats"]=xhats
    ho["bcs"]=bcs
    ho["rcs"]=rcss
    ho["vels"]=vels
    ho["vel_stds"]=vel_stds
    ho["path_length"]=path_lengths
    ho["fnames"]=fns
    ho.close()
    
if __name__ == "__main__":
    get_results(mc.data_path)
