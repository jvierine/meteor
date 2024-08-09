import h5py
import matplotlib.pyplot as plt
import os
import numpy as n
import maarsy_config as mc

h=h5py.File("%s/collect.h5"%(mc.data_path),"r")

pl=h["path_length"][()]

pl_thresh=2e3
rs=h["resid_std"][()]

rs_thresh=[650,650,105,0.25]

rcs=h["rcs"][()]
vel=h["vels"][()]
fn=h["fnames"][()]
xhat=h["xhats"][()]

v=n.sqrt(xhat[:,3]**2.0 + xhat[:,4]**2.0 + xhat[:,5]**2.0)
vp=n.sqrt(xhat[:,3]**2.0 + xhat[:,4]**2.0)
angles=n.arcsin(n.sign(xhat[:,5])*vp/v)

angles_thresh=[-1.5,0]


gidx = n.where( ((angles > angles_thresh[0]) & ( angles < angles_thresh[1])) &
                (rs[:,0]<rs_thresh[0]) &
                (rs[:,1]<rs_thresh[1]) &
                (rs[:,2]<rs_thresh[2]) &
                (rs[:,3]<rs_thresh[3]) &
                (pl > pl_thresh) )[0]

print(len(gidx))

if True:
    plt.scatter(pl,rs[:,0],
                c=vel)
    plt.colorbar()
    plt.axhline(rs_thresh[0])
    plt.axvline(pl_thresh)
    plt.show()
    plt.scatter(pl,rs[:,0],
                c=vel)
    plt.colorbar()
    plt.axhline(rs_thresh[1])
    plt.axvline(pl_thresh)
    plt.show()
    plt.scatter(pl,rs[:,2],
                c=vel)
    plt.colorbar()
    plt.axhline(rs_thresh[2])
    plt.axvline(pl_thresh)
    plt.show()
    
    
    plt.scatter(pl,rs[:,3],
                c=vel)
    plt.colorbar()
    plt.axhline(rs_thresh[3])
    plt.axvline(pl_thresh)
    plt.show()
    
    plt.scatter(pl,angles,c=n.sign(xhat[:,5])*vel)
    plt.axhline(angles_thresh[0])
    plt.axhline(angles_thresh[1])
    plt.colorbar()
    plt.show()

# show interstellar candidates
if True:
    idx=n.where( (pl[gidx] > 5e3) & (vel[gidx]>72) )[0]
    print(idx)
    for i in gidx[idx]:
        os.system("feh -FdZ %sbest_fit.png"%(fn[i].decode("utf-8")))
exit(0)
for i in range(len(fn)):
    fname=fn[i].decode("utf-8")
    ho=h5py.File(fname,"a")
    if "do_orbit" in ho.keys():
        del ho["do_orbit"]
    if i in gidx:
        ho["do_orbit"]=True
        print("ok %s"%(fname))
    else:
        ho["do_orbit"]=False
        print("bad %s"%(fname))
    ho.close()
exit(0)

if False:
    idx=n.where( (pl > 2e3) & (n.abs(angles)<0.2) )[0]
    print(idx)
    for i in idx:
        os.system("feh -FdZ %sbest_fit.png"%(fn[i].decode("utf-8")))



