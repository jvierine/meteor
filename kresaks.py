import numpy as n
import matplotlib.pyplot as plt
import h5py
import level2_keps as l2k

r=l2k.merge_keps()

slat=r["slat"]
slon=r["slon"]
vg=r["vg"]
keps=r["keps"]
keps_std=r["keps_std"]

u_apex=n.array([n.cos(-n.pi*90/180.0)*n.cos(n.pi*0/180),n.sin(-n.pi*90/180.0)*n.cos(n.pi*0/180),n.sin(n.pi*0/180)])

u_meteor_u = n.cos(n.pi*slon/180)*n.cos(n.pi*slat/180)
u_meteor_v = n.sin(n.pi*slon/180)*n.cos(n.pi*slat/180)
u_meteor_z = n.sin(n.pi*slat/180)

elong=180*n.arccos(u_meteor_u*u_apex[0]+u_meteor_v*u_apex[1]+u_meteor_z*u_apex[2])/n.pi

elongs=n.linspace(0,180,num=1000)
# escape velocity
v_e=42.1+29.8*n.cos(n.pi*elongs/180)

import scipy.interpolate as sint

efun=sint.interp1d(elongs,v_e)

plt.subplot(121)
isidx=n.where( (keps[:,1]-3*keps_std[:,1])>1 )[0]
isidx2=n.where( keps[:,1]>1 )[0]
print(len(isidx))
#isidx=n.where( (keps[:,1] > 1) & (keps_std[:,1]<0.1) )[0]
#bidx=n.where( (keps[:,1]+2*keps_std[:,1])<1 )[0]
bidx=n.where( keps[:,1]<1 )[0] 
plt.scatter(vg,elong,s=2,color="green",alpha=0.1)
plt.scatter(vg[isidx2],elong[isidx2],s=2,color="red",alpha=0.1)
#plt.scatter(vg,elong,s=2,color="green",alpha=0.5)
plt.subplot(122)
#plt.scatter(vg[bidx],elong[bidx],s=2,color="green",alpha=0.05)
plt.scatter(vg[isidx],elong[isidx],s=2,color="red",alpha=0.1)
#plt.title("IS %d,%d/%d (%1.4f)"%(len(isidx),len(isidx2),len(idx),len(isidx)/keps.shape[0]))
#plt.plot(v_e,elongs,color="black")

#plt.subplot(122)
#H,x,y=n.histogram2d(keps[:,4],keps[:,1],bins=200)

#plt.pcolormesh(x,y,H.T)
#plt.plot(keps[isidx,4],keps[isidx,1],".",color="white",alpha=0.1)
#plt.ylim([0,1.5])
plt.show()

#plt.scatter(slon,slat,c=vg,s=1)
#plt.colorbar()
#plt.show()
