import numpy as n
import matplotlib.pyplot as plt
import h5py
import level2_keps as l2k

hi=h5py.File("interstellar/kresaks.h5","r")
is_elong=hi["elong"][()]
is_elong_s=hi["elong_std"][()]
is_vg=hi["vg"][()]
is_vg_s=hi["vg_std"][()]
hi.close()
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
isidx=n.where( (keps[:,1]-2*keps_std[:,1])>1 )[0]
gidx=n.where( keps_std[:,1]<0.01 )[0]
#isidx2=n.where( keps[:,1]>1 )[0]
print(len(isidx))
#isidx=n.where( (keps[:,1] > 1) & (keps_std[:,1]<0.1) )[0]
#bidx=n.where( (keps[:,1]+2*keps_std[:,1])<1 )[0]
#bidx=n.where( keps[:,1]<1 )[0] 
plt.hist(keps[:,1],bins=n.linspace(0,1.5,num=100),density=True,histtype='step', edgecolor='C0',label="all")
plt.hist(keps[gidx,1],bins=n.linspace(0,1.5,num=100),density=True,histtype='step', edgecolor='C1',label=r"$\sigma_e < 0.01$")
plt.xlabel("Eccentricity")
plt.legend()
#plt.scatter(vg,elong,s=2,color="green",alpha=0.1)
#plt.scatter(vg[isidx],elong[isidx],s=2,color="red",alpha=0.1)
#plt.scatter(vg,elong,s=2,color="green",alpha=0.5)
plt.subplot(122)
#plt.scatter(vg[bidx],elong[bidx],s=2,color="green",alpha=0.05)
#plt.scatter(vg[isidx],elong[isidx],s=2,color="red",alpha=0.1)
#plt.title("IS %d,%d/%d (%1.4f)"%(len(isidx),len(isidx2),len(idx),len(isidx)/keps.shape[0]))
#plt.plot(v_e,elongs,color="black")

#plt.subplot(122)
H,x,y=n.histogram2d(vg,elong,bins=200)
plt.pcolormesh(x,y,H.T,cmap="turbo")
plt.title(r"%d interstellar candidates"%(len(is_elong)))
plt.errorbar(is_vg/1e3,is_elong,xerr=2*is_vg_s/1e3,yerr=2*is_elong_s,fmt=".",color="red",label="IS candidates",alpha=0.25)
plt.legend()
plt.xlim([8,75])
plt.ylim([0,180])
plt.xlabel("Geocentric velocity (km/s)")
plt.ylabel("Elongation from apex (deg)")
plt.tight_layout()
#plt.plot(keps[isidx,4],keps[isidx,1],".",color="white",alpha=1)
#plt.ylim([0,4])
plt.show()



#plt.scatter(slon,slat,c=vg,s=1)
#plt.colorbar()
#plt.show()
