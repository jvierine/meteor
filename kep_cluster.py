import glob
import matplotlib.pyplot as plt
import h5py
import numpy as n
import radiant_calc as rc
import maarsy_config as mc
import os
import scipy.constants as c
import sys

from sklearn.manifold import TSNE

dirnames=sys.argv[1].split(",")
if len(dirnames) == 0:
    exit("provide dir")
ho=h5py.File("%s/kep_collect.h5"%(dirnames[0]),"r")
t0s=ho["t0"][()]
keps=ho["kepler"][()]
kep_std=ho["kepler_std"][()]
bc=n.log10(ho["bc"][()])
rcs=10.0*n.log10(ho["rcs"][()])
vels=ho["vels"][()]
h0=ho["h0"][()]
fn=ho["fn"][()]
path_length=ho["path_length"][()]/1e3
ho.close()

for di in range(1,len(dirnames)):
    ho=h5py.File("%s/kep_collect.h5"%(dirnames[di]),"r")
    t0s=n.concatenate((t0s,ho["t0"][()]))

    keps=n.vstack((keps,ho["kepler"][()]))
    kep_std=n.vstack((kep_std,ho["kepler_std"][()]))
    
    bc=n.concatenate((bc,n.log10(ho["bc"][()])))
    rcs=n.concatenate((rcs,10.0*n.log10(ho["rcs"][()])))
    vels=n.concatenate((vels,ho["vels"][()]))
    h0=n.concatenate((h0,ho["h0"][()]))
    fn=n.concatenate((fn,ho["fn"][()]))
    path_length=n.concatenate((path_length,ho["path_length"][()]/1e3))    
    ho.close()
    
q=keps[:,0]*(1-keps[:,1])/c.au

if True:
    #gidx=n.where(kep_std[:,1]<0.2)[0]
    gidx=n.arange(len(t0s))
    print(len(gidx))
    
    t0s=t0s[gidx]
    keps=keps[gidx,:]
    kep_std=kep_std[gidx,:]
    bc=bc[gidx]
    rcs=rcs[gidx]
    vels=vels[gidx]
    h0=h0[gidx]
    fn=fn[gidx]
    path_length=path_length[gidx]
    q=q[gidx]

qno = n.copy(q) 
eno=n.copy(keps[:,1])
ino=n.copy(keps[:,2]) ; ino=ino/180.0
omno=n.copy(keps[:,3]) ; omno=omno/360.0
Omno=n.copy(keps[:,4]) ; Omno=Omno/360.0
velno=n.copy(vels) ; velno=velno/72e3
bcno=n.copy(bc) ; bcno=bcno/2.0
rcsno=n.copy(rcs) ; rcsno=rcsno/20.0
h0no=n.copy(h0) ; h0no=(h0no-100e3)/20e3
plno=n.copy(path_length) ; plno=plno/20.0

nm=len(qno)
pars = n.zeros([nm,7])
pars[:,0]=qno
pars[:,1]=eno
pars[:,2]=ino
pars[:,3]=omno
pars[:,4]=bcno
pars[:,5]=velno
pars[:,6]=rcsno
#pars[:,3]=Omno


#pars[:,7]=h0no
#pars[:,8]=plno

clus=TSNE(n_components=2,learning_rate="auto",perplexity=50,verbose=1).fit_transform(pars)
plt.scatter(clus[:,0],clus[:,1],c=keps[:,2])
plt.colorbar()
plt.show()
#nc=n.unique(clus.labels_)
a=1.0
print(nc)
fig,((ax11,ax12,ax13),(ax21,ax22,ax23))=plt.subplots(2,3,figsize=(12,9))
for ci in nc:
    print(ci)
    cidx=n.where(clus.labels_ == ci)[0]
    #    plt.subplot(231)
    maxc=n.max(ci)
    if ci != -1:
        ax11.plot(q[cidx],keps[cidx,1],".",color="C%d"%(ci))
        #    plt.ylabel("Eccentricity $e$")
        #   plt.xlabel("Perihelion $q$ (AU)")
        #  plt.colorbar()
        # plt.subplot(232)
        ax12.plot(keps[cidx,1],keps[cidx,2],".",color="C%d"%(ci))
        #    plt.xlabel("Eccentricity $e$")
        #   plt.ylabel("Inclination $i$ (deg)")
        #  plt.colorbar()
        # plt.subplot(233)
        ax13.plot(keps[cidx,1],keps[cidx,3],".",color="C%d"%(ci))
        #    plt.xlabel("Eccentricity $e$")
        #   plt.ylabel("Argument of perioapsis $\omega$ (deg)")#plt.ylabel("LoAN $\Omega$ (deg)")
        #  plt.colorbar()
        # plt.subplot(234)
        ax21.plot(keps[cidx,2],q[cidx],".",color="C%d"%(ci))
        #    plt.ylabel("Perihelion $q$ (AU)")
        #   plt.xlabel("Inclination $i$ (deg)")
        #  plt.colorbar()
        # plt.subplot(235)
        ax22.plot(keps[cidx,5],q[cidx],".",color="C%d"%(ci))
        #plt.ylabel("Perihelion $q$ (AU)")
        #plt.xlabel(r"True anomaly $\nu$ (deg)")
        #plt.colorbar()
        #plt.subplot(236)
        ax23.plot(keps[cidx,4],q[cidx],".",color="C%d"%(ci))
        #    plt.ylabel("Perihelion $q$ (AU)")
        #   plt.xlabel("LoAN $\Omega$ (deg)")
        #  plt.colorbar()
plt.tight_layout()
plt.show()
    




