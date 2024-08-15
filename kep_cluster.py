import glob
import matplotlib.pyplot as plt
import h5py
import numpy as n

import maarsy_config as mc
import os
import scipy.constants as c
import sys
import kep2cart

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
velno=n.copy(vels) ; velno=velno/72
bcno=n.copy(bc) ; bcno=bcno/2.0
rcsno=n.copy(rcs) ; rcsno=rcsno/20.0
h0no=n.copy(h0) ; h0no=(h0no-100e3)/20e3
plno=n.copy(path_length) ; plno=plno/20.0

nm=len(qno)
pars = n.zeros([nm,6])
pars[:,0]=qno
pars[:,1]=eno
pars[:,2]=ino
pars[:,3]=omno
pars[:,4]=Omno
pars[:,5]=velno
#pars[:,6]=rcsno
#pars[:,3]=Omno

if False:
    plt.subplot(331)
    plt.plot(pars[:,0],pars[:,1],".")
    plt.subplot(332)
    plt.plot(pars[:,0],pars[:,2],".")
    plt.subplot(333)
    plt.plot(pars[:,0],pars[:,3],".")
    plt.subplot(334)
    plt.plot(pars[:,0],pars[:,4],".")
    plt.subplot(335)
    plt.plot(pars[:,0],pars[:,5],".")
    plt.subplot(336)
    plt.plot(pars[:,0],pars[:,6],".")
    plt.subplot(337)
    plt.plot(pars[:,1],pars[:,2],".")
    plt.subplot(338)
    plt.plot(pars[:,1],pars[:,3],".")
    plt.subplot(339)
    plt.plot(pars[:,1],pars[:,4],".")
    plt.show()
    

#pars[:,7]=h0no
#pars[:,8]=plno

clus=TSNE(n_components=2,learning_rate="auto",perplexity=60,verbose=1).fit_transform(pars)


def on_press(event):
    print('press', event.key)
    sys.stdout.flush()
    if event.key == '1':
        x=event.xdata
        y=event.ydata
        print("1")        
        idx=n.where( (n.abs(clus[:,0]-x) < 10) & (n.abs(clus[:,1]-y)<10 ))[0]
        print(idx)
        kep2cart.plot_orbits(keps[idx,:])
        
    if event.key == '2':
        x=event.xdata
        y=event.ydata
        idx=n.where( (n.abs(clus[:,0]-x) < 20) & (n.abs(clus[:,1]-y)<20))[0]
        print("2")
        print(idx)        
        kep2cart.plot_orbits(keps[idx,:])
    
plt.style.use('dark_background')
plt.subplot(221)
plt.scatter(clus[:,0],clus[:,1],c=keps[:,4],s=0.5,cmap="turbo",alpha=0.2)
plt.colorbar()
plt.subplot(222)
plt.scatter(clus[:,0],clus[:,1],c=keps[:,2],s=0.5,cmap="turbo",alpha=0.2)
plt.colorbar()
plt.subplot(223)
plt.scatter(clus[:,0],clus[:,1],c=q,s=0.5,cmap="turbo",alpha=0.2)
plt.subplot(224)
plt.scatter(clus[:,0],clus[:,1],c=vels,s=0.5,cmap="turbo",alpha=0.2)
plt.colorbar()
plt.connect('key_press_event',on_press)
plt.show()        
