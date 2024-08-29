import glob
import matplotlib.pyplot as plt
plt.style.use('dark_background')
import h5py
import numpy as n
#import radiant_calc as rc
import maarsy_config as mc
import os
import scipy.constants as c
import sys

import showers_list as sl
import kep2cart
import pyorb
import plot_keps_art as ka

sh=sl.iau_showers()

ho=h5py.File("dynamic_clusters.h5","r")
keps=ho["keps"][()]
keys=ho["keys"][()]
bc=ho["bc"][()]
spi=ho["sporadic"][()]
t0=ho["t0"][()]

klens=ho["klens"][()]
idxs=[]
for k in keys:
    idxs.append(ho["%d"%(k)][()])
ho.close()
#plt.hist(n.log10(klens[n.where(klens!=0)[0]]))
#plt.show()
print(len(keys))
print(len(klens))
print(n.max(klens))
print(n.sort(klens)[::-1])
q=keps[:,0]*(1-keps[:,1])/c.au



idxa=n.array([],dtype=n.int64)
cn=n.array([],dtype=n.int64)
ci=0
for i in range(len(idxs)):
    gidx=idxs[i]
    if len(gidx)>25:
        idxa=n.concatenate([idxa,gidx])
        cn=n.concatenate([cn,n.repeat(ci,len(gidx))])
        mk=n.mean(keps[gidx,:],axis=0)
        mq=n.mean(q[gidx])
        shi=sh.find(mq,mk[1],mk[2],mk[3],mk[4])
        if n.abs(sh.Om[shi]-mk[4]) > 10:
            print("potentially a new shower. does not fit any established shower.")
        print("%d nmet %d best %s q %1.2f  e %1.2f i %1.2f om %1.2f Om %1.2f\n                      q %1.2f  e %1.2f i %1.2f om %1.2f Om %1.2f"%(ci,len(gidx),sh.code[shi],sh.q[shi],sh.e[shi],sh.inc[shi],sh.om[shi],sh.Om[shi],mq,mk[1],mk[2],mk[3],mk[4]))
        ci+=1

        if True:
#            ka.pltkeps(keps[gidx],q[gidx],n.repeat(1,len(q[gidx])),n.repeat(1,len(q[idxa])),show=True,show_showers=False,a=1.0,s=0.5)
            kep2cart.plot_orbits(keps[gidx,:],alpha=0.2,savefig=True,fname="clusters/cluster%06d.png"%(keys[i]))
print("all %d strongly clustered %d weakly clustered %d sporadic %d"%(keps.shape[0],len(idxa),keps.shape[0]-len(idxa)-len(spi),len(spi)))
#print(len(spi))
ka.pltkeps(keps[spi],q[spi],bc[spi],n.repeat(0,len(q[spi])),show=True,show_showers=False,a=0.3,s=0.5)
#print(len(idxa))

ka.pltkeps(keps[idxa],q[idxa],bc[idxa],n.repeat(0,len(q[idxa])),cn=cn,show_cn=False,show=True,t0=t0[idxa],show_t0=False,show_showers=False,a=0.3,s=0.5)
#kep2cart.plot_orbits(keps[idxa,:],alpha=0.2)

