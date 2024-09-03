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
from astropy.time import Time, TimeDelta
import astropy.coordinates as ac
import dasst

orb=pyorb.Orbit(M0=pyorb.M_sol, degrees=True)
orb.allocate(1)
def get_slon(t0):
    """
    time (unix)
    """
    obs_time=Time(t0,format="unix")
    sp=ac.get_sun(obs_time)
    sun_pos=sp.transform_to('geocentricmeanecliptic')
    return(sun_pos.lon.deg)
def get_radiant(kep,t0):
    epoch = Time(t0, scale="utc", format="unix")
    orb.update(a=kep[0],
               e=kep[1],
               i=kep[2],
               omega=kep[3],
               Omega=kep[4],
               anom=kep[5])
    state=orb.cartesian
    out=dasst.frames.convert(epoch,state,"HeliocentricMeanEcliptic","GeocentricMeanEcliptic")
    aa=dasst.frames.cart_to_sph(-out[3:6,0])
    print(aa)
    slon=get_slon(t0)
    print(slon)
    return(n.angle(n.exp(1j*aa[0])*n.exp(1j*(n.pi*slon/180 + n.pi))),aa[1])
#    kepler_out_frame = ["ICRS", "HeliocentricMeanEcliptic"]
 #   radiant_out_frame = ["GCRS", "GeocentricMeanEcliptic"]


sh=sl.iau_showers()

ho=h5py.File("dynamic_clusters.h5","r")
keps=ho["keps"][()]
keys=ho["keys"][()]
bc=ho["bc"][()]
spi=ho["sporadic"][()]
t0=ho["t0"][()]
slon=ho["slon"][()]
slat=ho["slat"][()]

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
new_keps=[]
shower_keps=[]
new_q=[]
shower_q=[]

for i in range(len(idxs)):
    gidx=idxs[i]
    if len(gidx)>25:
        idxa=n.concatenate([idxa,gidx])
        cn=n.concatenate([cn,n.repeat(ci,len(gidx))])
        mk=n.median(keps[gidx,:],axis=0)
        mq=n.median(q[gidx])
        mt=n.median(t0[gidx])


        shi,dE=sh.find2(mk[0],mk[1],mk[2],mk[3],mk[4])
        if dE > 0.2:
            new_keps.append(mk)
            new_q.append(mq)
            print("potentially a new shower. does not fit any established shower.")
        else:
            shower_keps.append(mk)
            shower_q.append(mq)
        print("%d nmet %d best %s dE %1.2f q %1.2f  e %1.2f i %1.2f om %1.2f Om %1.2f\n                      q %1.2f  e %1.2f i %1.2f om %1.2f Om %1.2f"%
              (ci,len(gidx),sh.code[shi],dE,sh.q[shi],sh.e[shi],sh.inc[shi],sh.om[shi],sh.Om[shi],mq,mk[1],mk[2],mk[3],mk[4]))
        ci+=1

        if False:
#            ka.pltkeps(keps[gidx],q[gidx],n.repeat(1,len(q[gidx])),n.repeat(1,len(q[idxa])),show=True,show_showers=False,a=1.0,s=0.5)
            kep2cart.plot_orbits(keps[gidx,:],alpha=0.2,savefig=True,fname="clusters/cluster%06d.png"%(keys[i]))


fig = plt.figure(figsize=(8*1.5,6.4*1.5))
plt.subplot(211, projection="mollweide")
plt.scatter(slon[spi], slat[spi], s=1, alpha=0.1, c=pyorb.AU/keps[spi,0], vmin=0,vmax=2, cmap="turbo")
plt.scatter([0,0],[0,0],s=0,c=[0,2],cmap="turbo")
cb=plt.colorbar()
cb.set_label(r"1/a")
plt.grid(alpha=0.2)
plt.title("Sporadic")

#fig = plt.figure()
plt.subplot(212, projection="mollweide")
plt.scatter(slon[idxa], slat[idxa], s=1, alpha=0.1, c=pyorb.AU/keps[idxa,0], vmin=0,vmax=2, cmap="turbo")
plt.title("Clustered")
plt.scatter([0,0],[0,0],s=0,c=[0,2],cmap="turbo")
cb=plt.colorbar()
cb.set_label(r"1/a")
#cb.set_label(r"AoP $\omega$ (deg)")

plt.grid(alpha=0.2), plt.tight_layout();plt.show()


print("all %d strongly clustered %d weakly clustered %d sporadic %d"%(keps.shape[0],len(idxa),keps.shape[0]-len(idxa)-len(spi),len(spi)))
#print(len(spi))
ka.pltkeps(keps[spi],q[spi],bc[spi],n.repeat(0,len(q[spi])),show=True,show_showers=False,a=0.3,s=0.5)
#print(len(idxa))

ka.pltkeps(keps[idxa],q[idxa],bc[idxa],n.repeat(0,len(q[idxa])),cn=cn,show_cn=False,show=True,t0=t0[idxa],show_t0=False,show_showers=False,a=0.3,s=0.5)
#kep2cart.plot_orbits(keps[idxa,:],alpha=0.2)

