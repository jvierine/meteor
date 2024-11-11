import level2_keps as l2k
import numpy as n
import matplotlib.pyplot as plt
import h5py
import plot_keps_art as ka
import kep2cart as k2c
import scipy.constants as c


# get level 2 data with keplerians and other info
r=l2k.merge_keps()
keps=r["keps"]
h0=r["h0"]
t0=r["t0"]
vg=r["vg"]


T=n.max(t0)-n.min(t0)
dt=24*14*3600
n_int=int(T/dt)
vgs=n.linspace(10,72,num=20)
hgt=n.zeros([n_int-1,len(vgs)-1])
hgt_s=n.zeros([n_int-1,len(vgs)-1])
tmin=n.min(t0)
tv=n.arange(n_int)*dt + tmin
for i in range(hgt.shape[1]-1):
    print(i)
    for j in range(hgt.shape[0]-1):
        idx=n.where( ( vg > vgs[i] ) & ( vg < vgs[i+1] ) & ( t0 > j*dt+tmin ) & (t0 < (j*dt+tmin+dt)) )[0]
        hgt[j,i]=n.median(h0[idx])
        hgt_s[j,i]=n.std(h0[idx])


plt.figure()
plt.pcolormesh(tv,vgs,hgt.T/1e3,vmin=92,vmax=110,cmap="turbo")
plt.xlabel("Time (unix)")
plt.ylabel("Geocentric velocity (km/s)")
cb=plt.colorbar()
cb.set_label("Initial height")
plt.figure()#plt.show()
for i in range(hgt.shape[1]-1):
    plt.scatter(tv[0:hgt.shape[0]],hgt[:,i],c=n.repeat(vgs[i],hgt.shape[0]),vmin=0,vmax=72,cmap="turbo")
plt.colorbar()
plt.show()
