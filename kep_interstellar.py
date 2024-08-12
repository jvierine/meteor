import glob
import matplotlib.pyplot as plt
import h5py
import numpy as n
import radiant_calc as rc
import maarsy_config as mc
import os
import scipy.constants as c
import sys

dirnames=sys.argv[1].split(",")

if len(dirnames) == 0:
    print("provide comma separated list of directory names, which all contain kep_collect.h5 summarizing the orbital parameters.")
    exit(0)
    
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

plt.figure()
plt.plot(keps[:,1],2*kep_std[:,1],".",alpha=0.2)
gidx=n.where(keps[:,1]-2*kep_std[:,1]>1.0)[0]
plt.plot(keps[gidx,1],2*kep_std[gidx,1],".")
plt.plot([1,2],[0,1])
plt.xlabel("Eccentricity")
plt.ylabel("Eccentricity uncertainty")

plt.figure()
plt.hist(kep_std[:,1])
#plt.show()

fig,((ax11,ax12,ax13),(ax21,ax22,ax23))=plt.subplots(2,3,figsize=(12,9))

# interstellars
gidx=n.arange(len(q))




a=0.05
ax11.plot(q[gidx],keps[gidx,1],".",color="black",alpha=a)
ax12.plot(keps[gidx,1],keps[gidx,2],".",color="black",alpha=a)
ax13.plot(keps[gidx,1],keps[gidx,3],".",color="black",alpha=a)
ax21.plot(keps[gidx,2],q[gidx],".",color="black",alpha=a)
ax22.plot(keps[gidx,5],q[gidx],".",color="black",alpha=a)
ax23.plot(keps[gidx,4],q[gidx],".",color="black",alpha=a)

# interstellars
gidx=n.where(keps[:,1]-2*kep_std[:,1]>1.0)[0]
          
ax11.errorbar(q[gidx],keps[gidx,1],yerr=2.0*kep_std[gidx,1],color="red",fmt=".")
ax11.set_xlabel("Perihelion")
ax11.set_ylabel("Eccentricity")
ax12.errorbar(keps[gidx,1],keps[gidx,2],xerr=2.0*kep_std[gidx,1],color="red",fmt=".")
ax12.set_xlabel("Eccentricity")
ax12.set_ylabel("Inclination")
ax13.errorbar(keps[gidx,1],keps[gidx,3],xerr=2.0*kep_std[gidx,1],color="red",fmt=".")
ax13.set_xlabel("Eccentricity")
ax13.set_ylabel("Argument of periapsis")
ax21.plot(keps[gidx,2],q[gidx],".",color="red")
ax21.set_xlabel("Inclination")
ax21.set_ylabel("Perihelion")
ax22.plot(keps[gidx,5],q[gidx],".",color="red")
ax23.set_xlabel("Argument of periapsis")
ax22.set_ylabel("Perihelion")
ax23.plot(keps[gidx,4],q[gidx],".",color="red")
ax23.set_ylabel("Perihelion")
ax23.set_xlabel("Longitude of ascending node")
plt.tight_layout()
#plt.show()

plt.figure()
plt.hist(keps[:,1],density=True)
plt.hist(keps[gidx,1],density=True)
plt.show()

for i in gidx:
    print(keps[i,:])
    print(kep_std[i,:])    
    os.system("feh -Z %sbest_fit.png"%(fn[i].decode("utf-8")))
