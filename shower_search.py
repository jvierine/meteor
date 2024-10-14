import level2_keps as l2k
import numpy as n
import matplotlib.pyplot as plt
import h5py
import plot_keps_art as ka
import kep2cart as k2c
import scipy.constants as c

# q e i om Om 
keplim = [
    [0,1],
    [0,1],
    [0,180],
    [0,360],
    [0,360]
]
N = [50, 31, 32, 33, 54]
#N = [10, 11, 12, 13, 14]

pars = []
dkep=[]
for ki,kl in enumerate(keplim):
    pars.append(n.linspace(kl[0],kl[1],num=N[ki]))
    dkep.append( (kl[1]-kl[0])/N[ki] )


MF = n.zeros(N,dtype=int)
print(MF.shape)

# get level 2 data with keplerians and other info
r=l2k.merge_keps()
keps=r["keps"]
q=keps[:,0]*(1-keps[:,1])/c.au

import time
t0=time.time()
for qi in range(N[0]):
    t1=time.time()

    #keps2=n.copy(keps)
    #q2=n.copy(q)
    idx=n.where((q-pars[0][qi])**2.0 < (dkep[0])**2.0)[0]
    #q2=q2[idx]
    keps2=keps[idx,:]
    for ei in range(N[1]):
        idx=n.where((keps2[:,1]-pars[1][ei])**2.0 < dkep[1]**2.0)[0]

        if len(idx) == 0:
            continue
        keps3=keps2[idx,:]
        for ii in range(N[2]):
            idx=n.where(n.angle(n.exp(1j*n.pi*keps3[:,2]/180)*n.exp(-1j*n.pi*pars[2][ii]/180))**2.0 < (n.pi*dkep[2]/180)**2.0)[0]

            if len(idx) == 0:
                continue

            keps4=keps3[idx,:]
            for oi in range(N[3]):
                idx=n.where(n.angle(n.exp(1j*n.pi*keps4[:,3]/180)*n.exp(-1j*n.pi*pars[3][oi]/180))**2.0 < (n.pi*dkep[3]/180)**2.0)[0]
   
                if len(idx) == 0:
                    continue

                keps5=keps4[idx,:]
                for Oi in range(N[4]):
                    idx=n.where(n.angle(n.exp(1j*n.pi*keps5[:,4]/180)*n.exp(-1j*n.pi*pars[4][Oi]/180))**2.0 < (n.pi*dkep[4]/180)**2.0)[0]
    
                    if len(idx) == 0:
                        continue

                    Nt=len(idx)
#                    print(Nt)
                    MF[qi,ei,ii,oi,Oi]=Nt
    t2=time.time()
    print("%d/%d total time %1.2f (s) time left %1.2f (s)"%(qi,N[0],(t2-t1)*N[0], (t2-t1)*N[0] - (t2-t0) ))


plt.subplot(221)
MFm=n.max(MF,axis=(0,1,3))
#MFi=n.argmax(MF,axis=(0,1,3))
plt.pcolormesh(pars[4],pars[2],n.log10(MFm+1))
plt.xlabel("Node")
plt.ylabel("i")
plt.colorbar()
plt.subplot(222)
MFm=n.max(MF,axis=(1,2,3))
plt.pcolormesh(pars[4],pars[0],n.log10(MFm+1))
plt.xlabel("Node")
plt.ylabel("q")
plt.colorbar()

plt.subplot(223)
MFm=n.max(MF,axis=(0,3,4))
plt.pcolormesh(pars[2],pars[1],n.log10(MFm+1))
plt.xlabel("i")
plt.ylabel("e")
plt.colorbar()

plt.subplot(224)
MFm=n.max(MF,axis=(0,1,4))
plt.pcolormesh(pars[3],pars[2],n.log10(MFm+1))
plt.xlabel("aop")
plt.ylabel("i")
plt.colorbar()

plt.show()

