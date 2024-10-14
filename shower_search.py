import level2_keps as l2k
import numpy as n
import matplotlib.pyplot as plt
import h5py
import plot_keps_art as ka
import kep2cart as k2c
import scipy.constants as c

# q e i om Om 
keplim = [
    [0,1.1],
    [0,1.1],
    [0,180],
    [0,360],
    [0,360]
]
N = [25, 30, 90, 90, 90]
#N = [10, 11, 12, 13, 180]

pars = []
dkep=[]
for ki,kl in enumerate(keplim):
    # histogram limits!
    pars.append(n.linspace(kl[0],kl[1],num=N[ki]+1))
    dkep.append( (kl[1]-kl[0])/N[ki] )


MF = n.zeros(N,dtype=n.int32)
print(MF.shape)

# get level 2 data with keplerians and other info
r=l2k.merge_keps()
keps=r["keps"]

import time
t0=time.time()

for Oi in range(N[4]):
    t1=time.time()

    angdiff=n.angle(n.exp(1j*n.pi*keps[:,4]/180)*n.exp(-1j*n.pi*pars[4][Oi]/180))
    idx=n.where( (angdiff > 0) & (angdiff <= n.pi*dkep[4]/180) )[0]
    keps2=keps[idx,:]

    for oi in range(N[3]):
        angdiff=n.angle(n.exp(1j*n.pi*keps2[:,3]/180)*n.exp(-1j*n.pi*pars[3][oi]/180))
        idx=n.where( (angdiff > 0) & (angdiff <= n.pi*dkep[3]/180) )[0]

        if len(idx) == 0:
            continue
        
        keps3=keps2[idx,:]

        for ii in range(N[2]):
            angdiff=n.angle(n.exp(1j*n.pi*keps3[:,2]/180)*n.exp(-1j*n.pi*pars[2][ii]/180))
            idx=n.where( (angdiff > 0) & (angdiff <= n.pi*dkep[2]/180) )[0]

            if len(idx) == 0:
                continue
            
            keps4=keps3[idx,:]
            
            for qi in range(N[0]):
                q2=keps4[:,0]*(1-keps4[:,1])/c.au

                idx=n.where( (q2 > pars[0][qi]) & (q2 <= pars[0][qi+1]) )[0]
                if len(idx) == 0:
                    continue

                keps5=keps4[idx,:]

                for ei in range(N[1]):
                    idx=n.where( (keps5[:,1] > pars[1][ei]) & (keps5[:,1] <= pars[1][ei+1]) )[0]

                    if len(idx) == 0:
                        continue

                    Nt=len(idx)
                    MF[qi,ei,ii,oi,Oi]=Nt

    t2=time.time()
    print("%d/%d total time %1.2f (s) time left %1.2f (s)"%(Oi,N[4],(t2-t1)*N[4], (t2-t1)*N[4] - (t2-t0) ))

ho=h5py.File("meteor_search_mf.h5","w")
ho["MF"]=MF
for i in range(len(pars)):
    ho["pars_%d"%(i)]=pars[i]
ho.close()

plt.subplot(221)
MFm=n.max(MF,axis=(0,1,3))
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

