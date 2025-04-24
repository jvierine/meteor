import level2_keps as l2k
import numpy as n
import matplotlib.pyplot as plt
import h5py
import plot_keps_art as ka
import kep2cart as k2c
import scipy.constants as c

# 1/a e i om Om 
keplim = [
    [0,1.05], # 1/a
    [0,1.05], # e
    [0,180], # inc
    [0,360], # omega
    [0,360]  # Omega
]
N = [30, 15, 90, 40, 360]
#N = [100, 60, 90, 90, 180]

pars = []
dkep=[]
for ki,kl in enumerate(keplim):
    # histogram limits!
    pars.append(n.linspace(kl[0],kl[1],num=N[ki]+1))
    # parameter can deviate by this much from histogram bin center
    dkep.append( (kl[1]-kl[0])/N[ki] )


MF = n.zeros(N,dtype=n.int32)
#import scipy.sparse as ss
#MF = ss.coo_array(shape=N,dtype=n.int32)
print(MF.shape)

# get level 2 data with keplerians and other info
r=l2k.merge_keps()
keps=r["keps"]
#keps[:,0]=1/(keps[:,0]/c.au)

import time
t0=time.time()

for Oi in range(N[4]):
    t1=time.time()

    center_Om = 0.5*n.pi*(pars[4][Oi]+pars[4][Oi+1])/180
    angdiff=n.angle(n.exp(1j*n.pi*keps[:,4]/180)*n.exp(-1j*center_Om))
    idx=n.where( n.abs(angdiff) < (n.pi*dkep[4]/180) )[0]
    keps2=keps[idx,:]

    for oi in range(N[3]):
        center_om = 0.5*n.pi*(pars[3][oi]+pars[3][oi+1])/180
        angdiff=n.angle(n.exp(1j*n.pi*keps2[:,3]/180)*n.exp(-1j*center_om))
        idx=n.where( n.abs(angdiff) < n.pi*dkep[3]/180 )[0]

        if len(idx) == 0:
            continue
        
        keps3=keps2[idx,:]

        for ii in range(N[2]):
            center_i=0.5*n.pi*(pars[2][ii]+pars[2][ii+1])/180
            angdiff=n.angle(n.exp(1j*n.pi*keps3[:,2]/180)*n.exp(-1j*center_i))
            idx=n.where( n.abs(angdiff) < n.pi*dkep[2]/180 )[0]

            if len(idx) == 0:
                continue
            
            keps4=keps3[idx,:]
            
            for qi in range(N[0]):
                q2=keps4[:,0]*(1-keps4[:,1])/c.au
                #a2=keps4[:,0]

#                center_a = 0.5*(pars[0][qi]+pars[0][qi+1])
                center_q = 0.5*(pars[0][qi]+pars[0][qi+1])

#                idx=n.where( n.abs(keps4[:,0] - center_a) < dkep[0] )[0]
                idx=n.where( n.abs(q2 - center_q) < dkep[0] )[0]

                if len(idx) == 0:
                    continue

                keps5=keps4[idx,:]

                for ei in range(N[1]):
                    center_e = 0.5*(pars[1][ei]+pars[1][ei+1])
                    idx=n.where( n.abs(keps5[:,1]-center_e) < dkep[1] )[0]

                    if len(idx) == 0:
                        continue

                    Nt=len(idx)
                    MF[qi,ei,ii,oi,Oi]=Nt

    t2=time.time()
    print("%d/%d total time %1.2f (s) time left %1.2f (s)"%(Oi,N[4],(t2-t1)*N[4], (t2-t1)*N[4] - (t2-t0) ))

ho=h5py.File("meteor_search_mf2.h5","w")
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
plt.ylabel("a")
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

