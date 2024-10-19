import matplotlib.pyplot as plt
import h5py
import numpy as n
import showers_list as sl

s=sl.iau_showers(verbose=True)

ho=h5py.File("meteor_search_mf.h5","r")
MF=ho["MF"][()]
pars=[]
for i in range(5):
    pars.append(ho["pars_%d"%(i)][()])#=pars[i]
ho.close()

if False:
    # sweep om
    for i in range(len(pars[3])-1):
        MFm=n.max(MF[:,:,:,i,:],axis=(0,1))
        plt.figure(figsize=(16,9))
        plt.pcolormesh(pars[4],pars[2],n.log10(MFm+1))
        plt.title("om=%1.2f"%(pars[4][i]))
        for si in range(len(s.a)):
            if n.abs(n.angle(n.exp(1j*n.pi*s.om[si]/180)*n.exp(-1j*n.pi*0.5*(pars[3][i]+pars[3][i+1])/180)))<(n.pi*40/180):
                plt.plot(s.Om[si],s.inc[si],".",color="black")
                plt.text(s.Om[si],s.inc[si],s.code[si])    

        plt.colorbar()
        plt.show()
    
#MFm=n.max(MF,axis=(0,1,3))



plt.subplot(221)
MFm=n.max(MF,axis=(0,1,3))
cmap="turbo"
plt.pcolormesh(pars[4],pars[2],n.log10(MFm+1),cmap=cmap)

for i in range(len(s.a)):
    plt.plot(s.Om[i],s.inc[i],".",color="black")
    plt.text(s.Om[i],s.inc[i],s.code[i])    


plt.xlabel("Node")
plt.ylabel("i")
plt.colorbar()
plt.subplot(222)
MFm=n.max(MF,axis=(1,2,3))

plt.pcolormesh(pars[4],pars[0],n.log10(MFm+1),cmap=cmap)
for i in range(len(s.a)):
    plt.plot(s.Om[i],s.q[i],".",color="black")
    plt.text(s.Om[i],s.q[i],s.code[i])    

plt.xlabel("Node")
plt.ylabel("q")
plt.colorbar()

plt.subplot(223)
MFm=n.max(MF,axis=(0,3,4))
plt.pcolormesh(pars[2],pars[1],n.log10(MFm+1),cmap=cmap)
for i in range(len(s.a)):
    plt.plot(s.inc[i],s.e[i],".",color="black")
    plt.text(s.inc[i],s.e[i],s.code[i])    

plt.xlabel("i")
plt.ylabel("e")
plt.colorbar()

plt.subplot(224)
MFm=n.max(MF,axis=(0,1,4))
plt.pcolormesh(pars[3],pars[2],n.log10(MFm+1),cmap=cmap)
for i in range(len(s.a)):
    plt.plot(s.om[i],s.inc[i],".",color="black")
    plt.text(s.om[i],s.inc[i],s.code[i])    

plt.xlabel("aop")
plt.ylabel("i")
plt.colorbar()

plt.show()
