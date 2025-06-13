import matplotlib.pyplot as plt
import h5py
import numpy as n
import showers_list as sl
import matplotlib.patheffects as path_effects
s=sl.iau_showers(verbose=True)

ho=h5py.File("meteor_search_mf2.h5","r")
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


plt.figure(figsize=(2*6.4*1.414,2*6.4))
plt.subplot(111)
MFm=n.max(MF,axis=(0,1,3))
#MFmed=n.median(MF,axis=(0,1,3))
#peakc=n.copy(MFm)
#for i in range(peakc.shape[0]):
 #   for j in range(peakc.shape[1]):
        
  #      this=MF[:,:,i,:,j]
   #     peakc[i,j]=n.max(this)/(n.std(this[this != 0])+1)
#        plt.pcolormesh(n.max(MF[:,:,i,:,j],axis=2))
 #       plt.colorbar()
  #      plt.show()

cmap="viridis"
plt.pcolormesh(pars[4],pars[2],n.log10(MFm+1),cmap=cmap)
#plt.pcolormesh(pars[4],pars[2],(MFm-MFmed)/(MFmed+1),cmap=cmap,vmax=50)
names={}
for i in range(len(s.a)):
    if ((s.code[i] in names.keys()) and (names[s.code[i]] < 3)) or (s.code[i] not in names.keys()):
        if n.isnan(s.Om[i]) != True and n.isnan(s.inc[i])!= True:
            plt.plot(s.Om[i],s.inc[i],".",color="black",markersize=2)
            txt=plt.text(s.Om[i]+1,s.inc[i]+1,s.code[i],color="white",fontsize=5)
            # Add a black outline
            txt.set_path_effects([
                path_effects.Stroke(linewidth=3, foreground='black'),
                path_effects.Normal()
            ])
            if s.code[i] not in names.keys():
                names[s.code[i]]=1
            else:
                names[s.code[i]]+=1
    #            names[s.code[i]]=
    #            names.append(s.code[i])

#plt.title("%d established showers"%(len(names.keys())))
plt.xlabel("Longitude of the ascending node (deg)")
plt.ylabel("Inclination (deg)")
plt.title("MAARSY meteoroid distribution")
#cb=plt.colorbar()
#cb.set_label(r"Count ($\log_{10}$)")
plt.tight_layout()
plt.savefig("density0.png",dpi=300)
plt.show()

plt.figure(figsize=(2*6.4*1.414,2*6.4))#plt.figure(figsize=(1.2*8,1.2*4.5))
plt.subplot(111)

#exit(0)
#plt.subplot(222)
MFm=n.max(MF,axis=(1,2,3))

plt.pcolormesh(pars[4],pars[0],n.log10(MFm+1),cmap=cmap)

names={}
for i in range(len(s.a)):
    if ((s.code[i] in names.keys()) and (names[s.code[i]] < 3)) or (s.code[i] not in names.keys()):
        if n.isnan(s.Om[i]) != True and n.isnan(s.inc[i])!= True:
            plt.plot(s.Om[i],n.abs(s.q[i]),".",color="black",markersize=2)
            txt=plt.text(s.Om[i],n.abs(s.q[i]),s.code[i],color="white",fontsize=5)
            # Add a black outline
            txt.set_path_effects([
                path_effects.Stroke(linewidth=3, foreground='black'),
                path_effects.Normal()
            ])
            if s.code[i] not in names.keys():
                names[s.code[i]]=1
            else:
                names[s.code[i]]+=1
    #            names[s.code[i]]=
    #            names.append(s.code[i])

#names=[]
#for i in range(len(s.a)):
#    if s.code[i] not in names:
 #       plt.plot(s.Om[i],1/n.abs(s.a[i]),".",color="black")
  #      plt.text(s.Om[i],1/n.abs(s.a[i]),s.code[i])
   #     names.append(s.code[i])
plt.xlabel("Node (deg)")
plt.ylabel("Perihelion distance (AU)")
plt.title("MAARSY meteoroid distribution")
#cb=plt.colorbar()
#cb.set_label(r"Count ($\log_{10}$)")
plt.tight_layout()
plt.savefig("density1.png",dpi=300)
plt.show()


plt.figure(figsize=(2*6.4*1.414,2*6.4))
plt.subplot(111)
MFm=n.max(MF,axis=(0,3,4))
plt.pcolormesh(pars[2],pars[1],n.log10(MFm+1),cmap=cmap)


names={}
for i in range(len(s.a)):
    if ((s.code[i] in names.keys()) and (names[s.code[i]] < 3)) or (s.code[i] not in names.keys()):
        if n.isnan(s.inc[i]) != True and n.isnan(s.inc[i])!= True:
            plt.plot(s.inc[i],s.e[i],".",color="black",markersize=2)
            txt=plt.text(s.inc[i],s.e[i],s.code[i],color="white",fontsize=5)
            # Add a black outline
            txt.set_path_effects([
                path_effects.Stroke(linewidth=3, foreground='black'),
                path_effects.Normal()
            ])
            if s.code[i] not in names.keys():
                names[s.code[i]]=1
            else:
                names[s.code[i]]+=1
    #            names[s.code[i]]=
    #            names.append(s.code[i])

#for i in range(len(s.a)):
 #   plt.plot(s.inc[i],s.e[i],".",color="black")
  #  plt.text(s.inc[i],s.e[i],s.code[i])    

plt.xlabel("Inclination (deg)")
plt.ylabel("Eccentricity")
plt.title("MAARSY meteoroid distribution")
#cb=plt.colorbar()
#cb.set_label(r"Count ($\log_{10}$)")
plt.tight_layout()
plt.savefig("density2.png",dpi=300)
plt.show()

plt.figure(figsize=(2*6.4*1.414,2*6.4))
plt.subplot(111)

#plt.subplot(224)
MFm=n.max(MF,axis=(0,1,4))
plt.pcolormesh(pars[3],pars[2],n.log10(MFm+1),cmap=cmap)
names={}
for i in range(len(s.a)):
    if ((s.code[i] in names.keys()) and (names[s.code[i]] < 3)) or (s.code[i] not in names.keys()):
        if n.isnan(s.om[i]) != True and n.isnan(s.inc[i])!= True:
            plt.plot(s.om[i],s.inc[i],".",color="black",markersize=2)
            txt=plt.text(s.om[i],s.inc[i],s.code[i],color="white",fontsize=5)
            # Add a black outline
            txt.set_path_effects([
                path_effects.Stroke(linewidth=3, foreground='black'),
                path_effects.Normal()
            ])
            if s.code[i] not in names.keys():
                names[s.code[i]]=1
            else:
                names[s.code[i]]+=1
    #            names[s.code[i]]=
    #            names.append(s.code[i])

plt.xlabel("Argument of periapsis (deg)")
plt.ylabel("Inclination (deg)")
plt.title("MAARSY meteoroid distribution")
#cb=plt.colorbar()
#cb.set_label(r"Count ($\log_{10}$)")
plt.tight_layout()
plt.savefig("density3.png",dpi=300)


plt.show()
