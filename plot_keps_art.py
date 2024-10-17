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
sh=sl.iau_showers()

def pltkeps(keps,q,
            bc=None,
            rcs=None,
            cn=None,
            N=None,
            dE=None,show_dE=False,show_N=False,
            show_cn=False,show=True,fname="tmp.png",t0=None,show_t0=False,
            show_showers=False,a=0.1,s=0.5):

    def on_press(event):
        print('press', event.key)
        sys.stdout.flush()
        if event.key == '1':
            node=event.xdata
            inc=event.ydata
            print(node,inc)
            idx=n.where( (n.abs(keps[:,4]-node) < 5) & (n.abs(keps[:,2]-inc)<5 ))[0]
            kep2cart.plot_orbits(keps[idx,:],alpha=0.1)
        if event.key == '2':
            inc=event.xdata
            ecc=event.ydata
            print(ecc,inc)

            idx=n.where( (n.abs(keps[:,1]-ecc) < 0.1) & (n.abs(keps[:,2]-inc)<5 ))[0]
            kep2cart.plot_orbits(keps[idx,:],alpha=0.1)


        if event.key == '7':
            node=event.xdata
            inc=event.ydata
            idx=n.where( (n.abs(keps[:,4]-node) < 5) & (n.abs(keps[:,2]-inc)<5 ))[0]
            kep2cart.plot_orbits(keps[idx,:],bcs=bc[idx],use_bcs=True,alpha=0.1)      
        if event.key == 'u':
            node=event.xdata
            inc=event.ydata
            idx=n.where( (n.abs(keps[:,4]-node) < 5) & (n.abs(keps[:,2]-inc)<5 ))[0]
            kep2cart.plot_orbits(keps[idx,:],rcs=rcs[idx],use_rcs=True,alpha=0.1)      

        if event.key == '4':
            aop=event.xdata
            inc=event.ydata
            idx=n.where( (n.abs(keps[:,2]-inc) < 5) & (n.abs(keps[:,3]-aop)<5))[0]
            #kep2cart.plot_orbits(keps[idx,:],bc[idx],use_bcs=True,alpha=0.1)
            kep2cart.plot_orbits(keps[idx,:],alpha=0.1)
        if event.key == '8':
            inc=event.xdata
            ecc=event.ydata
            idx=n.where( (n.abs(keps[:,2]-inc) < 5) & (n.abs(keps[:,1]-ecc)<0.1))[0]
            kep2cart.plot_orbits(keps[idx,:],bcs=bc[idx],use_bcs=True)        
    #        kep2cart.plot_orbits(keps[idx,:])
        if event.key == '5':
            nup=event.xdata
            inc=event.ydata
            idx=n.where( (n.abs(keps[:,2]-inc) < 5) & (n.abs(keps[:,5]-nup)<5))[0]
            kep2cart.plot_orbits(keps[idx,:])
        if event.key == '6':
            aop=event.xdata
            qp=event.ydata
            idx=n.where( (n.abs(q-qp) < 0.1) & (n.abs(keps[:,4]-aop)<5))[0]
            kep2cart.plot_orbits(keps[idx,:])

        if event.key == '3':
            omc=event.xdata
            ec=event.ydata
            idx=n.where( (n.abs(keps[:,1]-ec) < 0.1) & (n.abs(omc-keps[:,3])<2 ))[0]
            kep2cart.plot_orbits(keps[idx,:])                

        if event.key == '0':
            # all
            kep2cart.plot_orbits(keps[:,:],use_bcs=True, bcs=bc)                
        
            
    def on_click(event):
        ecc=event.xdata
        inc=event.ydata
        print(ecc,inc)
        idx=n.where( (n.abs(keps[:,1]-ecc) < 0.05) & (n.abs(keps[:,2]-inc)<2 ))[0]
        kep2cart.plot_orbits(keps[idx,:])


    if show_showers:
        s=0.5
        a=1
#    else:
 #       s=0.5
  #      a=0.05


    Om0=n.median(keps[:,4])

    plt.style.use('dark_background')

    aopa=False
    if aopa:
#        band=n.where(n.abs(keps[:,3]-90) <3)[0]
        band=n.arange(keps.shape[0])#where(n.abs(keps[:,3]-90) <3)[0]
        plt.scatter(keps[band,1],pyorb.AU/keps[band,0],c=keps[band,2],vmin=0,vmax=180,s=s,cmap="turbo",alpha=0.1)
        plt.colorbar()
        plt.xlabel("e")
        plt.ylabel("1/a")
        plt.xlim([0,1])
        plt.ylim([0,2])
        plt.show()

        plt.scatter(keps[:,3],keps[:,2],c=pyorb.AU/keps[:,0],vmin=0,vmax=1,s=s,cmap="turbo",alpha=1)
        plt.colorbar()
        plt.xlabel("AoP")
        plt.ylabel("Inclination")

        plt.xlim([0,360])
        plt.ylim([0,180])
        plt.show()

    plt.figure(figsize=(21,13))
    plt.subplot(231)

    if show_t0:
        plt.scatter(t0,keps[:,2],c=q,vmin=0,vmax=1.1,s=s,cmap="turbo",alpha=a)
        plt.xlim([n.min(t0),n.max(t0)])
    elif show_N:
        plt.scatter(keps[:,4],keps[:,2],c=n.log10(N),vmin=0,vmax=2,s=s,cmap="turbo",alpha=a)
        plt.xlim([0,360])
    elif show_dE:
        plt.scatter(keps[:,4],keps[:,2],c=n.log10(dE),vmin=-3,vmax=0,s=s,cmap="turbo",alpha=a)
        plt.xlim([0,360])
    else:
        plt.scatter(keps[:,4],keps[:,2],c=q,s=s,vmin=0,vmax=1.1,cmap="turbo",alpha=a)
        plt.xlim([0,360])

    if show_showers:
        sidx=n.where(n.abs(sh.Om - Om0)<10)[0]

#        for sii,si in enumerate(sidx):
#            plt.plot([5],[10+sii*5],marker=sii%10,color="white",markersize=10)
#            plt.text(10,10+sii*5,r"%s e %1.2f i %1.2f $\omega$ %1.2f $\Omega$ %1.2f"%(sh.code[si],sh.e[si],sh.inc[si],sh.om[si],sh.Om[si]))
                     
  #  if show_showers:
 #       plt.xlim([n.min(keps[:,4]),n.max(keps[:,4])])
#    else:   
    plt.ylim([0,180])

    #plt.title("Color=LoAN")
    #cb=plt.colorbar()
    #cb.set_label("Perihelion (AU)")
    plt.ylabel("Inclination $i$ (deg)")
    plt.xlabel("Longitude of Ascending Node $\Omega$ (deg)")
    #plt.scatter([1.36*(1-0.89)],[0.89],color="red",label="IAU (photo)")
    #plt.scatter([1.36*(1-0.8898)],[0.8898],color="blue",label="3200 Phaeton")

    #q=keps[:,0]*(1-keps[:,1])/c.au                                                                                                                                                     
    # qiau=1.36*(1-0.89)                                                                                                                                                                
    # qphaeton=1.36*(1-0.8898)                                                                                                                                                          

    plt.subplot(232)
    if show_N:
        plt.scatter(keps[:,2],keps[:,1],c=n.log10(N),vmin=0,vmax=2,s=s,cmap="turbo",alpha=a)
    elif show_dE:
        plt.scatter(keps[:,2],keps[:,1],c=n.log10(dE),vmin=-3,vmax=0,s=s,cmap="turbo",alpha=a)
    else:
        plt.scatter(keps[:,2],keps[:,1],c=keps[:,5],vmin=0,vmax=360,s=s,cmap="hsv",alpha=a)

    if show_showers:
        sidx=n.where(n.abs(sh.Om - Om0)<10)[0]
        for si in sidx:
            plt.text(sh.inc[si],sh.e[si],r"%s"%(sh.code[si]))
            
    plt.xlim([0,180])
    plt.ylim([0,1.1])

    plt.ylabel("Eccentricity $e$")
    plt.xlabel("Inclination $i$ (deg)")

    plt.subplot(233)
#    plt.scatter(keps[:,3],keps[:,1],c=keps[:,2],vmin=0,vmax=180,s=s,cmap="turbo",alpha=a)
    # doubled
    doubled=False
    if doubled:
        plt.scatter(keps[:,3],keps[:,1],c=keps[:,2],vmin=0,vmax=180,s=s,cmap="turbo",alpha=a)
        plt.scatter(keps[:,3]+360,keps[:,1],c=keps[:,2],vmin=0,vmax=180,s=s,cmap="turbo",alpha=a)
        plt.xlim([0,720])
        plt.ylim([0,1.1])
    elif show_N:
        plt.scatter(keps[:,3],keps[:,1],c=n.log10(N),vmin=0,vmax=5,s=s,cmap="turbo",alpha=a)
        plt.ylim([0,1.1])
        plt.xlim([0,360])
    elif show_dE:
        plt.scatter(keps[:,3],keps[:,1],c=n.log10(dE),vmin=-3,vmax=0,s=s,cmap="turbo",alpha=a)
        plt.ylim([0,1.1])
        plt.xlim([0,360])
    else:
        plt.scatter(keps[:,3],keps[:,1],c=keps[:,2],vmin=0,vmax=180,s=s,cmap="turbo",alpha=a)
        #plt.colorbar()
        plt.xlim([0,360])
        plt.ylim([0,1.1])

    if show_showers:
        sidx=n.where(n.abs(sh.Om - Om0)<10)[0]
        for si in sidx:
            plt.text(sh.om[si],sh.e[si],r"%s"%(sh.code[si]))


    #plt.ylim([0,1.1])
    #plt.scatter([0.89],[324.4],color="red",label="IAU (photo)")
    #plt.scatter([0.8898],[322.19],color="blue",label="3200 Phaeton")

    plt.ylabel("Eccentricity $e$")
    plt.xlabel("Argument of perioapsis $\omega$ (deg)")
    #plt.ylabel("LoAN $\Omega$ (deg)")                                                                                                                                                  

    plt.subplot(234)
    if show_cn:
        plt.scatter(keps[:,3],keps[:,2],c=cn,s=s,cmap="prism",alpha=1)
        plt.xlim([0,360])
    elif show_N:
        plt.scatter(keps[:,3],keps[:,2],c=n.log10(N),vmin=0,vmax=5,s=s,cmap="turbo",alpha=a)
    elif show_dE:
        plt.scatter(keps[:,3],keps[:,2],c=n.log10(dE),vmin=-3,vmax=0,s=s,cmap="turbo",alpha=a)
    else:
        #plt.scatter(keps[:,3],keps[:,2],c=keps[:,1],vmin=0,vmax=1,s=s,cmap="turbo",alpha=a)
        plt.scatter(keps[:,3],keps[:,2],c=c.au/keps[:,0],vmin=0,vmax=1,s=s,cmap="turbo",alpha=a)
        plt.xlim([0,360])

    if show_showers:
        sidx=n.where(n.abs(sh.Om - Om0)<10)[0]
        for si in sidx:
            plt.text(sh.om[si],sh.inc[si],r"%s"%(sh.code[si]))

    plt.ylim([0,180])

    #plt.colorbar()
    #plt.scatter([23.7],[1.36*(1-0.89)],color="red",label="IAU (photo)")
    #plt.scatter([22.24],[1.36*(1-0.8898)],color="blue",label="3200 Phaeton")

    #plt.scatter([0.89],[23.7],color="red",label="IAU (photo)")                                                                                                                         
    #plt.scatter([0.8898],[22.24],color="blue",label="IAU (photo)")                                                                                                                     
    plt.xlabel("Argument of periapsis $\omega$ (deg)")
    plt.ylabel("Inclination $i$ (deg)")
    #plt.ylim([0,1.1])

    plt.subplot(235)
    if show_N:     
        plt.scatter(keps[:,5],keps[:,2],c=n.log10(N),vmin=0,vmax=2,s=s,cmap="turbo",alpha=a)
    elif show_dE:
        plt.scatter(keps[:,5],keps[:,2],c=n.log10(dE),vmin=-3,vmax=0,s=s,cmap="turbo",alpha=a)
    else:
        plt.scatter(keps[:,5],keps[:,2],c=keps[:,1],vmin=0,vmax=1,s=s,cmap="turbo",alpha=a)

    plt.xlim([0,360])
    plt.ylim([0,180])

    plt.ylabel("Inclination (deg)")
    plt.xlabel(r"True anomaly $\nu$ (deg)")
    #plt.colorbar()
    plt.subplot(236)
    if show_cn:
        plt.scatter(keps[:,4],q,c=cn,s=s,cmap="prism",alpha=1)
    elif show_N:
        plt.scatter(keps[:,4],q,c=n.log10(N),s=s,vmin=0,vmax=2,cmap="turbo",alpha=a)

    elif show_dE:
        plt.scatter(keps[:,4],q,c=n.log10(dE),s=s,vmin=-3,vmax=0,cmap="turbo",alpha=a)

    else:
        #ri=n.arange(keps.shape[0])
        #show_spooky_feature=False
        #if show_spooky_feature:
        #    ri=n.where(keps[:,2]>140)[0]
        plt.scatter(keps[:,4],q,c=keps[:,2],s=s,vmin=0,vmax=180,cmap="turbo",alpha=a)
    plt.ylabel("Perihelion $q$ (AU)")
    plt.ylim([0,1.1])
    if show_showers:
        plt.xlim([n.min(keps[:,4]),n.max(keps[:,4])])
    else:   
        plt.xlim([0,360])

#    plt.xlim([0,360])

    plt.xlabel("LoAN $\Omega$ (deg)")
    #plt.colorbar()
    plt.tight_layout()
    #plt.connect('button_press_event',on_click)
    if show:
        plt.connect('key_press_event',on_press)
        plt.show()
    else:
        plt.savefig(fname,dpi=150)
        plt.close()
        plt.clf()

    plot720=False
    if plot720:
        plt.scatter(keps[:,3],keps[:,1],c=keps[:,2],vmin=0,vmax=180,s=s,cmap="turbo",alpha=a)
        plt.scatter([-2,-2],[-1,-1],c=[0,180],vmin=0,vmax=180,s=s,cmap="turbo",alpha=1)
        cb=plt.colorbar()
        cb.set_label("Inclination (deg)")
        plt.scatter(keps[:,3]+360,keps[:,1],c=keps[:,2],vmin=0,vmax=180,s=s,cmap="turbo",alpha=a)
        plt.ylabel("Eccentricity $e$")
        plt.xlabel("Argument of perioapsis $\omega$ (deg)")
        plt.xlim([0,720])
        plt.ylim([0,1.1])
        plt.show()

    plot_om_i=False
    if plot_om_i:
        plt.scatter(keps[:,3],keps[:,2],c=keps[:,1],vmin=0,vmax=1,s=s,cmap="turbo",alpha=a)
        plt.scatter([-1,-1],[-1,-1],c=[0,1],vmin=0,vmax=1,cmap="turbo",alpha=1)
        cb=plt.colorbar()
        cb.set_label("Eccentricity")
        plt.xlim([0,360])
        plt.ylim([0,180])
        plt.xlabel("Argument of periapsis $\omega$ (deg)")
        plt.ylabel("Inclination $i$ (deg)") 
        plt.show()



def pltkeps2(keps,col,vmin,vmax,a=0.1,s=0.5,cmap="turbo"):


    def on_press(event):
        print('press', event.key)
        sys.stdout.flush()
        if event.key == '1':
            node=event.xdata
            inc=event.ydata
            print(node,inc)
            idx=n.where( (n.abs(keps[:,4]-node) < 5) & (n.abs(keps[:,2]-inc)<5 ))[0]
            kep2cart.plot_orbits(keps[idx,:],alpha=0.1)
        if event.key == '2':
            inc=event.xdata
            ecc=event.ydata
            print(ecc,inc)

            idx=n.where( (n.abs(keps[:,1]-ecc) < 0.1) & (n.abs(keps[:,2]-inc)<5 ))[0]
            kep2cart.plot_orbits(keps[idx,:],alpha=0.1)

        if event.key == '4':
            aop=event.xdata
            inc=event.ydata
            idx=n.where( (n.abs(keps[:,2]-inc) < 5) & (n.abs(keps[:,3]-aop)<5))[0]
            kep2cart.plot_orbits(keps[idx,:],alpha=0.1)
        if event.key == '5':
            nup=event.xdata
            inc=event.ydata
            idx=n.where( (n.abs(keps[:,2]-inc) < 5) & (n.abs(keps[:,5]-nup)<5))[0]
            kep2cart.plot_orbits(keps[idx,:])
        if event.key == '6':
            aop=event.xdata
            qp=event.ydata
            idx=n.where( (n.abs(q-qp) < 0.1) & (n.abs(keps[:,4]-aop)<5))[0]
            kep2cart.plot_orbits(keps[idx,:])
        if event.key == '3':
            omc=event.xdata
            ec=event.ydata
            idx=n.where( (n.abs(keps[:,1]-ec) < 0.1) & (n.abs(omc-keps[:,3])<2 ))[0]
            kep2cart.plot_orbits(keps[idx,:])                

    
    q=keps[:,0]*(1-keps[:,1])/c.au
    plt.style.use('dark_background')

    plt.figure(figsize=(21,13))
    plt.subplot(231)

    plt.scatter(keps[:,4],keps[:,2],c=col,s=s,vmin=vmin,vmax=vmax,cmap=cmap,alpha=a)
    plt.xlim([0,360])
    plt.ylim([0,180])

    plt.ylabel("Inclination $i$ (deg)")
    plt.xlabel("Longitude of Ascending Node $\Omega$ (deg)")
    
    plt.subplot(232)
    plt.scatter(keps[:,2],keps[:,1],c=col,vmin=vmin,vmax=vmax,s=s,cmap=cmap,alpha=a)
    plt.xlim([0,180])
    plt.ylim([0,1.1])
    plt.ylabel("Eccentricity $e$")
    plt.xlabel("Inclination $i$ (deg)")

    plt.subplot(233)
    plt.scatter(keps[:,2],n.log10(c.au/keps[:,0]),c=col,vmin=vmin,vmax=vmax,s=s,cmap=cmap,alpha=a)
    plt.xlim([0,180])
    plt.ylim([-2,0.5])
    plt.ylabel(r"Inverse semi-major axis $\log_{10}(1/a)$")
    plt.xlabel("Inclination (deg)")

    plt.subplot(234)
    plt.scatter(keps[:,3],keps[:,2],c=col,vmin=vmin,vmax=vmax,s=s,cmap=cmap,alpha=a)
    plt.xlim([0,360])
    plt.ylim([0,180])
    plt.xlabel("Argument of periapsis $\omega$ (deg)")
    plt.ylabel("Inclination $i$ (deg)")


    plt.subplot(235)
    plt.scatter(keps[:,4],keps[:,3],c=col,vmin=vmin,vmax=vmax,s=s,cmap=cmap,alpha=a)
    plt.xlim([0,360])
    plt.ylim([0,360])
    plt.ylabel("Argument of periapsis (deg)")
    plt.xlabel(r"Longitude of the ascending node $\Omega$ (deg)")

    plt.subplot(236)
    plt.scatter(keps[:,4],q,c=col,s=s,vmin=vmin,vmax=vmax,cmap=cmap,alpha=a)
    plt.ylabel("Perihelion $q$ (AU)")
    plt.ylim([0,1.1])
    plt.xlim([0,360])
    plt.xlabel("LoAN $\Omega$ (deg)")
    plt.tight_layout()
    plt.connect('key_press_event',on_press)    
    plt.show()


def pltkeps3(keps,col,vmin,vmax,a=0.1,s=0.5,name="Jupiter"):
    q=keps[:,0]*(1-keps[:,1])/c.au
    plt.style.use('dark_background')

    plt.figure()
    plt.scatter(keps[:,3],keps[:,1],c=col,vmin=vmin,vmax=vmax,s=s,cmap="turbo",alpha=a)
    cb=plt.colorbar()
#    cb.set_label("%s close encounter distance (Hill spheres)"%(name))
    plt.xlim([0,360])
    plt.ylim([0,1.1])
    plt.ylabel("Eccentricity $e$")
    plt.xlabel("Argument of perioapsis $\omega$ (deg)")
    plt.tight_layout()
    plt.show()
    
               

#from sklearn.cluster import DBSCAN

def shower_search(keps0,q0):
    keps=n.copy(keps0)
    keps[:,0]=q0
    Oms=n.linspace(0,360,num=2*36)
    incs=n.linspace(0,180,num=2*18)
    es=n.linspace(0,1,num=2*10)
    oms=n.linspace(0,360,num=2*36)
    nus=n.linspace(0,360,num=2*36)
    qs=n.linspace(0,1,num=2*10)

    nOm=len(Oms)
    nincs=len(incs)
    nes=len(es)
    noms=len(oms)
    nnus=len(nus)
    nqs=len(qs)
 

    #C = n.zeros([nOm,nincs,nes,noms,nnus,nqs],dtype=n.float32)
    C=[]
    Omi=[]
    inci=[]
    esi=[]
    omi=[]
    nui=[]
    qi=[]
    for i in range(nOm):
        i1=n.where( n.abs(n.angle(n.exp(1j*n.pi*keps[:,4]/180)*n.exp(-1j*n.pi*Oms[i]/180))) < n.pi*5/180 )[0]
        print(len(i1))
        if len(i1) == 0:
            continue
        keps1 = keps[i1,:]
        for j in range(nincs):

            i2 = n.where( n.abs(n.angle(n.exp(1j*n.pi*keps1[:,2]/180)*n.exp(-1j*n.pi*incs[j]/180))) < n.pi*5/180 )[0]
            print(len(i1),len(i2))

            if len(i2) == 0:
                continue
            keps2 = keps1[i2,:]

            for k in range(nes):

                i3 = n.where( n.abs(keps2[:,1]-es[k]) < 0.1)[0]

                if len(i3) == 0:
                    continue
                keps3 = keps2[i3,:]

                for l in range(noms):

                    i4 = n.where( n.abs(n.angle(n.exp(1j*n.pi*keps3[:,3]/180)*n.exp(-1j*n.pi*oms[l]/180))) < n.pi*5/180 )[0]

                    if len(i4) == 0:
                        continue

                    keps4 = keps3[i4,:]
                    for m in range(nnus):

                        i5 = n.where( n.abs(n.angle(n.exp(1j*n.pi*keps4[:,5]/180)*n.exp(-1j*n.pi*nus[m]/180))) < n.pi*5/180.0 )[0]
                        if len(i5) == 0:
                            continue
                        keps5=keps4[i5,:]
                        for oi in range(nqs):
                            i6 = n.where( n.abs(keps5[:,0]-qs[oi]) < 0.1 )[0]
                            print("%d %d %d %d %d %d"%(len(i1),len(i2),len(i3),len(i4),len(i5),len(i6)))
                            
                            if len(i6) == 0:
                                continue
                            if len(i6) > 15:
                                C.append(len(i6))
                                Omi.append(i)
                                inci.append(j)
                                esi.append(k)
                                omi.append(l)
                                nui.append(m)
                                qi.append(oi)
                                #[i,j,k,l,m,oi]=len(i6)
    ho=h5py.File("counts.h5","w")
    ho["C"]=C
    ho["Omi"]=Omi
    ho["inci"]=inci
    ho["esi"]=esi
    ho["omi"]=omi
    ho["nui"]=nui
    ho["qi"]=qi

    ho["Oms"]=Oms
    ho["incs"]=incs
    ho["es"]=es
    ho["oms"]=oms
    ho["nus"]=nus
    ho["qs"]=qs

    ho.close()


def plot_autoshowers(keps,q,bc,rcs,threshold=40):

    h=h5py.File("counts.h5","r")
    C=h["C"][()]
    Oms=h["Oms"][()]
    incs=h["incs"][()]
    es=h["es"][()]
    oms=h["oms"][()]
    nus=h["nus"][()]
    qs=h["qs"][()]
    Omi=h["Omi"][()]
    inci=h["inci"][()]
    esi=h["esi"][()]
    omi=h["omi"][()]
    nui=h["nui"][()]
    qi=h["qi"][()]

    idx=n.where(C>threshold)[0]
    nidx=len(idx)
    print(nidx)
    sidx=n.array([],dtype=n.int64)
    for i in range(nidx):
        print(C[idx[i]])
        ii=idx[i]
        gidx = n.where( (n.abs(q-qs[qi[ii]])<0.1) &
                        (n.abs(n.angle(n.exp(1j*n.pi*keps[:,5]/180)*n.exp(-1j*n.pi*nus[nui[ii]]/180))) < n.pi*5/180.0) &
                        (n.abs(n.angle(n.exp(1j*n.pi*keps[:,3]/180)*n.exp(-1j*n.pi*oms[omi[ii]]/180))) < n.pi*5/180.0) &
                        (n.abs(keps[:,1]-es[esi[ii]])<0.1) &
                        (n.abs(n.angle(n.exp(1j*n.pi*keps[:,2]/180)*n.exp(-1j*n.pi*incs[inci[ii]]/180))) < n.pi*5/180.0) &
                        (n.abs(n.angle(n.exp(1j*n.pi*keps[:,4]/180)*n.exp(-1j*n.pi*Oms[Omi[ii]]/180))) < n.pi*5/180.0) )[0]
        mk=n.mean(keps[gidx,:],axis=0)
        mq=n.mean(q[gidx])
        shi=sh.find(mq,mk[1],mk[2],mk[3],mk[4])
        if n.abs(sh.Om[shi]-mk[4]) > 10:
            print("potentially a new shower. does not fit any established shower.")
        print("best %s q %1.2f %1.2f e %1.2f %1.2f i %1.2f %1.2f om %1.2f %1.2f Om %1.2f %1.2f"%(sh.code[shi],sh.q[shi],mq,mk[1],sh.e[shi],mk[2],sh.inc[shi],mk[3],sh.om[shi],mk[4],sh.Om[shi]))
        sidx=n.unique(n.concatenate((sidx,gidx)))
    pltkeps(keps[sidx,:],q[sidx],bc[sidx],rcs[sidx],show=True,a=0.5,s=0.5)
    kep2cart.plot_orbits(keps[sidx,:])

    h.close()

def plot_iau_showers():
    s=0.5
    a=0.5

    for ni in range(len(sh.name)):
        print(sh.code[ni])
        ethis=sh.e[ni]
        if sh.e[ni] > 1.0:
            ethis=0.99
        print("%s %1.2f %1.2f %1.2f %1.2f"%(sh.code[ni],ethis,sh.inc[ni],sh.om[ni],sh.Om[ni]))
        gidx = n.where( (keps[:,1]>(ethis-0.2)) &
                        (keps[:,1]<(ethis+0.2)) &
                        (keps[:,2]>(sh.inc[ni]-10)) & 
                        (keps[:,2]<(sh.inc[ni]+10)) &
                        (keps[:,3]>(sh.om[ni]-10)) &
                        (keps[:,3]<(sh.om[ni]+10)) &
                        (keps[:,4]>(sh.Om[ni]-10)) &
                        (keps[:,4]<(sh.Om[ni]+10)) &
                        (q>(sh.q[ni]-0.2)) &
                        (q<(sh.q[ni]+0.2))  
                        )[0]
        print(len(gidx))
        pltkeps(keps[gidx,:],q[gidx],bc[gidx],rcs[gidx],show=True,show_showers=False,a=a,s=s)

def custom_shower():
    global keps, q, bc, rcs
    a=0.1
    s=0.5
    shower=None
    gidx=n.arange(keps.shape[0])
    if shower=="GEM":
        print("Geminids")
        # geminids
        gidx = n.where( (keps[:,2]>5) &
                        (keps[:,2]<45) &
                        (keps[:,1]>0.7) & 
                        (keps[:,1]<0.99) &
                        (keps[:,3]>300) &
                        (keps[:,3]<350) &
                        (keps[:,5]>150) &
                        (keps[:,5]<250) &
                        (keps[:,4]>224) &
                        (keps[:,4]<274) &
                        (q>0.05) &
                        (q<0.3)  
                        )[0]
    elif shower=="ETAORI":
        print("Selecting P/Halley showers: ETA & ORI")
        # eta aquarids
        gidx = n.where( (keps[:,4]>8) &
                        (keps[:,4]<70) &
                        (keps[:,2]>150) & 
                        (keps[:,2]<175) &
                        (keps[:,1]>0.68) &
                        (keps[:,1]<1.0) &
                        (keps[:,3]>50) &
                        (keps[:,3]<113) &
                        (q<0.73) &
                        (q>0.31)
                        )[0]
    elif shower=="ETA":
        print("Selecting P/Halley showers: ETA")
        # eta aquarids
        gidx = n.where( (keps[:,4]>37.5) &
                        (keps[:,4]<70) &
                        (keps[:,2]>150) & 
                        (keps[:,2]<175) &
                        (keps[:,1]>0.68) &
                        (keps[:,1]<1.0) &
                        (keps[:,3]>50) &
                        (keps[:,3]<113) &
                        (q<0.73) &
                        (q>0.31)
                        )[0]
    elif shower=="ORI":
        print("Selecting P/Halley shower: ORI")
        # eta aquarids
        gidx = n.where( (keps[:,4]>8) &
                        (keps[:,4]<37.5) &
                        (keps[:,2]>150) & 
                        (keps[:,2]<175) &
                        (keps[:,1]>0.68) &
                        (keps[:,1]<1.0) &
                        (keps[:,3]>50) &
                        (keps[:,3]<113) &
                        (q<0.73) &
                        (q>0.31)
                        )[0]    
    elif shower=="PER":
        print("Selecting Perseids")
        gidx = n.where( (keps[:,4]>120) &
                        (keps[:,4]<154) &
                        (keps[:,2]>90) & 
                        (keps[:,2]<133) &
                        (keps[:,5]>0) & 
                        (keps[:,5]<63) & 
                        (keps[:,1]>0.78) &
                        (keps[:,1]<1.0) 
                    # (keps[:,3]>50) &
                    # (keps[:,3]<113) &
                    # (q<0.73) &
                    # (q>0.31)
                        )[0]
    elif shower=="NEW":
        print("Selecting New")
        gidx = n.where( (keps[:,4]>0) &
                        (keps[:,4]<60) &
                        (keps[:,2]>50) & 
                        (keps[:,2]<90) &
                        (keps[:,3]>100) & 
                        (keps[:,3]<210) &
                        (q>0.6) &  
                        (keps[:,5]>0) & 
                        (keps[:,5]<77) &  
                        (keps[:,1]>0.5) & 
                        (keps[:,1]<1)  

    #                  (keps[:,1]>0.78) &
    #                 (keps[:,1]<1.0) 
                    # (keps[:,3]>50) &
                    # (keps[:,3]<113) &
                    # (q<0.73) &
                    # (q>0.31)
                        )[0]
    elif shower=="ZPE":
        print("Selecting zeta Perseids")
        gidx = n.where( (keps[:,4]>59) &
                        (keps[:,4]<100) &
                        (keps[:,2]>10) & 
                        (keps[:,2]<40) &
                        (keps[:,3]>6) & 
                        (keps[:,3]<64) &
                        (q<0.2) &
                        (q>0)
                        )[0]
    elif shower=="NOO":
        print("Selecting November Orionids")
        gidx = n.where( (keps[:,4]>44) &
                        (keps[:,4]<100) &
                        (keps[:,2]>10) & 
                        (keps[:,2]<40) &
                        (keps[:,3]>126) & 
                        (keps[:,3]<171) &
                        (q<0.3) &
                        (q>0)
                        )[0]
    elif shower=="LYR":
        print("Selecting April Lyrids")
        gidx = n.where( (keps[:,4]>29) &
                        (keps[:,4]<35) &
                        (keps[:,2]>75) & 
                        (keps[:,2]<85) &
                        (keps[:,3]>200) & 
                        (keps[:,3]<220) &
                        (q<0.3) &
                        (q>0)
                        )[0]

    print("number of meteors %d"%(len(gidx)))
    pltkeps(keps[gidx,:],q[gidx],bc[gidx],rcs[gidx],show=True,show_showers=False,a=a,s=s)


def animation_frames():
    global keps, q, bc, rcs
    from mpi4py import MPI
    comm = MPI.COMM_WORLD
    size = comm.Get_size()
    rank = comm.Get_rank()
    #pltkeps(keps,q,show=True)
    fr=0
    for i in range(rank,360,size):
        print(i)
        for j in range(10):
            Om=i+j/10.0
            tidx=n.random.permutation(n.where( (n.abs(n.angle(n.exp(1j*n.pi*keps[:,4]/180)*n.exp(-1j*n.pi*Om/180))) < n.pi*0.5/180.0))[0])
            #pltkeps(keps[tidx,:],q[tidx],show=False,show_showers=True,fname="om%03d.png"%(i))
            kep2cart.plot_orbits(keps[tidx,:],use_inc=True,savefig=True,fname="orb%04d.png"%(i*10+j),alpha=0.05)  
            fr+=1

if __name__ == "__main__":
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





    #plot_iau_showers()
    custom_shower()

    #shower_search(keps,q)

    #plot_autoshowers(keps,q,bc,rcs,threshold=50)


    #gidx=n.arange(len(t0s))
    #gidx=n.where(kep_std[:,1]<0.1)[0]

    #exit(0)

    exit(0)
