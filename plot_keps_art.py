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
if False:
    def plot_orbits(keps):
        # JPL Approximate positions of planets
        planets=[
            {"name":"Mercury","kep":[0.387*pyorb.AU, 0.21, 7.01, 77.46, 48.33, 0]},
            {"name":"Venus","kep":[0.72*pyorb.AU, 0.007, 3.4, 131.6, 76.68, 0]},
            {"name":"Earth","kep":[1.0*pyorb.AU, 0.0167, 0, 102.94, 0, 0]},
            {"name":"Mars","kep":[1.52*pyorb.AU, 0.0934, 1.85, -23.94, 49.56, 0]},
            {"name":"Jupiter","kep":[5.2*pyorb.AU, 0.048, 1.3, 14.73, 100.47, 0]},
            ]
        
        orb=pyorb.Orbit(M0=pyorb.M_sol, degrees=True)
        orb.allocate(200)
        nu=n.linspace(0,360,num=200)
        fig,(ax11,ax12)=plt.subplots(1,2,figsize=(12,6))
        for i in range(keps.shape[0]):
            orb.update(a=keps[i,0],
                    e=keps[i,1],
                    i=keps[i,2],
                    omega=keps[i,3],
                    Omega=keps[i,4],
                    anom=nu)
            ax11.plot(orb.cartesian[0,:]/pyorb.AU,orb.cartesian[1,:]/pyorb.AU,color="black",alpha=0.1)
            ax12.plot(orb.cartesian[0,:]/pyorb.AU,orb.cartesian[2,:]/pyorb.AU,color="black",alpha=0.1)
    #        ax11.scatter(orb.cartesian[0,:]/pyorb.AU,orb.cartesian[1,:]/pyorb.AU,c=color,vmin=0,vmax=72,alpha=0.5,s=1)
    #       ax12.scatter(orb.cartesian[0,:]/pyorb.AU,orb.cartesian[2,:]/pyorb.AU,c=color,vmin=0,vmax=72,alpha=0.5,s=1)

        for i in range(len(planets)):
            pkeps=planets[i]["kep"]
            orb.update(a=pkeps[0],
                    e=pkeps[1],
                    i=pkeps[2],
                    omega=pkeps[3],
                    Omega=pkeps[4],
                    anom=nu)
            ax11.plot(orb.cartesian[0,:]/pyorb.AU,orb.cartesian[1,:]/pyorb.AU,color="red",alpha=1.0)
            ax12.plot(orb.cartesian[0,:]/pyorb.AU,orb.cartesian[2,:]/pyorb.AU,color="red",alpha=1.0)
            

        ax11.set_aspect("equal")
        ax11.set_xlabel("x (AU)")
        ax11.set_ylabel("y (AU)")    
        ax12.set_aspect("equal")
        ax12.set_xlabel("x (AU)")
        ax12.set_ylabel("z (AU)")    
        
        plt.show()


def pltkeps(keps,q,bc,rcs,show=True,fname="tmp.png",show_showers=False,a=0.1,s=0.5):

    def on_press(event):
        print('press', event.key)
        sys.stdout.flush()
        if event.key == '1':
            node=event.xdata
            inc=event.ydata
            print(node,inc)
            idx=n.where( (n.abs(keps[:,4]-node) < 5) & (n.abs(keps[:,2]-inc)<5 ))[0]
            kep2cart.plot_orbits(keps[idx,:],bcs=bc[idx],use_bcs=True,alpha=0.1)
        if event.key == '2':
            inc=event.xdata
            ecc=event.ydata
            print(ecc,inc)

            idx=n.where( (n.abs(keps[:,1]-ecc) < 0.1) & (n.abs(keps[:,2]-inc)<5 ))[0]
            kep2cart.plot_orbits(keps[idx,:])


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
            kep2cart.plot_orbits(keps[idx,:])
        if event.key == '8':
            aop=event.xdata
            inc=event.ydata
            idx=n.where( (n.abs(keps[:,2]-inc) < 5) & (n.abs(keps[:,3]-aop)<5))[0]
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
            kep2cart.plot_orbits(keps[idx,:],bcs=bc[idx],use_bcs=True)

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
    plt.figure(figsize=(21,13))
    plt.subplot(231)
    plt.scatter(keps[:,4],keps[:,2],c=q,s=s,vmin=0,vmax=1.1,cmap="turbo",alpha=a)

    if show_showers:
        sidx=n.where(n.abs(sh.Om - Om0)<10)[0]

#        for sii,si in enumerate(sidx):
#            plt.plot([5],[10+sii*5],marker=sii%10,color="white",markersize=10)
#            plt.text(10,10+sii*5,r"%s e %1.2f i %1.2f $\omega$ %1.2f $\Omega$ %1.2f"%(sh.code[si],sh.e[si],sh.inc[si],sh.om[si],sh.Om[si]))
                     
    if show_showers:
        plt.xlim([n.min(keps[:,4]),n.max(keps[:,4])])
    else:   
        plt.xlim([0,360])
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
    plt.scatter(keps[:,3],keps[:,1],c=keps[:,2],vmin=0,vmax=180,s=s,cmap="turbo",alpha=a)
    if show_showers:
        sidx=n.where(n.abs(sh.Om - Om0)<10)[0]
        for si in sidx:
            plt.text(sh.om[si],sh.e[si],r"%s"%(sh.code[si]))

    #plt.colorbar()
    plt.xlim([0,360])
    plt.ylim([0,1.1])

    #plt.ylim([0,1.1])
    #plt.scatter([0.89],[324.4],color="red",label="IAU (photo)")
    #plt.scatter([0.8898],[322.19],color="blue",label="3200 Phaeton")

    plt.ylabel("Eccentricity $e$")
    plt.xlabel("Argument of perioapsis $\omega$ (deg)")
    #plt.ylabel("LoAN $\Omega$ (deg)")                                                                                                                                                  

    plt.subplot(234)
    plt.scatter(keps[:,3],keps[:,2],c=keps[:,1],vmin=0,vmax=1,s=s,cmap="turbo",alpha=a)
    if show_showers:
        sidx=n.where(n.abs(sh.Om - Om0)<10)[0]
        for si in sidx:
            plt.text(sh.om[si],sh.inc[si],r"%s"%(sh.code[si]))

    plt.xlim([0,360])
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
    plt.scatter(keps[:,5],keps[:,2],c=keps[:,1],vmin=0,vmax=1,s=s,cmap="turbo",alpha=a)
    plt.xlim([0,360])
    plt.ylim([0,180])

    plt.ylabel("Inclination (deg)")
    plt.xlabel(r"True anomaly $\nu$ (deg)")
    #plt.colorbar()
    plt.subplot(236)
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
               

#from sklearn.cluster import DBSCAN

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



#gidx=n.arange(len(t0s))
#gidx=n.where(kep_std[:,1]<0.1)[0]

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
    shower="GEM"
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


#plot_iau_showers()
custom_shower()
#exit(0)

exit(0)
