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

import kep2cart
import pyorb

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
gidx=n.where(kep_std[:,1]<0.1)[0]
s=2
a=1

gidx = n.where( (keps[:,2]>15) &
                (keps[:,2]<32) &
                (keps[:,1]>0.7) & 
                (keps[:,1]<0.9) &
                (keps[:,3]>300) &
                (keps[:,3]<350) &
                (keps[:,5]>190) &
                (keps[:,5]<240) &
                (q>0.09) &
                (q<0.2)  
                )[0]

print(len(gidx))

t0s=t0s[gidx]
keps=keps[gidx,:]
kep_std=kep_std[gidx,:]
bc=bc[gidx]
rcs=rcs[gidx]
vels=vels[gidx]
h0=h0[gidx]
fn=fn[gidx]
path_length=path_length[gidx]
q=q[gidx]


#plot_orbits(keps[0:10,:])

if False:
    # vel, h0, inclination!!!
    plt.scatter(vels,h0,c=keps[:,2],cmap="turbo",s=1)
    plt.colorbar()
    plt.show()

if False:
    plt.scatter(kep_std[:,0]/c.au,kep_std[:,1],c=path_length)
    plt.xlim([0,2])
    plt.colorbar()
    plt.show()
    plt.scatter(kep_std[:,0]/c.au,kep_std[:,1],c=vels)
    plt.xlim([0,2])
    plt.colorbar()
    plt.show()
    plt.scatter(kep_std[:,0]/c.au,kep_std[:,1],c=rcs)
    plt.xlim([0,2])
    plt.colorbar()
    plt.show()
if False:
    iidx=n.where(keps[:,1]-2*kep_std[:,1] > 1.0)[0]
    for i in iidx:
        os.system("feh %s*best_fit.png"%(fn[i].decode("utf-8")))
    print(iidx)



def on_press(event):
    print('press', event.key)
    sys.stdout.flush()
    if event.key == '1':
        node=event.xdata
        inc=event.ydata
        print(node,inc)
        idx=n.where( (n.abs(keps[:,4]-node) < 5) & (n.abs(keps[:,2]-inc)<5 ))[0]
        kep2cart.plot_orbits(keps[idx,:])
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

    
        
def on_click(event):
    ecc=event.xdata
    inc=event.ydata
    print(ecc,inc)
    idx=n.where( (n.abs(keps[:,1]-ecc) < 0.05) & (n.abs(keps[:,2]-inc)<2 ))[0]
    kep2cart.plot_orbits(keps[idx,:])

def inc():
    plt.subplot(231)
    plt.scatter(q,keps[:,1],c=keps[:,2],s=0.1,cmap="turbo",alpha=a)
    plt.title("Color=inclination")
    plt.colorbar()
    plt.ylabel("Eccentricity $e$")
    plt.xlabel("Perihelion $q$ (AU)")
    plt.scatter([1.36*(1-0.89)],[0.89],color="red",label="IAU (photo)")
    plt.scatter([1.36*(1-0.8898)],[0.8898],color="blue",label="3200 Phaeton")
    #q=keps[:,0]*(1-keps[:,1])/c.au
    # qiau=1.36*(1-0.89)
    # qphaeton=1.36*(1-0.8898)

    plt.subplot(232)
    plt.scatter(keps[:,1],keps[:,2],c=keps[:,2],s=0.1,cmap="turbo",alpha=a)
    plt.colorbar()
    plt.scatter([0.89],[23.7],color="red",label="IAU (photo)")
    plt.scatter([0.8898],[22.24],color="blue",label="IAU (photo)")
    plt.xlabel("Eccentricity $e$")
    plt.ylabel("Inclination $i$ (deg)")

    plt.subplot(233)
    plt.scatter(keps[:,1],keps[:,3],c=keps[:,2],s=0.1,cmap="turbo",alpha=a)
    plt.colorbar()
    plt.scatter([0.89],[324.4],color="red",label="IAU (photo)")
    plt.scatter([0.8898],[322.19],color="blue",label="3200 Phaeton")

    plt.xlabel("Eccentricity $e$")
    plt.ylabel("Argument of perioapsis $\omega$ (deg)")
    #plt.ylabel("LoAN $\Omega$ (deg)")

    plt.subplot(234)
    plt.scatter(keps[:,2],q,c=keps[:,2],s=0.1,cmap="turbo",alpha=a)
    plt.colorbar()
    plt.scatter([23.7],[1.36*(1-0.89)],color="red",label="IAU (photo)")
    plt.scatter([22.24],[1.36*(1-0.8898)],color="blue",label="3200 Phaeton")

    #plt.scatter([0.89],[23.7],color="red",label="IAU (photo)")
    #plt.scatter([0.8898],[22.24],color="blue",label="IAU (photo)")
    plt.ylabel("Perihelion $q$ (AU)")
    plt.xlabel("Inclination $i$ (deg)")

    plt.subplot(235)
    plt.scatter(keps[:,5],q,c=keps[:,2],s=0.1,cmap="turbo",alpha=a)
    plt.ylabel("Perihelion $q$ (AU)")
    plt.xlabel(r"True anomaly $\nu$ (deg)")
    plt.colorbar()
    plt.subplot(236)
    plt.scatter(keps[:,4],q,c=keps[:,2],s=0.1,cmap="turbo",alpha=a)
    plt.ylabel("Perihelion $q$ (AU)")
    plt.xlabel("LoAN $\Omega$ (deg)")
    plt.colorbar()
    plt.tight_layout()

#    plt.connect('button_press_event',on_click)
    plt.connect('key_press_event',on_press)

    plt.show()


plt.style.use('dark_background')
plt.figure(figsize=(21,13))
plt.subplot(231)
plt.scatter(keps[:,4],keps[:,2],c=q,s=s,vmin=0,vmax=1.1,cmap="turbo",alpha=a)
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
plt.scatter(keps[:,2],keps[:,1],c=keps[:,4],s=s,cmap="hsv",alpha=a)
#cb=plt.colorbar()
#cb.set_label("Node (deg)")
#plt.scatter([0.89],[23.7],color="red",label="IAU (photo)")
#plt.scatter([0.8898],[22.24],color="blue",label="IAU (photo)")
plt.ylabel("Eccentricity $e$")
plt.ylim([0,1.1])
plt.xlabel("Inclination $i$ (deg)")

plt.subplot(233)
plt.scatter(keps[:,3],keps[:,1],c=keps[:,4],s=s,cmap="hsv",alpha=a)
#plt.colorbar()
plt.ylim([0,1.1])
#plt.scatter([0.89],[324.4],color="red",label="IAU (photo)")
#plt.scatter([0.8898],[322.19],color="blue",label="3200 Phaeton")

plt.ylabel("Eccentricity $e$")
plt.xlabel("Argument of perioapsis $\omega$ (deg)")
#plt.ylabel("LoAN $\Omega$ (deg)")                                                                                                                                                  

plt.subplot(234)
plt.scatter(keps[:,3],keps[:,2],c=keps[:,4],s=s,cmap="hsv",alpha=a)
#plt.colorbar()
#plt.scatter([23.7],[1.36*(1-0.89)],color="red",label="IAU (photo)")
#plt.scatter([22.24],[1.36*(1-0.8898)],color="blue",label="3200 Phaeton")

#plt.scatter([0.89],[23.7],color="red",label="IAU (photo)")                                                                                                                         
#plt.scatter([0.8898],[22.24],color="blue",label="IAU (photo)")                                                                                                                     
plt.xlabel("Argument of periapsis $\omega$ (deg)")
plt.ylabel("Inclination $i$ (deg)")
#plt.ylim([0,1.1])

plt.subplot(235)
plt.scatter(keps[:,5],keps[:,2],c=keps[:,4],s=s,cmap="hsv",alpha=a)
plt.ylabel("Inclination (deg)")
plt.xlabel(r"True anomaly $\nu$ (deg)")
#plt.colorbar()
plt.subplot(236)
plt.scatter(keps[:,4],q,c=keps[:,2],s=s,cmap="turbo",alpha=a)
plt.ylabel("Perihelion $q$ (AU)")
plt.ylim([0,1.1])
plt.xlabel("LoAN $\Omega$ (deg)")
#plt.colorbar()
plt.tight_layout()
#plt.connect('button_press_event',on_click)
plt.connect('key_press_event',on_press)
plt.show()
exit(0)

plt.subplot(231)
plt.scatter(q,keps[:,1],c=path_length,s=0.1,cmap="turbo",alpha=a)
plt.ylabel("Eccentricity $e$")
plt.xlabel("Perihelion $q$ (AU)")
plt.colorbar()
plt.title("Path length (km)")
plt.subplot(232)
plt.scatter(keps[:,1],keps[:,2],c=path_length,s=0.1,cmap="turbo",alpha=a)
plt.xlabel("Eccentricity $e$")
plt.ylabel("Inclination $i$ (deg)")
plt.colorbar()
plt.subplot(233)
plt.scatter(keps[:,1],keps[:,3],c=path_length,s=0.1,cmap="turbo",alpha=a)
plt.xlabel("Eccentricity $e$")
plt.ylabel("Argument of perioapsis $\omega$ (deg)")
plt.colorbar()
plt.subplot(234)
plt.scatter(keps[:,2],q,c=path_length,s=0.1,cmap="turbo",alpha=a)
plt.ylabel("Perihelion $q$ (AU)")
plt.xlabel("Inclination $i$ (deg)")
plt.colorbar()
plt.subplot(235)
plt.scatter(keps[:,5],q,c=path_length,s=0.1,cmap="turbo",alpha=a)
plt.ylabel("Perihelion $q$ (AU)")
plt.xlabel(r"True anomaly $\nu$ (deg)")
plt.colorbar()
plt.subplot(236)
plt.scatter(keps[:,4],q,c=path_length,s=0.1,cmap="turbo",alpha=a)
plt.ylabel("Perihelion $q$ (AU)")
plt.xlabel("LoAN $\Omega$ (deg)")
plt.colorbar()
plt.tight_layout()
plt.show()

plt.subplot(231)
plt.scatter(q,keps[:,1],c=h0/1e3,s=0.1,cmap="turbo",alpha=a)
plt.title("Initial height (km)")
plt.ylabel("Eccentricity $e$")
plt.xlabel("Perihelion $q$ (AU)")
plt.colorbar()
plt.subplot(232)
plt.scatter(keps[:,1],keps[:,2],c=h0/1e3,s=0.1,cmap="turbo",alpha=a)
plt.xlim([0,1.1])
plt.xlabel("Eccentricity $e$")
plt.ylabel("Inclination $i$ (deg)")
plt.colorbar()
plt.subplot(233)
plt.scatter(keps[:,1],keps[:,3],c=h0/1e3,s=0.1,cmap="turbo",alpha=a)
plt.xlim([0,1.1])
plt.xlabel("Eccentricity $e$")
plt.ylabel("Argument of perioapsis $\omega$ (deg)")
plt.colorbar()
plt.subplot(234)
plt.scatter(keps[:,2],q,c=h0/1e3,s=0.1,cmap="turbo",alpha=a)
plt.ylabel("Perihelion $q$ (AU)")
plt.xlabel("Inclination $i$ (deg)")
plt.colorbar()
plt.subplot(235)
plt.scatter(keps[:,5],q,c=h0/1e3,s=0.1,cmap="turbo",alpha=a)
plt.ylabel("Perihelion $q$ (AU)")
plt.xlabel(r"True anomaly $\nu$ (deg)")
plt.colorbar()
plt.subplot(236)
plt.scatter(keps[:,4],q,c=h0/1e3,s=0.1,cmap="turbo",alpha=a)
plt.ylabel("Perihelion $q$ (AU)")
plt.xlabel("LoAN $\Omega$ (deg)")
plt.colorbar()
plt.tight_layout()
plt.show()




plt.subplot(231)
plt.scatter(q,keps[:,1],c=bc,vmin=-2,vmax=1,s=0.1,cmap="turbo",alpha=a)
plt.title("Ballistic coefficient log10(kg/m$^2$)")
plt.ylabel("Eccentricity $e$")
plt.xlabel("Perihelion $q$ (AU)")
plt.colorbar()
plt.subplot(232)
plt.scatter(keps[:,1],keps[:,2],c=bc,vmin=-2,vmax=1,s=0.1,cmap="turbo",alpha=a)
plt.xlabel("Eccentricity $e$")
plt.ylabel("Inclination $i$ (deg)")
plt.colorbar()
plt.subplot(233)
plt.scatter(keps[:,1],keps[:,3],c=bc,vmin=-2,vmax=1,s=0.1,cmap="turbo",alpha=a)
plt.xlabel("Eccentricity $e$")
plt.ylabel("Argument of perioapsis $\omega$ (deg)")#plt.ylabel("LoAN $\Omega$ (deg)")
plt.colorbar()
plt.subplot(234)
plt.scatter(keps[:,2],q,c=bc,vmin=-2,vmax=1,s=0.1,cmap="turbo",alpha=a)
plt.ylabel("Perihelion $q$ (AU)")
plt.xlabel("Inclination $i$ (deg)")
plt.colorbar()
plt.subplot(235)
plt.scatter(keps[:,5],q,c=bc,vmin=-2,vmax=1,s=0.1,cmap="turbo",alpha=a)
plt.ylabel("Perihelion $q$ (AU)")
plt.xlabel("True anomaly $\nu$ (deg)")
plt.colorbar()
plt.subplot(236)
plt.scatter(keps[:,4],q,c=bc,vmin=-2,vmax=1,s=0.1,cmap="turbo",alpha=a)
plt.ylabel("Perihelion $q$ (AU)")
plt.xlabel("LoAN $\Omega$ (deg)")
plt.colorbar()
plt.tight_layout()
plt.show()


plt.subplot(231)
plt.scatter(q,keps[:,1],c=rcs,s=0.1,vmin=-40,vmax=-10,cmap="turbo",alpha=a)
plt.title("Radar cross-section (dBsm)")
plt.ylabel("Eccentricity $e$")
plt.xlabel("Perihelion $q$ (AU)")
plt.colorbar()
plt.subplot(232)
plt.scatter(keps[:,1],keps[:,2],c=rcs,s=0.1,vmin=-40,vmax=-10,cmap="turbo",alpha=a)
plt.xlabel("Eccentricity $e$")
plt.ylabel("Inclination $i$ (deg)")
plt.colorbar()
plt.subplot(233)
plt.scatter(keps[:,1],keps[:,3],c=rcs,s=0.1,vmin=-40,vmax=-10,cmap="turbo",alpha=a)
plt.xlabel("Eccentricity $e$")
plt.ylabel("Argument of perioapsis $\omega$ (deg)")#plt.ylabel("LoAN $\Omega$ (deg)")
plt.colorbar()
plt.subplot(234)
plt.scatter(keps[:,2],q,c=rcs,s=0.1,vmin=-40,vmax=-10,cmap="turbo",alpha=a)
plt.ylabel("Perihelion $q$ (AU)")
plt.xlabel("Inclination $i$ (deg)")
plt.colorbar()
plt.subplot(235)
plt.scatter(keps[:,5],q,c=rcs,s=0.1,vmin=-40,vmax=-10,cmap="turbo",alpha=a)
plt.ylabel("Perihelion $q$ (AU)")
plt.xlabel("True anomaly $\nu$ (deg)")
plt.colorbar()
plt.subplot(236)
plt.scatter(keps[:,4],q,c=rcs,s=0.1,vmin=-40,vmax=-10,cmap="turbo",alpha=a)
plt.ylabel("Perihelion $q$ (AU)")
plt.xlabel("LoAN $\Omega$ (deg)")
plt.colorbar()
plt.tight_layout()
plt.show()
