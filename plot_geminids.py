import numpy as n
import matplotlib.pyplot as plt
import h5py
import scipy.constants as c

# df_chain = pd.DataFrame(kepler.T, columns=["a", "e", "inc", "omega", "Omega", "nu"])


h=h5py.File("collect.h5","r")
print(h.keys())
# a, e i omega
b = n.array([[0.7,1.9],[0.7,0.95],[16.5,31],[310,330]])

k=h["kepler"][()]

r=h["resid_std"][()]

plt.plot(r[:,0],r[:,1],".")
plt.show()
plt.plot(r[:,0],r[:,2],".")
plt.show()

k[:,0,0]=k[:,0,0]/c.au
bcs=h["bcs"][()]
vel=h["vels"][()]
x=h["xhats"][()]
t0=h["t0"][()]
fnames=h["fnames"][()]
slon=h["sunlon"][()]


print(b)
print(k.shape)
gidx = n.where( ( ((k[:,0,0]>b[0,0]) & (k[:,0,0]<b[0,1])) &
                  ((k[:,1,0]>b[1,0]) & (k[:,1,0]<b[1,1])) &
                  ((k[:,2,0]>b[2,0]) & (k[:,2,0]<b[2,1])) &
                  ((k[:,3,0]>b[3,0]) & (k[:,3,0]<b[3,1])) &
                  (x[:,2] > 80e3) & (n.sqrt(r[:,0]**2.0 + r[:,1]**2.0) < 500.0) & (r[:,2] < 100.0) &
                  (vel > 10) & (n.sqrt(r[:,0]**2.0 + r[:,1]**2.0) < 500) & (r[:,2]<120) 
                   ))[0]
print(len(bcs))
print(len(gidx))
#exit(0)
h=h5py.File("gemfiles.h5","w")
h["gemfiles"]=fnames[gidx]
h.close()
import os

cmap="brg"

#slonbins=n.arange(n.floor(n.min(slon)),n.ceil(n.max(slon)))
slonbins=n.concatenate( ( n.arange(218,245,2) , n.arange(245,266), n.arange(266,277,2) ) )#arange(n.floor(n.min(slon)),n.ceil(n.max(slon)))

sb,db=n.histogram(slon,bins=slonbins)
sbg,dbg=n.histogram(slon[gidx],bins=slonbins)
#         {"author":"Brown et.al., 2010",
 #         "slon":261.0},
  #       {"author":"Jenniskens et.al., 2016",
   #       "slon":262.0},
cslons=[262.1, 261.9, 261.2, 261.5, 261.2, 262.3, 261.8, 259.7,261]
cslonsl=["Ondrejov","SVMN","CAMS","SONOTACO","EDMOND","DMS","IAU (photo)","IAU (radar)","Brown 2010"]
#cols=["C0",]
print(len(db))
print(len(sb))
plt.semilogy(0.5*(db[0:(len(db)-1)]+db[1:(len(db))]),100*sbg/sb)
for i in range(len(cslons)):
    plt.axvline(cslons[i],label=cslonsl[i],color="C%d"%(i))
plt.xlabel("Solar longitude (deg)")
plt.legend()
plt.ylabel("Fraction of Geminids meteors (percent)")
plt.savefig("gemcount.png",dpi=150)
plt.show()

gidx2 = n.setdiff1d(n.where( n.abs(vel-34)<2  )[0],gidx)
print(gidx2)




plt.hist(n.log10( 1e3*(4/3)*(bcs[gidx]/1e3)**3 ),label="Geminids",histtype="step",density=True,bins=n.linspace(-11,-6,num=15))
plt.hist(n.log10( 1e3*(4/3)*(bcs[gidx2]/1e3)**3 ),label="Sporadics with $33<v_g<35$ (km/s)",histtype="step",density=True,bins=n.linspace(-11,-6,num=15))
plt.legend()
plt.xlim([-11,-4])
plt.xlabel("Mass (assuming $\\rho_m=1000$ kg/m$^3$)")
plt.ylabel("Densityq")
plt.tight_layout()
plt.savefig("massdist.png",dpi=150)
plt.show()



#gidx = n.where( vel > 10)[0]

#plt.plot(vel[gidx],x[gidx,2],".")
#plt.show()
#print(gidx)
#print(len(gidx))


#plt.scatter(t0[gidx],n.log10(bcs[gidx]),c=k[gidx,0,0],cmap="turbo",s=2,vmin=0,vmax=2)
#plt.xlabel("")
    
#plt.ylim([-3,1])
#plt.colorbar()
#plt.show()
plt.figure(figsize=(8*1.4,4.5*1.4))
plt.subplot(221)
plt.scatter(k[gidx,0,0],k[gidx,1,0],c=n.log10(bcs[gidx]),cmap=cmap,s=2,vmin=-2,vmax=1)
cb=plt.colorbar()
cb.set_label("Ballistic coefficient $\\log_{10}(\\rho_m r)$ kg/m$^2$")
plt.xlim([0.5,2])
plt.ylim([0.75,1])
plt.scatter([1.36],[0.89],color="red",label="IAU (photo)")
plt.scatter([1.36],[0.8898],color="blue",label="3200 Phaeton")
plt.legend()
plt.xlabel("Semi-major axis (AU)")
plt.ylabel("Eccentricity")

#plt.show()
plt.subplot(222)
plt.scatter(k[gidx,0,0],k[gidx,2,0],c=n.log10(bcs[gidx]),cmap=cmap,s=1,vmin=-2,vmax=1)
cb=plt.colorbar()
cb.set_label("Ballistic coefficient $\\log_{10}(\\rho_m r)$ kg/m$^2$")
plt.scatter([1.36],[23.7],color="red",label="IAU (photo)")
plt.scatter([1.36],[22.24],color="blue",label="IAU (photo)")
#plt.legend()
plt.xlim([0.5,2])
plt.ylim([15,35])
plt.xlabel("Semi-major axis (AU)")
plt.ylabel("Inclination (deg)")
#cb=plt.colorbar()
#cb.set_label("Ballistic coefficient $\log_{10}(\rho_m r)$ kg/m$^2$")
#plt.colorbar()
#plt.show()
plt.subplot(223)
plt.scatter(k[gidx,0,0],k[gidx,3,0],c=n.log10(bcs[gidx]),cmap=cmap,s=1,vmin=-2,vmax=1)
cb=plt.colorbar()
cb.set_label("Ballistic coefficient $\\log_{10}(\\rho_m r)$ kg/m$^2$")
plt.xlim([0.5,2])
plt.ylim([310,335])
plt.scatter([1.36],[324.4],color="red",label="IAU (photo)")
plt.scatter([1.36],[322.14],color="blue",label="IAU (photo)")
#plt.legend()
plt.xlabel("Semi-major axis (AU)")
plt.ylabel("Argument of periapsis $\omega$ (deg)")
#cb=plt.colorbar()
#cb.set_label("Ballistic coefficient $\\log_{10}(\rho_m r)$ kg/m$^2$")

plt.subplot(224)
plt.scatter(k[gidx,0,0],k[gidx,4,0],c=n.log10(bcs[gidx]),cmap=cmap,s=1,vmin=-2,vmax=1)
cb=plt.colorbar()
cb.set_label("Ballistic coefficient $\\log_{10}(\\rho_m r)$ kg/m$^2$")
plt.scatter([1.36],[261.8],color="red",label="IAU (photo)")
plt.scatter([1.36],[265.27],color="blue",label="IAU (photo)")
#plt.legend()
plt.xlim([0.5,2])
plt.ylim([240,275])
plt.xlabel("Semi-major axis (AU)")
plt.ylabel("Longitude of ascending node $\Omega$ (deg)")
#cb=plt.colorbar()
#cb.set_label("Ballistic coefficient $\log_{10}(\rho_m r)$ kg/m$^2$")
plt.tight_layout()
plt.savefig("gemdist_gems0.png",dpi=150)



plt.figure(figsize=(8*1.4,4.5*1.4))
plt.subplot(221)
plt.scatter(k[gidx,0,0],k[gidx,1,0],c=vel[gidx],cmap=cmap,s=2,vmin=10,vmax=72)
cb=plt.colorbar()
cb.set_label("Geocentric velocity (km/s)")
plt.xlim([0.5,2])
plt.ylim([0.75,1])
plt.scatter([1.36],[0.89],color="red",label="IAU (photo)")
plt.scatter([1.36],[0.8898],color="blue",label="3200 Phaeton")
plt.legend()
plt.xlabel("Semi-major axis (AU)")
plt.ylabel("Eccentricity")

plt.subplot(222)
plt.scatter(k[gidx,0,0],k[gidx,2,0],c=vel[gidx],cmap=cmap,s=1,vmin=10,vmax=72)
cb=plt.colorbar()
cb.set_label("Geocentric velocity (km/s)")
plt.scatter([1.36],[23.7],color="red",label="IAU (photo)")
plt.scatter([1.36],[22.24],color="blue",label="IAU (photo)")
#plt.legend()                                                                                      
plt.xlim([0.5,2])
plt.ylim([15,35])
plt.xlabel("Semi-major axis (AU)")
plt.ylabel("Inclination (deg)")
#cb=plt.colorbar()                                                                                 
#cb.set_label("Ballistic coefficient $\log_{10}(\rho_m r)$ kg/m$^2$")                              
#plt.colorbar()                                                                                    
#plt.show()                                                                                        
plt.subplot(223)
plt.scatter(k[gidx,0,0],k[gidx,3,0],c=vel[gidx],cmap=cmap,s=1,vmin=10,vmax=72)
cb=plt.colorbar()
cb.set_label("Geocentric velocity (km/s)")
plt.xlim([0.5,2])
plt.ylim([310,335])
plt.scatter([1.36],[324.4],color="red",label="IAU (photo)")
plt.scatter([1.36],[322.14],color="blue",label="IAU (photo)")
#plt.legend()                                                                                      
plt.xlabel("Semi-major axis (AU)")
plt.ylabel("Argument of periapsis $\omega$ (deg)")
#cb=plt.colorbar()                                                                                 
#cb.set_label("Ballistic coefficient $\\log_{10}(\rho_m r)$ kg/m$^2$")                             

plt.subplot(224)
plt.scatter(k[gidx,0,0],k[gidx,4,0],c=vel[gidx],cmap=cmap,s=1,vmin=10,vmax=72)
cb=plt.colorbar()
cb.set_label("Geocentric velocity (km/s)")
plt.scatter([1.36],[261.8],color="red",label="IAU (photo)")
plt.scatter([1.36],[265.27],color="blue",label="IAU (photo)")
#plt.legend()                                                                                      
plt.xlim([0.5,2])
plt.ylim([240,275])
plt.xlabel("Semi-major axis (AU)")
plt.ylabel("Longitude of ascending node $\Omega$ (deg)")
#cb=plt.colorbar()                                                                                 
#cb.set_label("Ballistic coefficient $\log_{10}(\rho_m r)$ kg/m$^2$")                              
plt.tight_layout()
plt.savefig("gemdist_gemsv.png",dpi=150)
plt.show()


plt.show()
exit(0)
###
plt.scatter(k[gidx,0,0],k[gidx,1,0],c=vel[gidx],cmap=cmap,s=2,vmin=30,vmax=40)
plt.xlim([0.5,2])
plt.ylim([0.75,1])
plt.colorbar()
plt.show()
plt.scatter(k[gidx,0,0],k[gidx,2,0],c=vel[gidx],cmap=cmap,s=1,vmin=30,vmax=40)
plt.xlim([0.5,2])
plt.ylim([15,35])
plt.colorbar()
plt.show()
plt.scatter(k[gidx,0,0]/c.au,k[gidx,3,0],c=vel[gidx],cmap=cmap,s=1,vmin=30,vmax=40)
plt.xlim([0.5,2])
plt.ylim([310,335])
plt.colorbar()
plt.show()

plt.scatter(k[gidx,0,0]/c.au,k[gidx,4,0],c=vel[gidx],cmap=cmap,s=1,vmin=30,vmax=40)
plt.xlim([0.5,2])
plt.colorbar()
plt.show()


#fig_3d = plt.figure()
#ax_3d = fig_3d.add_subplot(111, projection="3d")
au=1.496e+11
#ax_3d.set_axis_off()
#plt.style.use('dark_background')
for i in gidx:
#    print("%s.orbits.h5"%(fnames[i]))
    if os.path.exists("%s.orbits.h5"%(fnames[i].decode("utf-8"))):
        h=h5py.File("%s.orbits.h5"%(fnames[i].decode("utf-8")),"r")
        lts=h["lt_states"][()]
        mlts=h["m_lt_states"][()]
        print(lts.shape)
#        print(mlts.shape)
        print(lts)
#        sp=plt.scatter(
 #           lts[0,0,0:1000]/au,
  #          lts[0,1,0:1000]/au,
#            lts[0,2,:]/au,
   #         alpha=0.01,
    #        s=1,
#            c=n.repeat(n.log10(bcs[i]),lts.shape[2]),
     #       c=n.repeat(n.log10(bcs[i]),1000),
      #      cmap="winter",
#            vmin=10,vmax=72
       #     vmin=-2,vmax=1
       # )

        sp=plt.plot(
            lts[0,0,0:1000]/au,
            lts[0,1,0:1000]/au,
#            lts[0,2,:]/au,
            alpha=0.01,
            color="black"
        )        
        
        if i == gidx[0]:
            for j in range(7):
                sp=plt.plot(
                    mlts[0,0,0:1000,j]/au,
                    mlts[0,1,0:1000,j]/au,
                    color="black",
                    alpha=0.2,
                )
            
        h.close()
#cb=plt.colorbar()
#cb.set_label("Ballistic coefficient log10 kg/m$^2$")

plt.axis("equal")
plt.xlabel("x (AU)")
plt.ylabel("y (AU)")
plt.tight_layout()
plt.savefig("geminids2.png",dpi=150)
plt.show()



h.close()
