
import maarsy_config as mc
import numpy as n
import matplotlib.pyplot as plt
import h5py
from cartopy import crs as ccrs, feature as cfeature
import astropy.coordinates as ac
from astropy.time import Time
import sys
import metecho
import mass_estimation as me

#plt.style.use('dark_background')


ra=n.array([],dtype=n.float64)
dec=n.array([],dtype=n.float64)
acc=n.array([],dtype=n.float64)
rcs=n.array([],dtype=n.float64)
vel=n.array([],dtype=n.float64)
hgt=n.array([],dtype=n.float64)
t0=n.array([],dtype=n.float64)
slon=n.array([],dtype=n.float64)
slat=n.array([],dtype=n.float64)
sunlon=n.array([],dtype=n.float64)

veln=n.array([],dtype=n.float64)
vele=n.array([],dtype=n.float64)
velu=n.array([],dtype=n.float64)


if len(sys.argv) > 1:
    for f in sys.argv[1:len(sys.argv)]:
        print(f)
        h=h5py.File(f,"r")
        print(h.keys())
        acc=n.concatenate((acc,n.copy(h["acc"][()])))
        vel=n.concatenate((vel,n.copy(h["vels"][()])))
        hgt=n.concatenate((hgt,n.copy(h["hgts"][()])))
        rcs=n.concatenate((rcs,n.copy(h["rcs"][()])))                
        t0=n.concatenate((t0,n.copy(h["t0"][()])))
        ra=n.concatenate((ra,n.copy(h["ra"][()])))
        dec=n.concatenate((dec,n.copy(h["dec"][()])))
        slon=n.concatenate((slon,n.copy(h["sc_lon"][()])))
        slat=n.concatenate((slat,n.copy(h["sc_lat"][()])))
        sunlon=n.concatenate((sunlon,n.copy(h["sun_lon"][()])))
        veln=n.concatenate((veln,n.copy(h["vel_n"][()])))
        vele=n.concatenate((vele,n.copy(h["vel_e"][()])))
        velu=n.concatenate((velu,n.copy(h["vel_u"][()])))
        h.close()
        
print("done")


if True:

    el_angle = 180.0*n.arcsin(-velu/vel)/n.pi
    gidx=n.where( (acc < 0) & (el_angle >5.0) )[0]
    acc=acc[gidx]
    ra=ra[gidx]
    dec=dec[gidx]
    rcs=rcs[gidx]
    vel=vel[gidx]
    hgt=hgt[gidx]
    t0=t0[gidx]
    slon=slon[gidx]
    slat=slat[gidx]
    sunlon=sunlon[gidx]

acc=n.abs(acc)    

mass=me.mass_estimate(vel,acc,hgt)
radius=me.radius_estimate(vel,acc,hgt)

def dynamic_radius():
    fig, axs = plt.subplots(1, 2, figsize=(18/2, 9/2), layout='constrained')

    sp=axs[0].scatter(radius,hgt/1e3,s=3,c=vel/1e3,vmin=10,vmax=70,cmap="plasma")
    
    axs[0].set_xlim([0,50])
    axs[0].set_ylim([-50,0])    
    cb=fig.colorbar(sp,ax=axs[0])
    cb.set_label("Initial velocity (km/s)")
    axs[0].set_xlabel("Acceleration (km/s2)")
    axs[0].set_ylabel("RCS (dBsm)")
    
#    axs[0].set_ylim([70,133])
 #   axs[0].set_xlim([-55,10])
    axs[0].legend(frameon=False)
    #plt.tight_layout()
    #plt.savefig("figs/rcs_hgt.png",dpi=400)
    #plt.show()

    #plt.subplot(122)
    #plt.figure(figsize=(16/2,9/2))
    axs[1].hist2d(n.abs(acc)/1e3,10.0*n.log10(rcs),bins=[n.linspace(0,50,num=50),n.linspace(-50,0,num=50)],cmap="plasma")
    axs[1].set_xlabel("Deceleration (km/s$^2$)")
    axs[1].set_ylabel("RCS (dBsm)")

#plt.semilogx( radius, hgt/1e3, ".")
#plt.xlabel("Dynamic radius (log$_{10}$ m)")
#plt.ylabel("Height (km)")
#plt.show()




#plt.semilogx( (me.rho(hgt/1e3)**3.0) * vel**6.0/acc**3.0, hgt, ".")
#plt.show()
         
#plt.scatter(slon,slat,c=vel/1e3,s=1,vmin=10,vmax=72)
#plt.show()


#plt.scatter(t0,slon,c=vel/1e3,s=1,vmin=10,vmax=72)
#plt.show()
#plt.scatter(t0,slat,c=vel/1e3,s=1,vmin=10,vmax=72)
#plt.show()

def noo_plots():
    londist=n.angle(n.exp(1j*n.pi*-155.75/180.0)*n.exp(-1j*n.pi*slon/180.0))
    latdist=n.angle(n.exp(1j*n.pi*-6.8/180.0)*n.exp(-1j*n.pi*slat/180.0))
    ang_dist=180.0*n.sqrt(londist**2.0 + latdist**2.0)/n.pi
    noo_idx=n.where(ang_dist < 3)[0]
    plt.hist(vel[noo_idx]/1e3,bins=100)
    plt.show()
    
def gem_plots():
    londist=n.angle(n.exp(1j*n.pi*-151.8/180.0)*n.exp(-1j*n.pi*slon/180.0))
    latdist=n.angle(n.exp(1j*n.pi*12.47/180.0)*n.exp(-1j*n.pi*slat/180.0))
    ang_dist=180.0*n.sqrt(londist**2.0 + latdist**2.0)/n.pi
    noo_idx=n.where(ang_dist < 3)[0]
    plt.hist(vel[noo_idx]/1e3,bins=100)
    plt.show()


    
def shower_counts():
    # do some shower meteor statistics
    
    import showers_list as sl
    
    for s in sl.showers:
        print(s["long_name"])
        londist=n.angle(n.exp(1j*n.pi*s["slon"]/180.0)*n.exp(-1j*n.pi*slon/180.0))
        latdist=n.angle(n.exp(1j*n.pi*s["slat"]/180.0)*n.exp(-1j*n.pi*slat/180.0))
        ang_dist=180.0*n.sqrt(londist**2.0 + latdist**2.0)/n.pi
        vel_dist=n.abs(vel/1e3-s["vg"])
     #   plt.plot(latdist,londist,".")
    #    plt.show()
        
   #     plt.plot(ang_dist,".")
  #      plt.show()
        
        s_idx=n.where( (vel_dist < s["vel_dist"]) & (ang_dist < s["angular_radius"]))[0]
        print(len(s_idx))
        print(s_idx)
        nlons=int(n.ceil(n.max(sunlon)-n.min(sunlon)))

        bins0=n.arange(n.floor(n.min(sunlon)),n.ceil(n.max(sunlon)),1)+0.5
        acounts0,abins0=n.histogram( sunlon, bins=bins0)

        counts0,bins0=n.histogram( sunlon[s_idx], bins=bins0)

        count_percent=100.0*counts0/(acounts0)
        counts00=n.copy(counts0)
        # upper bound estimate when zero meteors detected
        counts00[counts00==0]=1.0
        count_percent_std_up=100.0*n.sqrt(counts00)/((acounts0-n.sqrt(acounts0)))
        # lower bound cannot be less than zero
        count_percent_std_low=100.0*n.sqrt(counts0)/((acounts0+n.sqrt(acounts0)))
        yerr=n.zeros([2,len(count_percent)])
        
        yerr[0,:]=count_percent_std_low
        yerr[1,:]=count_percent_std_up
        
        plt.errorbar(0.5*(abins0[0:(len(abins0)-1)]+abins0[1:(len(abins0))]),count_percent,yerr=yerr,color="C0",capsize=5,fmt=".")
#        plt.yscale("log")
        #        plt.plot(0.5*(abins1[0:(len(abins1)-1)]+abins1[1:(len(abins1))]),100.0*counts1/(acounts1-counts1),".",color="C0")
        #       plt.plot(0.5*(abins2[0:(len(abins2)-1)]+abins2[1:(len(abins2))]),100.0*counts1/(acounts1-counts1),".",color="C0")
        for pubi,pub in enumerate(s["pubs"]):
            plt.axvline(pub["slon"],label=pub["author"],color="C%d"%(pubi+1))
        plt.legend()
 
        
        plt.xlabel("Solar longitude (deg)")
        plt.ylabel("Fraction of all meteors (%)")
        #        plt.stairs(acounts,abins)
        plt.title("%s\n(%d/%d detections)"%(s["long_name"],len(s_idx),len(mass)))
        plt.savefig("figs/%s.png"%(s["short_name"]),dpi=400)        
        plt.show()


        # these are non-shower detections with similar velocity
        v_idx=n.setdiff1d(n.where(n.abs(vel/1e3-s["vg"])<4.0)[0],s_idx)
        
        mcounts,mbins=n.histogram( n.log10(mass), bins=50)
        smcounts,smbins=n.histogram( n.log10(mass[s_idx]), bins=mbins)
        vcounts,vmbins=n.histogram( n.log10(mass[v_idx]), bins=mbins)
        
        mcounts=mcounts/n.max(mcounts)
        smcounts=smcounts/n.max(smcounts)
        vcounts=vcounts/n.max(vcounts)        
        
        fig,ax1=plt.subplots()
        ax2=ax1.twinx()
        ax1.plot(0.5*(mbins[0:(len(mbins)-1)]+mbins[1:(len(mbins))]),mcounts,label="All",color="C0")
        ax1.plot(0.5*(mbins[0:(len(mbins)-1)]+mbins[1:(len(mbins))]),vcounts,label="Similar velocity",color="C2")        
        ax1.set_title("%s\n$\\langle m_d \\rangle$=%1.2g $\\mu$g"%(s["long_name"],n.median(mass[s_idx])/1e-6))
        ax1.set_xlabel("Dynamic mass ($log_{10}$ kg)")
        ax1.set_ylabel("Normalized density")
        #        ax1.legend()

        ax2.plot(0.5*(mbins[0:(len(mbins)-1)]+mbins[1:(len(mbins))]),smcounts,label="Shower",color="C1")
            
        ax2.plot([], [], color="C0", label = 'All')
        ax2.plot([], [], color="C2", label = 'Sporadics with similar $v_g$')        
        ax2.legend()
        plt.savefig("figs/%s_mass.png"%(s["short_name"]),dpi=400)                
        plt.show()


        # these are non-shower detections with similar velocity
        v_idx=n.setdiff1d(n.where(n.abs(vel/1e3-s["vg"])<4.0)[0],s_idx)
        rcsbins=n.linspace(-50,0,num=30)
        mcounts,mbins=n.histogram( 10.0*n.log10(rcs), bins=rcsbins)

        
        smcounts,smbins=n.histogram( 10.0*n.log10(rcs[s_idx]), bins=rcsbins)

        e_idx=n.where(sunlon[s_idx] < 260)[0]
        l_idx=n.where(sunlon[s_idx] >= 260)[0]
        
        smcounts_e,smbins=n.histogram( 10.0*n.log10(rcs[s_idx[e_idx]]), bins=rcsbins)
        smcounts_l,smbins=n.histogram( 10.0*n.log10(rcs[s_idx[l_idx]]), bins=rcsbins)        

        
        vcounts,vmbins=n.histogram( 10.0*n.log10(rcs[v_idx]), bins=rcsbins)

        # normalize densities
        mcounts=mcounts/n.max(mcounts)
        smcounts=smcounts/n.max(smcounts)

        smcounts_e=smcounts_e/n.max(smcounts_e)
        smcounts_l=smcounts_l/n.max(smcounts_l)        
        
        vcounts=vcounts/n.max(vcounts)        
        
        fig,ax1=plt.subplots()
        ax2=ax1.twinx()
        ax1.plot(0.5*(mbins[0:(len(mbins)-1)]+mbins[1:(len(mbins))]),mcounts,label="All",color="C0")
        ax1.plot(0.5*(mbins[0:(len(mbins)-1)]+mbins[1:(len(mbins))]),vcounts,label="Similar velocity",color="C2")
        ax1.set_title("%s\n$\\langle \sigma \\rangle$=%1.2g (dBsm)"%(s["long_name"],n.nanmedian(10.0*n.log10(rcs[s_idx]))))
        ax1.set_xlabel("RCS (dBsm)")
        ax1.set_ylabel("Normalized density")
        #        ax1.legend()

        ax2.plot(0.5*(mbins[0:(len(mbins)-1)]+mbins[1:(len(mbins))]),smcounts,label="Shower",color="C1")

        ax2.plot(0.5*(mbins[0:(len(mbins)-1)]+mbins[1:(len(mbins))]),smcounts_e,label="Shower < 257",color="C3")
        ax2.plot(0.5*(mbins[0:(len(mbins)-1)]+mbins[1:(len(mbins))]),smcounts_l,label="Shower > 257",color="C4")        
            
        ax2.plot([], [], color="C0", label = 'All')
        ax2.plot([], [], color="C2", label = 'Sporadics with similar $v_g$')        
        ax2.legend()
        plt.savefig("figs/%s_rcs.png"%(s["short_name"]),dpi=400)                
        plt.show()

        

        if False:
            plt.scatter(sunlon[s_idx],acc[s_idx]/1e3,c=10.0*n.log10(rcs[s_idx]/1e3))
            plt.xlabel("Time (Solar longitude)")
            plt.ylabel("Deceleration (km/s$^2$)")
            cb=plt.colorbar()
            cb.set_label("RCS (dBsm)")
            
            plt.show()
#        if True:
 #           plt.scatter(sunlon[s_idx],[s_idx]/1e3)
  #          plt.xlabel("Time (Solar longitude)")
   #         plt.ylabel("Velocity (km/s)")
 #           cb=plt.colorbar()
#            cb.set_label("RCS (dBsm)")
            
            plt.show()
        
shower_counts()


def ra_dec_acc():

#    xhat=h["expfit_xhat"][()]
#    accs=n.abs(h["acc"][()])
 #   ra=h["ra"][()]
  #  dec=h["dec"][()]
   # rcs=h["rcs"][()]    

#    plt.scatter(ra, dec, s=1, c=acc/1e3, vmin=0,vmax=50,cmap="nipy_spectral")
 #   cb=plt.colorbar()
  #  cb.set_label("Acceleration (km/s$^2$")
   # plt.show()

    dBsm=10.0*n.log10(rcs)
    dBsm[dBsm<-50]=-50
    dBsm[dBsm>-10]=-10    
    fig,ax,handles=metecho.plot.hammer(slon,slat,n.zeros(slon.shape),dBsm)
    #ax.get_xaxis.set_axis("off")
    plt.axis("off")
    cb=fig.colorbar(handles[0])
    cb.set_label("RCS (dBsm)")
    plt.show()
    
#    plt.subplot(122)
 #   plt.scatter(vels/1e3, 10.0*n.log10(rcs), s=1, c=n.log10(accs/1e3), vmin=0,vmax=2, cmap="nipy_spectral")
  #  plt.colorbar()
   # plt.show()

def acc_rcs():

    fig, axs = plt.subplots(1, 2, figsize=(18/2, 9/2), layout='constrained')

    sp=axs[0].scatter(n.abs(acc)/1e3,10.0*n.log10(rcs),s=3,c=vel/1e3,vmin=10,vmax=70,cmap="plasma")
    
    axs[0].set_xlim([0,50])
    axs[0].set_ylim([-50,0])    
    cb=fig.colorbar(sp,ax=axs[0])
    cb.set_label("Initial velocity (km/s)")
    axs[0].set_xlabel("Acceleration (km/s2)")
    axs[0].set_ylabel("RCS (dBsm)")
    
#    axs[0].set_ylim([70,133])
 #   axs[0].set_xlim([-55,10])
    axs[0].legend(frameon=False)
    #plt.tight_layout()
    #plt.savefig("figs/rcs_hgt.png",dpi=400)
    #plt.show()

    #plt.subplot(122)
    #plt.figure(figsize=(16/2,9/2))
    axs[1].hist2d(n.abs(acc)/1e3,10.0*n.log10(rcs),bins=[n.linspace(0,50,num=50),n.linspace(-50,0,num=50)],cmap="plasma")
    axs[1].set_xlabel("Deceleration (km/s$^2$)")
    axs[1].set_ylabel("RCS (dBsm)")

    plt.savefig("figs/acc_rcs_hist.png",dpi=400)
    plt.show()

    
#    plt.loglog(acc,rcs,".")
 #   plt.show()
   

def acc_hist():

#    accs=n.abs(h["acc"][()])
 #   hgts=h["hgts"][()]
  #  vels=h["vels"][()]
   # rcs=h["rcs"][()]    

    fig, axs = plt.subplots(1, 1, figsize=(1.2*21/2, 1.2*9/2), layout='constrained')
    
    #    plt.subplot(121)
    sp=axs.scatter(vel/1e3, hgt/1e3, s=4, c=n.log10(mass), vmin=-13,vmax=-7, cmap="turbo")
    axs.set_xlim([10,75])
    axs.set_xlabel("Velocity at detection (km/s$^{2}$)")
    axs.set_ylabel("Height at detection (km)")    
    cb=fig.colorbar(sp)
    cb.set_label("Dynamic mass (log10 kg)")
    plt.savefig("figs/vel_hgt_acc.png",dpi=400)
    plt.show()


    
    fig, axs = plt.subplots(1, 1, figsize=(1.2*21/2, 1.2*9/2), layout='constrained')    
    sp=axs.scatter(vel/1e3, 10.0*n.log10(rcs), s=4, c=n.log10(mass), vmin=-13,vmax=-7, cmap="turbo")
    axs.set_xlim([10,75])    
    axs.set_xlabel("Velocity at detection (km/s$^{2}$)")
    axs.set_ylabel("Peak RCS (dBsm)")    
    cb=fig.colorbar(sp)
    cb.set_label("Dynamic mass (log10 kg)")
    plt.savefig("figs/vel_rcs_acc.png",dpi=400)
    plt.show()

def hammer_scatter():
    vels=n.copy(vel)/1e3
    vels[vels>75]=75
    vels[vels<10]=10
#    fig,ax,handles=metecho.plot.hammer(slon,slat,n.zeros(slon.shape),vels)

    fig=plt.figure(figsize=(2*18/2, 2*9/2))
    ax = plt.subplot(111, projection="aitoff")

    
    sp=ax.scatter(n.angle(n.exp(-1j*n.pi*(slon+90)/180.0)),n.pi*slat/180.0,s=1,c=vels,cmap="turbo",edgecolors=None,alpha=1.0)
    ax.set_xticks([-n.pi/2.0,0,n.pi/2.0],labels=["0$^{\circ}$","270$^{\circ}$","180$^{\circ}$"],color="black")
    cb=fig.colorbar(sp,ax=ax,alpha=1.0)
    cb.set_alpha(1)
    cb.draw_all()
    cb.set_label("Velocity (km/s)")
    ax.grid()
    plt.tight_layout()
    plt.savefig("figs/hammer_scatter.png",dpi=400)
    plt.show()

    fig=plt.figure(figsize=(2*18/2, 2*9/2))
    ax = plt.subplot(111, projection="aitoff")

    sp=ax.scatter(n.angle(n.exp(-1j*n.pi*(slon+90)/180.0)),n.pi*slat/180.0,s=1,c=n.log10(mass),vmin=-11,vmax=-8,cmap="turbo",edgecolors=None,alpha=1.0)
    ax.set_xticks([-n.pi/2.0,0,n.pi/2.0],labels=["0$^{\circ}$","270$^{\circ}$","180$^{\circ}$"],color="black")
    cb=fig.colorbar(sp,ax=ax,alpha=1.0)
    cb.set_alpha(1)
    cb.draw_all()
    cb.set_label("Dynamic mass (log$_{10}$ kg)")
    ax.grid()
    plt.tight_layout()
    plt.savefig("figs/hammer_scatter_mass.png",dpi=400)
    plt.show()
    

    
    #ax.get_xaxis.set_axis("off")
 #   plt.axis("off")
  #  cb=fig.colorbar(handles[0])
   # cb.set_label("$v_{\infty}$ (km/s)")
    #plt.show()
    

def hammer_density(angular_radius=3.0):

    lon, lat = n.mgrid[-180:181:1, -90:91:1]
    data=n.zeros(lon.shape)
    ang_res= n.pi*angular_radius/180.0
    for i in range(lon.shape[0]):
        for j in range(lon.shape[1]):
            lon_dst=n.angle(n.exp(-1j*n.pi*(lon[i,j]+90)/180.0)*n.exp(-1j*n.pi*slon/180.0))
            lat_dst=n.angle(n.exp(1j*n.pi*lat[i,j]/180.0)*n.exp(-1j*n.pi*slat/180.0))
            idx=n.where(n.sqrt(lat_dst**2.0+lon_dst**2.0) < ang_res)[0]
            data[i,j]=len(idx)

    fig=plt.figure(figsize=(18/2, 9/2))
    ax = plt.subplot(111, projection="aitoff")

    ang_area=n.pi*angular_radius**2.0
    data[data< 0.5]=1e-6
    D=3282.8*data/ang_area

    sp=ax.pcolormesh(n.pi*lon/180.0,n.pi*lat/180.0,n.log10(D),vmin=2,vmax=n.nanmax(n.log10(D)),cmap="plasma")
    ax.set_xticks([-n.pi/2.0,0,n.pi/2.0],labels=["0$^{\circ}$","270$^{\circ}$","180$^{\circ}$"],color="black")
    cb=fig.colorbar(sp,ax=ax)    
    cb.set_label("Counts per steradian (log10)")
    ax.grid()
    plt.tight_layout()
    plt.savefig("figs/hammer_density.png",dpi=400)
    plt.show()

def radec_density():

#    sclon=h["ra"][()]
 #   sclat=h["dec"][()]

    lon, lat = n.mgrid[-180:181:1, -90:91:1]
    data=n.zeros(lon.shape)
    ang_res= n.pi*2.0/180.0
    for i in range(lon.shape[0]):
#        print(i)
        for j in range(lon.shape[1]):
            lon_dst=n.angle(n.exp(1j*n.pi*lon[i,j]/180.0)*n.exp(-1j*n.pi*ra/180.0))
            lat_dst=n.angle(n.exp(1j*n.pi*lat[i,j]/180.0)*n.exp(-1j*n.pi*dec/180.0))
            idx=n.where(n.sqrt(lat_dst**2.0+lon_dst**2.0) < ang_res)[0]
            data[i,j]=len(idx)
            print(data[i,j])

    fig=plt.figure(figsize=(18/2, 9/2))
    ax = plt.subplot(111, projection="hammer")

    ang_area=n.pi*2**2.0
    data[data< 0.5]=1e-6
    D=3282.8*data/4.0/ang_area

    sp=ax.pcolormesh(n.pi*lon/180.0,n.pi*lat/180.0,n.log10(D),vmin=2,vmax=n.nanmax(n.log10(D)))
#    ax.set_xticks([-n.pi/2.0,0,n.pi/2.0],labels=["0$^{\circ}$","270$^{\circ}$","180$^{\circ}$"],color="white")
#    cb=fig.colorbar(sp,ax=ax,orientation="horizontal")
    cb=fig.colorbar(sp,ax=ax)    
    cb.set_label("Counts per day per steradian (log10)")
    ax.grid()
    plt.tight_layout()
    plt.savefig("figs/ra_density.png",dpi=400)
    plt.show()
    
def vel_hgt():

    dist,min_rcs=mc.minimum_rcs()
#    vel=h["vels"][()]
    fig, axs = plt.subplots(1, 2, figsize=(18/2, 9/2), layout='constrained')

    sp=axs[0].scatter(10.0*n.log10(rcs),hgt/1e3,s=3,c=vel/1e3,vmin=10,vmax=70,cmap="plasma")
    cb=fig.colorbar(sp,ax=axs[0])
    cb.set_label("Initial velocity (km/s)")
    axs[0].set_xlabel("RCS (dBsm)")
    axs[0].set_ylabel("Initial height (km)")
    axs[0].plot(10.0*n.log10(min_rcs),dist/1e3,"--",label="Detection limit (4.8 dB)")
    axs[0].set_ylim([70,133])
    axs[0].set_xlim([-55,10])
    axs[0].legend(frameon=False)
    #plt.tight_layout()
    #plt.savefig("figs/rcs_hgt.png",dpi=400)
    #plt.show()

    #plt.subplot(122)
    #plt.figure(figsize=(16/2,9/2))
    axs[1].hist2d(10.0*n.log10(rcs),hgt/1e3,bins=[n.linspace(-55,10,num=50),n.linspace(70,133,num=50)],cmap="plasma")
    axs[1].plot(10.0*n.log10(min_rcs),dist/1e3,"--",label="Detection limit (4.8 dB)",color="white")
    axs[1].set_xlabel("RCS (dBsm)")
    axs[1].set_ylabel("Initial height (km)")

    axs[1].legend()
    #plt.tight_layout()
    plt.savefig("figs/rcs_hgt_hist.png",dpi=400)
    plt.show()


def acc_hgt():

    fig, axs = plt.subplots(1, 2, figsize=(18/2, 9/2), layout='constrained')

    sp=axs[0].scatter(n.abs(acc)/1e3,hgt/1e3,s=3,c=vel/1e3,vmin=10,vmax=70,cmap="plasma")
    axs[0].set_xlim([0,50])
    axs[0].set_ylim([75,130])    
    cb=fig.colorbar(sp,ax=axs[0])
    cb.set_label("Initial velocity (km/s)")
    axs[0].set_xlabel("Deceleration (km/s$^2$)")
    axs[0].set_ylabel("Initial height (km)")
    
#    axs[0].set_ylim([70,133])
 #   axs[0].set_xlim([-55,10])
    axs[0].legend(frameon=False)
    #plt.tight_layout()
    #plt.savefig("figs/rcs_hgt.png",dpi=400)
    #plt.show()

    #plt.subplot(122)
    #plt.figure(figsize=(16/2,9/2))
    axs[1].hist2d(n.abs(acc)/1e3,hgt/1e3,bins=[n.linspace(0,50,num=50),n.linspace(75,130,num=50)],cmap="plasma")
    axs[1].set_xlabel("Deceleration (km/s$^2$)")
    axs[1].set_ylabel("Initial height (km)")
    axs[1].set_xlim([0,50])
    axs[1].set_ylim([75,130])    

    plt.savefig("figs/acc_hgt_hist.png",dpi=400)
    plt.show()
    

def det_time_hist():

    
#    t0=h["t0"][()]
 #   ra=h["ra"][()]    
  #  dec=h["dec"][()]

    t00=n.min(t0)

    slon=[]
    for t in t0:
        obs_time=Time(t,format="unix")
        sp=ac.get_sun(obs_time)
        sun_pos=sp.transform_to('geocentrictrueecliptic')
        slon.append(sun_pos.lon.deg)
    slon=n.array(slon)

    fig,ax1=plt.subplots()
    gem_idx=n.where( (n.abs(ra-112)<3) & (n.abs(dec - 34)<3))[0]

    n_days=(n.max(t0)-n.min(t0))/24/3600.0
    # four bins per day
    counts,bins=n.histogram( (t0-n.min(t0))/24/3600, bins=int(n_days*6))
    ax1.stairs(counts*(1/6.0),bins,label="All detections",color="C0")

    countsg,binsg=n.histogram( (t0[gem_idx]-n.min(t0))/24/3600, bins=bins)
    ax2=ax1.twinx()
    ax2.stairs(countsg*(1.0/4.0),binsg,label="Geminids",color="C1")
    ax2.tick_params(axis="y",labelcolor="C1")
    ax1.tick_params(axis="y",labelcolor="C0")
    ax2.set_ylabel("Rate of Geminids (per hour)")
    ax1.set_ylabel("Rate of all meteors (per hour)")
    ax1.set_xlabel("Days")
    plt.tight_layout()
    plt.savefig("figs/counts_date.png",dpi=400)
    
    plt.show()


    fig,ax1=plt.subplots()
    gem_idx=n.where( (n.abs(ra-112)<3) & (n.abs(dec - 34)<3))[0]
    counts,bins=n.histogram( slon, bins=int(n_days*6))
#    ax1.stairs(counts*0.25,bins,label="Geminids",color="C1")

    countsg,binsg=n.histogram( slon[gem_idx], bins=bins)
#    ax2=ax1.twinx()
    ax1.stairs(countsg*0.25,binsg,label="Geminids",color="C1")
    ax1.axvline(261.0,label="Brown et.al., 2010",color="C2") # Brown et.al., 2010
    ax1.axvline(262.0,label="Jenniskens et.al., 2016",color="C3") # Jenniskens 2016
    ax1.legend()
#    ax2.tick_params(axis="y",labelcolor="C1")
 #   ax1.tick_params(axis="y",labelcolor="C0")
  #  ax2.set_ylabel("Rate of Geminids (per hour)")
    ax1.set_ylabel("Rate of Geminids (per hour)")
    ax1.set_xlabel("Solar longitude (deg)")
    plt.tight_layout()
    plt.savefig("figs/counts_slon.png",dpi=400)
    plt.show()

hammer_scatter()
acc_hgt()    
acc_rcs()    

vel_hgt()

ra_dec_acc()    
#det_time_hist()


acc_hist()
hammer_density()
#radec_density()
