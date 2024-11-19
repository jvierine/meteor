import level2_keps as l2k
import numpy as n
import matplotlib.pyplot as plt
import h5py
#import plot_keps_art as ka
#import kep2cart as k2c
import scipy.constants as c
import stuffr
from pymsis import msis
import scipy.interpolate as sint

def do_msis_stuff(tv, alts=[85,95,105]):
    dtv=[]
    msis_dates=[]
    for i in range(len(tv)):
        dtv.append(stuffr.unix2date(tv[i]))
        msis_dates.append(n.datetime64(stuffr.unix2date(tv[i])))
        
    msis_hgt=n.linspace(50,150,num=60)
    # lon, lat, h
    data=msis.run(msis_dates, 19, 69, msis_hgt, geomagnetic_activity=1)
    rho=data[:,0,0,:,0]
    #plt.figure()
    #plt.pcolormesh(msis_dates,msis_hgt,n.log10(rho.T),cmap="turbo")
    #plt.colorbar()
    #plt.show()

    dens=n.linspace(5,7.5,num=50)    
    alt_time_density=n.zeros([len(msis_dates),len(dens)],dtype=n.float32)

    for ti in range(rho.shape[0]):
        rho2hgt=sint.interp1d(n.log10(1/rho[ti]),msis_hgt)
        alt_time_density[ti,:]=rho2hgt(dens)

    if False:
        cs=plt.contour(msis_dates,dens,alt_time_density.T,colors="black")
        plt.clabel(cs,cs.levels)
        
        plt.show()
        plt.figure()
        plt.pcolormesh(msis_dates,dens,alt_time_density.T,cmap="turbo")
        plt.ylabel(r"$\log_{10} \rho_a^{-1}$ (m$^3$/kg)")
        plt.xlabel("Date")
        cb=plt.colorbar()
        cb.set_label("Potential height (km)")
        plt.show()
    return(msis_dates,msis_hgt,rho,dens,alt_time_density)    


    


ut0_23=stuffr.date2unix(2023,1,1,0,0,1)
uts=n.linspace(ut0_23,ut0_23+365*24*3600,num=365)
msis_doy=n.linspace(0,365,num=365)
msis_dt,msis_hgt,rho,rho_grid,alt_time_rho=do_msis_stuff(uts)
    

# get level 2 data with keplerians and other info
r=l2k.merge_keps()

h0=n.array(r["h0"],dtype=n.float32)
t0=n.array(r["t0"],dtype=n.float32)
vg=n.array(r["vg"],dtype=n.float32)
za=n.array(r["zenith_angle"],dtype=n.float32)

#idx=n.where( (za>40) & (za < 60))[0]
idx=n.where( (za<80))[0]

ho=h5py.File("data/density_data.h5","w")
ho["h0"]=h0
ho["vg"]=vg
ho["t0"]=t0
ho["zenith_angle"]=za
ho.close()
h0=h0[idx]
vg=vg[idx]
t0=t0[idx]


plt.scatter(vg,h0/1e3,s=1,alpha=0.01)
plt.xlim([10,75])
plt.ylim([75,130])
plt.xlabel("Geocentric velocity (km/s)")
plt.ylabel("Initial detection height (km)")
plt.tight_layout()
plt.savefig("memos/scatter.png")
plt.show()


def create_histogram(h0,t0,vg,n_bins=52,year=-1,vel_bins=20, dvel=-1,ddoy=-1):
    years=[]
    for i in range(len(t0)):
        dtt=stuffr.unix2date(int(t0[i]))
        this_year=dtt.timetuple().tm_year
        years.append(this_year)

    years=n.array(years)
    
    if year != -1:
        print(year)
        idx=n.where(years == year)[0]

        h0=h0[idx]
        t0=t0[idx]
        vg=vg[idx]                
        
    doy=[]
    for i in range(len(t0)):
        dtt=stuffr.unix2date(int(t0[i]))
        doy.append(dtt.timetuple().tm_yday)
    doy=n.array(doy)
    doy_bins = n.linspace(0,365,num=n_bins)

    
    n_days=365/n_bins/2
    if ddoy != -1:
        n_days=ddoy
    if n_days < 1:
        
        n_days=1
    
    vgs=n.linspace(10,72,num=vel_bins)
    dvg = n.diff(vgs)[0]

    if dvel != -1:
        dvg=dvel
        
    vel_hist = n.zeros([len(doy_bins),len(vgs)])
    vel_hist_std = n.zeros([len(doy_bins),len(vgs)])    

    if False:
        plt.hist(h0,bins=100)
        plt.show()
    for i in range(len(doy_bins)):
        idx=n.where(n.abs(doy-doy_bins[i])<n_days)[0]
        for j in range(len(vgs)):
            h00 = h0[idx]
            vg0 = vg[idx]
            idx2=n.where( n.abs(vg0 - vgs[j]) < dvg )[0]
            vel_hist[i,j]=n.median(h00[idx2])
#            vel_hist[i,j]=n.mean(h00[idx2])            
            vel_hist_std[i,j]=n.std(h00[idx2])

    if False:
        plt.pcolormesh(doy_bins,vgs,vel_hist.T)
        plt.colorbar()
        plt.show()
    return(vel_hist,vel_hist_std,doy_bins,vgs)




def create_histogram2(h0,t0,vg,n_bins=52,year=-1,hgt_bins=20, ddoy=-1):
    years=[]
    for i in range(len(t0)):
        dtt=stuffr.unix2date(int(t0[i]))
        this_year=dtt.timetuple().tm_year
        years.append(this_year)

    years=n.array(years)
    
    if year != -1:
        print(year)
        idx=n.where(years == year)[0]

        h0=h0[idx]
        t0=t0[idx]
        vg=vg[idx]                
        
    doy=[]
    for i in range(len(t0)):
        dtt=stuffr.unix2date(int(t0[i]))
        doy.append(dtt.timetuple().tm_yday)
    doy=n.array(doy)
    doy_bins = n.linspace(0,365,num=n_bins)

    n_days=365/n_bins/2
    if ddoy != -1:
        n_days=ddoy
    if n_days < 1:
        n_days=1
    
    hgts=n.linspace(80,120,num=hgt_bins)
    dhgt = n.diff(hgts)[0]
    vel_hist = n.zeros([len(doy_bins),len(hgts)])
    vel_hist_std = n.zeros([len(doy_bins),len(hgts)])    

    if False:
        plt.hist(h0,bins=100)
        plt.show()
    for i in range(len(doy_bins)):
        idx=n.where(n.abs(doy-doy_bins[i])<n_days)[0]
        for j in range(len(hgts)):
            h00 = h0[idx]
            vg0 = vg[idx]
            idx2=n.where( n.abs(h00 - hgts[j]) < dhgt )[0]
            vel_hist[i,j]=n.median(vg0[idx2])
            vel_hist_std[i,j]=n.std(vg0[idx2])

    return(vel_hist,vel_hist_std,doy_bins,hgts)


def doy_hgt():
    n_t_bins=365
    n_vel_bins=20
    bg_v, bg_v_std, doy_bins, vg_bins=create_histogram2(h0/1e3,t0,vg,year=-1,n_bins=n_t_bins,hgt_bins=n_vel_bins, ddoy=10)

    if True:
#        plt.figure()
        fig,ax=plt.subplots(figsize=(30,6),constrained_layout=False)
        im=ax.pcolormesh(doy_bins,vg_bins,bg_v.T)
        ax.set_title("Background model (2016-2023)")
        cbar=fig.colorbar(im,ax=ax)
        cbar.set_label("Mean geocentric velocity (km/s)")
        ax.set_ylabel("Height (km)")

        cs2=ax.contour(doy_bins,vg_bins,bg_v.T,colors="black",levels=[20,40,60])
        ax.clabel(cs2, cs2.levels,fmt=r" %1.0f km/s ")
        ax.set_ylim([n.min(vg_bins),n.max(vg_bins)])


#        ax2=ax.twinx()
        cs1=ax.contour(msis_doy,msis_hgt,n.log10(rho.T),colors="brown",levels=[-8,-7,-6,-5])
        ax.clabel(cs1, cs1.levels,fmt=r"      %1.1f $\log_{10}$ kg/m$^3$    ")
        ax.set_ylim([n.min(vg_bins),n.max(vg_bins)])
        #ax.set_ylabel("")
        #ax2.get_yaxis().set_ticks([])
        ax.set_xlabel("Day of year")        
        #plt.title("Background model")
        #plt.colorbar()
#        plt.tight_layout()
        plt.show()


    


    fig,axs=plt.subplots(8,figsize=(30,6))
    plt.subplots_adjust(hspace=0, right=0.8)
    axi=0
    for yr in range(2016,2024):
        v0, v_std0, doy_bins0, vg_bins0=create_histogram2(h0/1e3,t0,vg,year=yr,n_bins=n_t_bins,hgt_bins=n_vel_bins)

        if False:
            plt.pcolormesh(v_std0.T)
            plt.colorbar()
            plt.show()

        cb=axs[axi].pcolormesh(doy_bins,vg_bins,(bg_v-v0).T,cmap="seismic",vmin=-5,vmax=5)
        if axi==0:
            cax= plt.axes([0.85,0.1,0.01,0.8])
            cbh=plt.colorbar(cb,cax=cax)
            cbh.set_label("Mean velocity - Velocity (km/s)")
    #    cb=plt.colorbar()
    #    cb.set_label("Initial height-Avg initial height")    
        if False:
            plt.contour(doy_bins, vg_bins, v_std0.T, levels=[2,5,10],colors='k')

        ax2=axs[axi].twinx()
        ax2.set_ylabel(yr)
        ax2.get_yaxis().set_ticks([])

        if axi==4:
            axs[axi].set_ylabel("Initial height (km)")
    #    axs[axi].set_title(yr)


    #    axs[axi].set_ylabel("Geocentric velocity")
        if axi < 7:
            axs[axi].get_xaxis().set_ticks([])
        else:
            axs[axi].set_xlabel("Day of year")

        #plt.tight_layout()
        #plt.show()
        axi+=1
    plt.show()


def doy_vel():
    n_t_bins=365
    n_vel_bins=20
    dvel=-1

    bg_v, bg_v_std, doy_bins, vg_bins=create_histogram(h0/1e3,t0,vg,year=-1,n_bins=n_t_bins,vel_bins=n_vel_bins, ddoy=20, dvel=dvel)

    if True:
        fig,ax=plt.subplots(figsize=(30,6))#,constrained_layout=True)        
        im=ax.pcolormesh(doy_bins,vg_bins,bg_v.T)
        ax.set_title("Background model (2016-2023)")
        cbar=fig.colorbar(im,ax=ax)
#        im=ax.pcolormesh(doy_bins,vg_bins,bg_v.T)
#        cbar=fig.colorbar(im,ax=ax)
        cbar.set_label("Mean meteor head echo initial height (km)")
        ax.set_ylabel("Meteor geocentric velocity (km/s)")
        ax.set_xlabel("Day of year")
        cs1=ax.contour(doy_bins,vg_bins,bg_v.T,colors='black',levels=[90,95,100,105])        
        ax.clabel(cs1,cs1.levels,fmt="  %d km  ")
        ax2=ax.twinx()
        #        ax2.plot(msis_doy,rhog3[:,0],color="black")
        #        ax2.plot(msis_doy,rhog3[:,1],color="black")
        #        ax2.plot(msis_doy,rhog3[:,2],color="black")        
        cs=ax2.contour(msis_doy,rho_grid,alt_time_rho.T,colors="blue")        
        ax2.clabel(cs,cs.levels,fmt="  %d km  ")
        ax2.set_ylabel(r"Inverse MSIS density $\log_{10} \rho_a^{-1}$ (m$^3$/kg)")
        ax2.yaxis.label.set_color('blue')
#        plt.colorbar()
#        plt.tight_layout()
        plt.show()


    fig,axs=plt.subplots(8,figsize=(30,6))
    plt.subplots_adjust(hspace=0, right=0.8)
    axi=0
    for yr in range(2016,2024):
        v0, v_std0, doy_bins0, vg_bins0=create_histogram(h0/1e3,t0,vg,year=yr,n_bins=n_t_bins,vel_bins=n_vel_bins, dvel=dvel)

        if False:
            plt.pcolormesh(v_std0.T)
            plt.colorbar()
            plt.show()

        vdiff=(v0-bg_v)
            
        cb=axs[axi].pcolormesh(doy_bins,vg_bins,vdiff.T,cmap="seismic",vmin=-5,vmax=5)
        if axi==0:
            cax= plt.axes([0.85,0.1,0.01,0.8])
            cbh=plt.colorbar(cb,cax=cax)
            cbh.set_label("Initial height - Mean inital height (km)")
    #    cb=plt.colorbar()
    #    cb.set_label("Initial height-Avg initial height")    
        if False:
            plt.contour(doy_bins, vg_bins, v_std0.T, levels=[2,5,10],colors='k')

        ax2=axs[axi].twinx()
        ax2.set_ylabel(yr)
        ax2.get_yaxis().set_ticks([])

        if axi==4:
            axs[axi].set_ylabel("Geocentric velocity (km/s)")
    #    axs[axi].set_title(yr)


    #    axs[axi].set_ylabel("Geocentric velocity")
        if axi < 7:
            axs[axi].get_xaxis().set_ticks([])
        else:
            axs[axi].set_xlabel("Day of year")

        #plt.tight_layout()
        #plt.show()
        axi+=1
    plt.show()

doy_hgt()

doy_vel()

