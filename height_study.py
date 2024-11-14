import level2_keps as l2k
import numpy as n
import matplotlib.pyplot as plt
import h5py
#import plot_keps_art as ka
#import kep2cart as k2c
import scipy.constants as c
import stuffr
#from pymsis import msis

def do_msis_stuff(tv):
    
    dtv=[]
    msis_dates=[]
    for i in range(len(tv)):
        dtv.append(stuffr.unix2date(tv[i]))
        msis_dates.append(n.datetime64(stuffr.unix2date(tv[i])))
        
    msis_hgt=n.linspace(80,110,num=60)
    # lon, lat, h
    data=msis.run(msis_dates, 19, 69, msis_hgt, geomagnetic_activity=1)
    rho=data[:,0,0,:,0]
    plt.figure()
    plt.pcolormesh(msis_dates,msis_hgt,n.log10(rho.T),cmap="turbo")
    plt.colorbar()
    plt.show()


# get level 2 data with keplerians and other info
r=l2k.merge_keps()

h0=n.array(r["h0"],dtype=n.float32)
t0=n.array(r["t0"],dtype=n.float32)
vg=n.array(r["vg"],dtype=n.float32)
za=n.array(r["zenith_angle"],dtype=n.float32)

#idx=n.where( (za>40) & (za < 60))[0]
idx=n.where( (za<90))[0]

ho=h5py.File("data/density_data.h5","w")
ho["h0"]=h0
ho["vg"]=vg
ho["t0"]=t0
ho["zenith_angle"]=za
ho.close()
h0=h0[idx]
vg=vg[idx]
t0=t0[idx]

def create_histogram(h0,t0,vg,n_bins=52,year=-1,vel_bins=20, ddoy=-1):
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
    bg_v, bg_v_std, doy_bins, vg_bins=create_histogram2(h0/1e3,t0,vg,year=-1,n_bins=n_t_bins,hgt_bins=n_vel_bins, ddoy=3)

    if True:
        plt.figure(figsize=(30,6))
        plt.pcolormesh(doy_bins,vg_bins,bg_v.T)
        plt.ylabel("Initial height")
        plt.xlabel("Day of year")        
        plt.title("Background model")
        plt.colorbar()
        plt.tight_layout()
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
    bg_v, bg_v_std, doy_bins, vg_bins=create_histogram(h0/1e3,t0,vg,year=-1,n_bins=n_t_bins,vel_bins=n_vel_bins, ddoy=10)

    if True:
        plt.figure(figsize=(30,6))
        plt.pcolormesh(doy_bins,vg_bins,bg_v.T)
        plt.title("Background model")

        plt.colorbar()
        plt.tight_layout()
        plt.show()


    fig,axs=plt.subplots(8,figsize=(30,6))
    plt.subplots_adjust(hspace=0, right=0.8)
    axi=0
    for yr in range(2016,2024):
        v0, v_std0, doy_bins0, vg_bins0=create_histogram(h0/1e3,t0,vg,year=yr,n_bins=n_t_bins,vel_bins=n_vel_bins)

        if False:
            plt.pcolormesh(v_std0.T)
            plt.colorbar()
            plt.show()

        cb=axs[axi].pcolormesh(doy_bins,vg_bins,(v0-bg_v).T,cmap="seismic",vmin=-5,vmax=5)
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
