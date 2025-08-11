import glob
import matplotlib.pyplot as plt
#plt.style.use('dark_background')
import h5py
import numpy as n
import os
import scipy.constants as c
import sys
from matplotlib.colors import LogNorm
#import plot_keps_art as ka
#import showers_list as sl
#import dynamic_dist as dd
#import kep2cart

# in points - start with the body text size and play around
SMALL_SIZE = 9
MEDIUM_SIZE = 9
BIGGER_SIZE = 9

import matplotlib.font_manager
matplotlib.font_manager.findSystemFonts(fontpaths=None, fontext='ttf')
fpaths = matplotlib.font_manager.findSystemFonts()

#for i in fpaths:
 #   f = matplotlib.font_manager.get_font(i)
  #  print(f.family_name)


plt.rc('font', family="Nimbus Roman")
plt.rc('font', size=SMALL_SIZE)          # controls default text sizes
plt.rc('axes', titlesize=SMALL_SIZE)     # fontsize of the axes title
plt.rc('axes', labelsize=MEDIUM_SIZE)    # fontsize of the x and y labels
plt.rc('xtick', labelsize=SMALL_SIZE)    # fontsize of the tick labels
plt.rc('ytick', labelsize=SMALL_SIZE)    # fontsize of the tick labels
plt.rc('legend', fontsize=SMALL_SIZE)    # legend fontsize
plt.rc('figure', titlesize=BIGGER_SIZE)    

def merge_traj(fnames=[],data_dir="./data"):
    h0=[]
    vels=[]
    
    if len(fnames) == 0:
        print("list of collect.h5 files. trying default")
        fnames=glob.glob("%s/2*/*/collect.h5"%(data_dir))
        
    ho=h5py.File(fnames[0],"r")
    h0=ho["xhats"][()][:,2]
    vels=ho["vels"][()] 
    ho.close()
    
    #plt.plot(vels,h0,".")
    #plt.show()
    
    for di in range(1,len(fnames)):
        print(fnames[di])
        ho=h5py.File(fnames[di],"r")
        print(len(ho["xhats"][()]))
        if "xhats" in ho.keys() and (len(ho["xhats"][()]) > 0) and (ho["xhats"][()].shape[1] == 7):
            h0=n.concatenate((h0,ho["xhats"][()][:,2]))
            vels=n.concatenate((vels,ho["vels"][()]))
        ho.close()
    return({"h0":h0,"vg":vels})

def merge_std(fnames=[],data_dir="/mnt/data/juha/maarsy/"):
    h0=[]
    vels=[]
    
    if len(fnames) == 0:
        print("list of collect.h5 files. trying default")
        fnames=glob.glob("%s/2*/*/collect.h5"%(data_dir))
        
    ho=h5py.File(fnames[0],"r")
    slat_std=ho["slat_std"][()]
    slon_std=ho["slon_std"][()]
    snr=ho["snr"][()]
    rcs=ho["rcs"][()]
    vels=ho["vels"][()]    
    zenith_angle=ho["zenith_angle"][()]
    
    print(len(slat_std))
    print(len(slon_std))
    print(len(snr))
    print(len(rcs))
    ho.close()
    
    #plt.plot(vels,h0,".")
    #plt.show()
    
    for di in range(1,len(fnames)):
        print(fnames[di])
        ho=h5py.File(fnames[di],"r")
#        print(len(ho["slon_std"][()]))
        if "slon_std" in ho.keys() and (len(ho["slon_std"][()]) > 0):
            slon_std=n.concatenate((slon_std,ho["slon_std"][()]))
            slat_std=n.concatenate((slat_std,ho["slat_std"][()]))
            snr=n.concatenate((snr,ho["snr"][()]))
            rcs=n.concatenate((rcs,ho["rcs"][()]))
            vels=n.concatenate((vels,ho["vels"][()]))
            zenith_angle=n.concatenate((zenith_angle,ho["zenith_angle"][()]))
        ho.close()
    plt.hist(vels,bins=100)
    plt.show()
    gidx = n.where(vels>6)[0]
    print(len(gidx))
    return({"slon_std":slon_std[gidx],
            "slat_std":slat_std[gidx],
            "snr":snr[gidx],
            "rcs":rcs[gidx],
            "zenith_angle":zenith_angle[gidx],
            "vels":vels[gidx]})


def merge_stats(fnames=[],data_dir="./data"):
    if len(fnames) == 0:
        print("list of det_stats.h5 files. trying default")
        fnames=glob.glob("%s/2*/*/det_stats.h5"%(data_dir))
    ho=h5py.File(fnames[0],"r")
    t0s=ho["t0"][()]
    ho.close()

    for di in range(1,len(fnames)):
        print(fnames[di])
        ho=h5py.File(fnames[di],"r")
        t0s=n.concatenate((t0s,ho["t0"][()]))
        ho.close()
    return(t0s)

def merge_keps(fnames=[],data_dir="/mnt/data/juha/maarsy", min_vel=6):
    #s=sl.iau_showers(verbose=True)
    #print(s.showers["GEM"]["keps"])
#    print("list of kep_collect.h5 files. trying default")
    if len(fnames) == 0:        
        fnames=glob.glob("%s/2*/*/kep_collect.h5"%(data_dir))
    fnames.sort()
    ho=h5py.File(fnames[0],"r")
    print(fnames[0])
    t0s=ho["t0"][()]
    keps=ho["kepler"][()]
    a_keps=ho["above_atmos_kepler"][()]
    a_kep_std=ho["above_atmos_kepler_std"][()]        
    kep_std=ho["kepler_std"][()]
    bc=n.log10(ho["bc"][()])
    rcs=10.0*n.log10(ho["rcs"][()])
    vels=ho["vels"][()]
    h0=ho["h0"][()]
    fn=ho["fn"][()]
    path_length=ho["path_length"][()]/1e3
    zenith_angle=ho["zenith_angle"][()]
    slat=ho["slat"][()]
    slon=ho["slon"][()]
    sun_lon=ho["sun_lon"][()]
    msis_std=ho["msis_std"][()]

    pose=ho["pose"][()]
    posn=ho["posn"][()]
    posu=ho["posu"][()]
    slon_std=[]
    slat_std=[]


    posu=ho["posu"][()]
    posu=ho["posu"][()]
    posu=ho["posu"][()]    
    
    snr=None
    if "slon_std" in ho.keys():
        slon_std=ho["slon_std"][()]
        slat_std=ho["slat_std"][()]
        snr=ho["snr"][()]
        

    ho.close()
    
    for di in range(1,len(fnames)):
        print(fnames[di])
        ho=h5py.File(fnames[di],"r")
        if ("t0" not in ho.keys()) or (len(ho["t0"][()]) == 0) or ("slat" not in ho.keys()) or ("above_atmos_kepler" not in ho.keys()):
            print("no slat,slon %s"%(fnames[di]))
            ho.close()
            continue
        t0s=n.concatenate((t0s,ho["t0"][()]))
        keps=n.vstack((keps,ho["kepler"][()]))
        a_keps=n.vstack((a_keps,ho["above_atmos_kepler"][()]))        
        kep_std=n.vstack((kep_std,ho["kepler_std"][()]))
        a_kep_std=n.vstack((a_kep_std,ho["above_atmos_kepler_std"][()]))
        bc=n.concatenate((bc,n.log10(ho["bc"][()])))
        rcs=n.concatenate((rcs,10.0*n.log10(ho["rcs"][()])))
        vels=n.concatenate((vels,ho["vels"][()]))
        h0=n.concatenate((h0,ho["h0"][()]))
        fn=n.concatenate((fn,ho["fn"][()]))
        path_length=n.concatenate((path_length,ho["path_length"][()]/1e3))
        zenith_angle=n.concatenate((zenith_angle,ho["zenith_angle"][()]))
        slat=n.concatenate((slat,ho["slat"][()]))
        slon=n.concatenate((slon,ho["slon"][()]))
        sun_lon=n.concatenate((sun_lon,ho["sun_lon"][()]))

        pose=n.concatenate((pose,ho["pose"][()]))
        posn=n.concatenate((posn,ho["posn"][()]))
        posu=n.concatenate((posu,ho["posu"][()]))
        if "slon_std" in ho.keys():
            slon_std=n.concatenate((slon_std,ho["slon_std"][()]))
            slat_std=n.concatenate((slat_std,ho["slat_std"][()]))
            snr=n.concatenate((snr,ho["snr"][()]))
#            slon_std=ho["slon_std"][()]
 #           slat_std=ho["slat_std"][()]        

        if False:
            plt.plot(ho["slon"][()],ho["slat"][()],".")
            plt.show()

        msis_std=n.vstack((msis_std,ho["msis_std"][()]))

        ho.close()

        #    dm=dd.energy_dist(keps)
        #   dE=dm.delta_E(s.showers["GEM"]["keps"])
    if len(h0)>0:
        q=keps[:,0]*(1-keps[:,1])/c.au
        # Tisserand parameter (Jupiter)
        T = (5.2/(keps[:,0]/c.au)) + 2.0*n.cos(n.pi*keps[:,2]/180)*n.sqrt( ((keps[:,0]/c.au)/5.2)*(1-keps[:,1]**2.0) )

    else:
        q=n.array([])
        T=n.array([])
        keps=n.zeros([1,6])        

    # 2024
    # PHASE_OFFSETS +103.1 -55.4 -51.2 -55.1 -49.1 -57.4 -54.1 -59.1 +3.7 +4.7 +8.2 +6.4 +3.2 +6.3 +10.0 +2.1 
    # 2016 
    # PHASE_OFFSETS +103.1 -55.4 -51.2 -55.1 -49.1 -57.4 -54.1 -59.1 -1.8 +4.7 +8.2 +6.4 +3.2 -50.6 +10.0 +2.1
    # 2017
    # PHASE_OFFSETS +103.1 -55.4 -51.2 -55.1 -49.1 -57.4 -54.1 -59.1 -1.8 +4.7 +8.2 +6.4 +3.2 -50.6 +10.0 +2.1 
    # 2019
    # PHASE_OFFSETS +103.1 -55.4 -51.2 -55.1 -49.1 -57.4 -54.1 -59.1 -1.8 +4.7 +8.2 +6.4 +3.2 -50.6 +10.0 +2.1 

    # filter low velocities
    gidx = n.where(vels>min_vel)[0]

#    slon=180*n.angle(n.exp(1j*n.pi*slon/180)*n.exp(-1j*n.pi/2))/n.pi

    print("found %d orbits"%(keps.shape[0]))
    # looks like the angle needs to be shifted towards the sun
    lons=180*n.angle(n.exp(1j*n.pi*slon[gidx]/180)*n.exp(-1j*n.pi/2))/n.pi
    lons=(-(lons+90))-90

    res={
        "keps":keps[gidx,:],
        "a_keps":a_keps[gidx,:],        
        "q":q[gidx],
        "rcs":rcs[gidx],
        "bc":bc[gidx],
        "h0":h0[gidx],
        "fn":fn[gidx],
        "path_length":path_length[gidx],
        "zenith_angle":zenith_angle[gidx],
        "Tisserand": T[gidx],
        "keps_std": kep_std[gidx],
        "a_keps_std":a_kep_std[gidx,:],                
        "msis_std": msis_std[gidx],        
        "t0":t0s[gidx],
        "vg":vels[gidx],
        "slat":slat[gidx],
        "slon":lons,
        "pose":pose[gidx],
        "posn":posn[gidx],
        "posu":posu[gidx],  
        "sun_lon":sun_lon[gidx]
    }
    if len(slon_std)>0:
        res["slon_std"]=slon_std[gidx]
        res["slat_std"]=slat_std[gidx]
        res["snr"]=snr[gidx]

    return(res)
    



def obs_modes():
    t0s=merge_stats()
    t0s=n.sort(t0s)
    ndays=int((n.max(t0s)-n.min(t0s))/3600/24)
    t00=n.min(t0s)
    S=n.zeros([ndays,99])
    for i in range(ndays):
        print(i)
        idx=n.where( (t0s > t00+i*24*3600) & (t0s < t00+(i+1)*24*3600))[0]
        h,hb=n.histogram(n.diff(t0s[idx]),bins=n.linspace(0,100,num=100))
        S[i,:]=h
    plt.pcolormesh(S.T,vmin=0,vmax=100)
    plt.show()
#        plt.show()


def compare_filters():
    fnames=glob.glob("/mnt/data/juha/maarsy/2*/*/collect.h5")
    fnames.sort()
    r0=merge_traj(fnames=fnames)
    

    #plt.plot(r0["vg"],r0["h0"],".")
    #plt.show()
    
    fnames=glob.glob("/mnt/data/juha/maarsy/2*/*/kep_collect.h5")
    r1=merge_keps(fnames=fnames)
    #plt.plot(r1["vg"],r1["h0"],".")
    #plt.show()

    plt.title("n_trajectory %d n_orbit %d"%(len(r0["h0"]),len(r1["h0"])))
    from matplotlib.colors import LogNorm
    plt.figure(figsize=(6.5/2,5/2))
   # plt.subplot(211)
   # plt.title("After trajectory fit (%d)"%(len(r0["h0"])))
   # plt.hist2d(r0["vg"],r0["h0"]/1e3,bins=[n.linspace(0,80,num=100),n.linspace(70,132,num=100)],norm=LogNorm())
  #  plt.xlabel("Geocentric velocity (km/s)")
 #   plt.ylabel("Initial detection height (km)")
#    plt.subplot(212)
    #    plt.plot(r0["vg"],r0["h0"],".")
#    plt.title("After filtering (%d)"%(len(r1["h0"])))
    plt.hist2d(r1["vg"],r1["h0"]/1e3,bins=[n.linspace(0,80,num=100),n.linspace(70,132,num=100)],norm=LogNorm())
    cb=plt.colorbar()
    cb.set_label("Count")
    plt.ylabel("Initial detection height (km)")    
    plt.xlabel("Initial velocity (km/s)")
    #    plt.hist2d(r1["vg"],r1["h0"],bins=100)
    plt.tight_layout()
    #    plt.subplots_adjust(left=0.01,right=0.99,top=0.99,bottom=0.01)
    plt.savefig("figs/before_after.png",dpi=300, bbox_inches="tight")
    plt.show()
    


def obs_stats():
    fnames=glob.glob("/mnt/data/juha/maarsy/2*/*/det_stats.h5")
    t0s=merge_stats(fnames=fnames)
    n_days=int(n.ceil((n.max(t0s)-n.min(t0s))/(24*3600)))

    dt_all=t0s.astype('datetime64[s]')
    
    fig = plt.figure(figsize=(2*244/72,3))
    ax = fig.add_subplot(111)
    ax.set_position([0.0,0.0,1,2])
    cnt,be,ot=ax.hist(dt_all,bins=n_days,label="all",color="C0")
    ax.set_yscale("log")
    ax.set_ylim([100,5e4])
    axc=ax.twinx()
    axc.plot(be[0:(len(be)-1)],n.cumsum(cnt),color="C0")
    axc.set_ylabel("Cumulative detections")
    axc.set_yscale("log")
    axc.set_ylim([100,5e7])    
    r=merge_keps()
    import estimate_beta as eb
    r=eb.pr_lifetime(r)
    
    print(n.min(r["t0"]))
    print(n.max(r["t0"]))

    dt_good = n.array(r["t0"], dtype='datetime64[s]') 
    cnt2,be2,ot2=ax.hist(dt_good,bins=n_days,label="high quality",color="C1")
    axc.plot(be2[0:(len(be2)-1)],n.cumsum(cnt2),color="C1")
    ax.text(n.datetime64("2022-04-01T00:00:00"),200,"computer failure",rotation=90)

   # ax.spines[['top', 'right']].set_visible(False)
    ax.set_xlabel("Date")
    ax.set_ylabel("Detections per day")
#    ax.set_title("%d meteors"%(len(r["t0"])))
    ax.legend(loc="upper left",frameon=False,ncol=2,handlelength=0.8,borderpad=0.1,labelspacing=0.1,columnspacing=0.5)
    
    fig.autofmt_xdate(rotation=25)
    plt.savefig("figs/obs_stats.png",dpi=300, bbox_inches="tight")
    plt.show()
    print("found %d meteor orbits in catalogue"%(r["keps"].shape[0]))


def monthly_pos():
    dl=glob.glob("/mnt/data/juha/maarsy/20*/??")
    print(dl)
    dl.sort()
    di=0
    for d in dl:
        fl=glob.glob("%s/kep_collect.h5"%(d))
        print(d)
        if len(fl)>0:
            r=merge_keps(fnames=fl)
            if len(r["pose"])>370:
                print("plotting")
                plt.scatter(r["pose"],r["posn"],c=r["rcs"],s=1)
                plt.grid()
                
                plt.colorbar()
                plt.axis("equal")
                plt.title(d)
                plt.xlim([-12e3,12e3])
                plt.ylim([-12e3,12e3])
#                plt.show()
                plt.savefig("figs/scatter-%03d.png"%(di))
                plt.close()#show()
                di+=1
                


    
if __name__ == "__main__":
    obs_stats()
    exit(0)
#    monthly_pos()
    fl=glob.glob("/mnt/data/juha/maarsy/20*/*/std_kep_collect.h5")
    fl.sort()
    print(fl)
    #exit(0)
    r=merge_keps(fnames=fl)
    plt.scatter(r["slon_std"],r["slat_std"],c=r["keps_std"][:,3],s=1)
#    plt.scatter(r["slon_std"],r["slat_std"],c=r[""],s=1)    
    plt.colorbar()
    plt.show()
 #   widx=n.where(r["slat_std"]>25)[0]
#    for wi in widx:
  #      print("feh %sbest_fit.png"%(r["fn"][wi].decode("utf-8")))
   #     os.system("feh %sbest_fit.png"%(r["fn"][wi].decode("utf-8")))
    
    plt.scatter(r["vg"],r["slon_std"],c=r["snr"],s=1)
    plt.colorbar()
    plt.show()
    
    plt.xlabel("Velocity (km/s)")
    plt.ylabel("Radiant longitude error std (deg)")    
    plt.show()
    
    plt.subplot(121)
    plt.loglog(r["snr"],r["slon_std"],".",alpha=0.1)
    plt.xlabel("SNR")
    plt.ylabel("Radiant longitude error std (deg)")    
    plt.subplot(122)
    plt.loglog(r["snr"],r["slat_std"],".",alpha=0.1)
    plt.xlabel("SNR")
    plt.ylabel("Radiant latitude error std (deg)")
    plt.tight_layout()
    plt.savefig("figs/radiant_error.png",dpi=300, bbox_inches="tight")
    plt.show()
    
    obs_stats()
#    compare_filters()
    exit(0)
