import glob
import matplotlib.pyplot as plt
#plt.style.use('dark_background')
import h5py
import numpy as n
import os
import scipy.constants as c
import sys
#import plot_keps_art as ka
#import showers_list as sl
#import dynamic_dist as dd
#import kep2cart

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

def merge_keps(fnames=[],data_dir="./data"):
    #s=sl.iau_showers(verbose=True)
    #print(s.showers["GEM"]["keps"])

    if len(fnames) == 0:
        print("list of kep_collect.h5 files. trying default")
        fnames=glob.glob("%s/2*/*/kep_collect.h5"%(data_dir))
    fnames.sort()
    ho=h5py.File(fnames[0],"r")
    t0s=ho["t0"][()]
    keps=ho["kepler"][()]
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

    ho.close()

    for di in range(1,len(fnames)):
        print(fnames[di])
        ho=h5py.File(fnames[di],"r")
        if "t0" not in ho.keys() or len(ho["t0"][()]) == 0 or "slat" not in ho.keys():
            print("no slat,slon %s"%(fnames[di]))
            ho.close()
            continue
        t0s=n.concatenate((t0s,ho["t0"][()]))
        keps=n.vstack((keps,ho["kepler"][()]))
        kep_std=n.vstack((kep_std,ho["kepler_std"][()]))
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

        if False:
            plt.plot(ho["slon"][()],ho["slat"][()],".")
            plt.show()

        msis_std=n.vstack((msis_std,ho["msis_std"][()]))

        ho.close()

#    dm=dd.energy_dist(keps)
 #   dE=dm.delta_E(s.showers["GEM"]["keps"])

    q=keps[:,0]*(1-keps[:,1])/c.au

    # Tisserand parameter (Jupiter)
    T = (5.2/(keps[:,0]/c.au)) + 2.0*n.cos(n.pi*keps[:,2]/180)*n.sqrt( ((keps[:,0]/c.au)/5.2)*(1-keps[:,1]**2.0) )

    
    gidx = n.where(vels>6)[0]

#    slon=180*n.angle(n.exp(1j*n.pi*slon/180)*n.exp(-1j*n.pi/2))/n.pi

    print("found %d orbits"%(keps.shape[0]))
    lons=180*n.angle(n.exp(1j*n.pi*slon[gidx]/180)*n.exp(-1j*n.pi/2))/n.pi
    lons=(-(lons+90))-90
    
    return({
        "keps":keps[gidx,:],
        "q":q[gidx],
        "rcs":rcs[gidx],
        "bc":bc[gidx],
        "h0":h0[gidx],
        "fn":fn[gidx],
        "path_length":path_length[gidx],
        "zenith_angle":zenith_angle[gidx],
        "Tisserand": T[gidx],
        "keps_std": kep_std[gidx],
        "msis_std": msis_std[gidx],        
        "t0":t0s[gidx],
        "vg":vels[gidx],
        "slat":slat[gidx],
        "slon":lons,
        "sun_lon":sun_lon[gidx]
    })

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

if __name__ == "__main__":

    r=merge_keps()
    plt.plot(r["vg"],r["h0"],".",alpha=0.1)
    plt.show()
    
#    obs_modes()
    t0s=merge_stats()
    #t0s=n.sort(t0s)
    #plt.hist(n.diff(t0s),bins=n.linspace(0,1800,num=1800))
    #plt.show()
#    print(len(t0s))
 #   print(n.min(t0s))
  #  print(n.max(t0s))

    n_days=int(n.ceil((n.max(t0s)-n.min(t0s))/(24*3600)))
   # dt_all = n.array(t0s, dtype='datetime64[s]') 
    dt_all=t0s.astype('datetime64[s]')
    fig, ax = plt.subplots(figsize=(8,4.5))

    cnt,be,ot=ax.hist(dt_all,bins=n_days,label="all (total=%d)"%(len(t0s)),color="C0")
    axc=ax.twinx()
    #axc.spines[["top","left"]].set_visible(False)
    axc.plot(be[0:(len(be)-1)],n.cumsum(cnt),color="C0")
    axc.set_ylabel("Cumulative detections")
 #   ax.hist(dt_all,bins=n_days,label="all")

#    plt.show()

    r=merge_keps()
    import estimate_beta as eb
    r=eb.pr_lifetime(r)
    
    print(n.min(r["t0"]))
    print(n.max(r["t0"]))

    dt_good = n.array(r["t0"], dtype='datetime64[s]') 
    cnt2,be2,ot2=ax.hist(dt_good,bins=n_days,label="high quality (total=%d)"%(len(r["t0"])),color="C1")
    axc.plot(be2[0:(len(be2)-1)],n.cumsum(cnt2),color="C1")

   # ax.spines[['top', 'right']].set_visible(False)
    ax.set_xlabel("Date")
    ax.set_ylabel("Detections per day")
#    ax.set_title("%d meteors"%(len(r["t0"])))
    ax.legend(loc="upper left")


    plt.show()
    print("found %d meteor orbits in catalogue"%(r["keps"].shape[0]))
    
