from pymsis import msis
from pymsis import utils
import os
from pathlib import Path

# pymsis otherwise downloads its solar/geomagnetic indices into the installed
# package directory, which is read-only inside the explorer service sandbox.
utils._F107_AP_PATH = Path(os.environ.get("PYMSIS_F107_AP_PATH", str(utils._F107_AP_PATH)))
import matplotlib
import maarsy_config as mc
if not mc.opts.interactive:
    matplotlib.use('Agg')
else:
    print("interactive plots")
    
import matplotlib.pyplot as plt
import numpy as n
import h5py
import scipy.interpolate as interp
import scipy.optimize as so
import scipy.constants as c
import scipy.interpolate as sint

import fastecef2h
import jcoord

from mpi4py import MPI
from select_user_defined_region import user_region_mask_for_gidx

comm = MPI.COMM_WORLD
size = comm.Get_size()
rank = comm.Get_rank()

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

def snr_correct(rangev,snr,plot=False):
    """
    when sampling rate is matched to code bit length, there is a loss of snr due to 
    fractional range gate missmatch with the code. The worst case scenario is that 6 dB is lost
    """
    if mc.sampling_rate == 500e3:
#        print("correcting snr")
        range_gate = rangev/mc.range_gate
        rgf=n.minimum(n.ceil(range_gate)-range_gate,range_gate-n.floor(range_gate))
        snr2 = snr/((1.0-rgf)**2.0)
        if plot:
            plt.figure()
            plt.plot(1/((1-rgf)**2.0))
            plt.plot(10.0*n.log10(snr))
            plt.show()
            plt.figure()
            plt.plot(snr,range_gate)
            plt.plot(snr2,range_gate)
            plt.show()        

            plt.figure()
            plt.plot(snr,rangev)
            plt.plot(snr2,rangev)
            plt.show()
            
        return(snr2)        
    else:
        return(snr)

def estimate_rcs(hex_l, hex_m, anemone_l, anemone_m):
    pass

def correlation_from_covariance(covariance):
    """
    from github.com/wiso
    """
    v = n.sqrt(n.diag(covariance))
    outer_v = n.outer(v, v)
    correlation = covariance / outer_v
    correlation[covariance == 0] = 0
    return(correlation)


def cluster(ea,no,up,t,snr,plot=True, n_min_meas=10, n_samples=10):
    """
    Come up with a reliable clustering algorithm that works
    This one does something like this:
    for n_samples iterations:
       start with three random measurements
       while more measurements to add:
         fit measurements, ignore outliers
         if more than 2 outliers, don't accept new measurement
         adding one random measurement

    """
    if (len(ea) < n_min_meas):
        print("not enough measurements")
        return([],None,None)

    idx=n.arange(len(ea),dtype=n.int64)

    x0s=[]
    v0s=[]
    best_n=0
    best_x0=n.array([0,0,0])
    best_v0=n.array([0,0,0])
    best_cluster_idx=n.array([],dtype=n.int64)
    print("clustering measurements")
    for i in range(n_samples):
        random_idx=n.random.permutation(idx)
        test_idx=random_idx[0:3]
        cluster_idx=test_idx

        for k in range(len(ea)-3):
            x0,v0,bidx=initial_guess(ea[test_idx],no[test_idx],up[test_idx],t[test_idx],snr[test_idx],use_stds=True)
#            print(bidx)
            if len(bidx) < 2 and len(test_idx)-1 > 3:
                cluster_idx = n.setdiff1d(test_idx,test_idx[bidx])
            if len(bidx) < 2:
                # if only a few outliers, let's add this.
                cluster_idx=test_idx
            # let's try adding a new measurement    
            test_idx=n.concatenate((cluster_idx,[random_idx[k+3]]))

        x0,v0,bidx=initial_guess(ea[cluster_idx],no[cluster_idx],up[cluster_idx],t[cluster_idx],snr[cluster_idx],use_stds=False)
        if len(cluster_idx) > best_n:
            best_cluster_idx=cluster_idx
            best_x0=x0
            best_v0=v0
            best_n=len(cluster_idx)
    best_cluster_idx=n.sort(best_cluster_idx)
    if plot:
        plt.subplot(221)
        plt.plot(t,ea,".",label="all")
        plt.plot(t,best_x0[0]+best_v0[0]*t)
        plt.plot(t[best_cluster_idx],ea[best_cluster_idx],".",label="clustered")
        plt.legend()
        plt.subplot(222)
        plt.plot(t,no,".")
        plt.plot(t,best_x0[1]+best_v0[1]*t)
        plt.plot(t[best_cluster_idx],no[best_cluster_idx],".")
        plt.subplot(223)
        plt.plot(t,up,".")
        plt.plot(t,best_x0[2]+best_v0[2]*t)
        plt.plot(t[best_cluster_idx],up[best_cluster_idx],".")
        plt.show()
    
    if len(best_cluster_idx) >= n_min_meas:
        return(best_cluster_idx,best_x0,best_v0)
    else:
        return([],None,None)
        

def initial_guess(ea,no,up,t,snr,plot=False,stds=[500,500,300],use_stds=False):
    """
    We fit a simple linear trajectory with constant velocity
    so that we can get a good initial estimate for
    entry velocity and position of meteor.
    """
    # three iterations with outlier removal
    nmeas=len(ea)
    A0=n.zeros([nmeas,2])
    tnorm=t#-n.min(t)
    A0[:,0]=1.0
    A0[:,1]=tnorm

    w=n.repeat(1,nmeas)
    A1=n.copy(A0)
    bidx=n.array([],dtype=n.int64)
    for i in range(3):
        xhat_ea=n.linalg.lstsq(A1,ea,rcond=None)[0]
        xhat_no=n.linalg.lstsq(A1,no,rcond=None)[0]
        xhat_up=n.linalg.lstsq(A1,up,rcond=None)[0]
        resid_ea=ea-n.dot(A1,xhat_ea)
        resid_no=no-n.dot(A1,xhat_no)
        resid_up=up-n.dot(A1,xhat_up)
        std_ea=1.4*n.median(n.abs(resid_ea))
        std_no=1.4*n.median(n.abs(resid_no))
        std_up=1.4*n.median(n.abs(resid_up))
        if use_stds:
            bidx=n.where( (n.abs(resid_ea)>2.5*stds[0]) | (n.abs(resid_no)>2.5*stds[1]) | (n.abs(resid_up)>2.5*stds[2]) )[0]
        else:
            bidx=n.where( (n.abs(resid_ea)>2.5*std_ea) | (n.abs(resid_no)>2.5*std_no) | (n.abs(resid_up)>2.5*std_up) )[0]
        w[bidx]=0.0

        for j in range(nmeas):
            A1[i,:]=w[j]*A0[i,:]

    x0_guess=n.array( [xhat_ea[0], xhat_no[0], xhat_up[0]] )
    v0_guess=n.array( [xhat_ea[1],xhat_no[1],xhat_up[1]] )
#    print(x0_guess)        
    if plot:
        plt.subplot(221)
        plt.plot(t,ea,".")
        plt.plot(t,n.dot(A0,xhat_ea))
        plt.title(n.std(n.dot(A0,xhat_ea)-ea))
        plt.subplot(222)
        plt.plot(t,no,".")
        plt.plot(t,n.dot(A0,xhat_no))
        plt.title(n.std(n.dot(A0,xhat_no)-no))        
        plt.subplot(223)
        plt.plot(t,up,".")
        plt.plot(t,n.dot(A0,xhat_up))
        plt.show()

    return(x0_guess, v0_guess, bidx)


class msis_trajectory:
    """
    Fit radar observables to a meteor trajectory in ECEF
    """
    def __init__(self,obs_lat=35,obs_lon=106,obs_alt=1.0):
        # todo make this an option
        # this needs to be within a few degrees of the observation location
        # as these coordinates are used to make the polynomial
        # conversion of position to altitude
        self.obs_lat=obs_lat
        self.obs_lon=obs_lon
        self.obs_alt=obs_alt        
        self.version=1.0

        self.set_date(date0=n.datetime64("2023-09-01T12:00"))       

#        self.p_0=jcoord.geodetic2ecef(obs_lat,obs_lon,95e3)
        
        # compute coefficients for fast polynomial conversion from ECEF to height
        #        self.ecef2h=fastecef2h.get_fastecef2h(self.p_0)

        self.enu2h=fastecef2h.get_fastenu2h(n.array([0,0,95e3]),
                                            self.obs_lat,
                                            self.obs_lon,
                                            self.obs_alt,
                                            dx=100e3)        

    def set_date_unix(self, t0):#date0=n.datetime64("2023-09-01T12:00")):
        # set msis density for this observation date
        epoch=n.datetime64("1970-01-01T00:00:00")
        time_delta=n.timedelta64(int(1e6*t0),"us")
        date0=epoch+time_delta
        #print("setting msis time to")
        self.set_date(date0)
#        print(date0)

    def set_date(self, date0=n.datetime64("2023-09-01T12:00"),debug_date=False):
        """
        set date and precalculate msis density profile for specific date
        """
        if debug_date:
            print("setting msis time to")
            print(date0)
        h=n.linspace(10,200,num=200)
        
        try:
            data=msis.run([date0], lons=mc.coords["lon"], lats=mc.coords["lat"], alts=h, geomagnetic_activity=1)
        except:
            # download indices if needed
            utils.download_f107_ap()
            data=msis.run([date0], lons=mc.coords["lon"], lats=mc.coords["lat"], alts=h, geomagnetic_activity=1)

        self.rho=data[0,0,0,:,0]
        self.rhof=interp.interp1d(h*1e3,self.rho)
        
        
    def create_msis_file(self, plot=False):
        msis_dates = n.array([n.datetime64("2023-01-01T12:00"),n.datetime64("2023-04-01T12:00"),n.datetime64("2023-06-20T12:00"),n.datetime64("2023-09-01T12:00")])

        hgt=n.linspace(0,200,num=200)
        # lon, lat, h
        data=msis.run(msis_dates, self.obs_lon, self.obs_lat, hgt, geomagnetic_activity=-1)
#        print(data.shape)    
        rho=data[0,0,0,:,0]

        # todo, make this position dependent
        ho=h5py.File(self.msisfile,"w")
        ho["hgt"]=hgt
        ho["rho"]=rho
        ho.close()

        if plot:
            plt.semilogx(data[0,0,0,:,0],hgt,label="Winter")
            plt.semilogx(data[1,0,0,:,0],hgt,label="Spring")
            plt.semilogx(data[2,0,0,:,0],hgt,label="Summer")
            plt.semilogx(data[3,0,0,:,0],hgt,label="Fall")    
            plt.xlabel("Atmospheric density (kg/m$^3$)")
            plt.ylabel("Height (km)")
            plt.axhline(80,color="gray")
            plt.axhline(120,color="gray")
            plt.ylim([50,150])
            plt.legend()
            plt.title("MSIS-2.0 Atmospheric Density")
            plt.grid()
            plt.tight_layout()    
            plt.savefig("figs/atmospheric_density.png",dpi=300)
            plt.show()

    def rho_a(self,h):#, date0=n.datetime64("2023-09-01T12:00")):
        """
        return atmospheric density
        hgt in meters
        restrict to 0..200 km
        """
        if h < 0:
            h=0
        if h>200e3:
            h=200e3
        return(self.rhof(h))


        
    
    def reverse_model(self,
                      p0=[0,0,120e3],  # initial position  
                      v0=[0,0,-70e3],  # initial velocity
                      rho_m_r=0.1,     # reduced meteoroid density * radius (mass/area)
                      max_height=140e3, # maximum height. 
                      dt=1e-3,         # time-step for evaluation of the trajectory
                      max_t=10,
                      plot=False       # plot the trajectory
                      ):
        """
        propagate to the top of the atmosphere
        """
        ps = []
        h=self.enu2h(p0)
        # unit vector
        u=n.linalg.norm(v0)
        u0=v0/u

        us = []
        p_prev = p0
        ts=[]
        t=0
        while( (n.abs(t) <= max_t) and (p_prev[2]<max_height) ):
#            print(t)
            rho_m_r_t = rho_m_r
            # propagate object backwards
            # rho_m_r is meteoroid density multiplied with meteoroid radius
            k = (3/4)*(self.rho_a(h)/rho_m_r)
   #         print(self.rho_a(h))
            # distance that we move forward in 1 ms
            us.append(u)
#            u = 1/((1/u)-k*dt)
  #          print(u)
 #           print(p_prev)
            u = u/(1-u*k*dt)
            x_1ms = -n.log(1-k*dt*u)/k
#            print(x_1ms)
            p_1ms = -u0*x_1ms + p_prev
            ps.append(p_prev)
            p_prev=p_1ms
            ts.append(t)
            t-=dt
            # update height
            h = self.enu2h(p_1ms)#[2]

        ts=n.array(ts)
        ps=n.array(ps)
        us=n.array(us)
#        r = rho_m_r/rho_m
 #       mass = rho_m*(4/3)*n.pi*(r**3.0)
        if plot:
            plt.plot(ts,us/1e3)
  #          plt.title("Dynamic mass: %1.2g kg  (assuming 1000 kg/m$^3$)\n $\\rho_m r$ = %1.2g (kg/m$^2$)"%(mass,rho_m_r))
            plt.xlabel("Time (s)")
            plt.ylabel("Velocity (km/s)")
            plt.show()
        return(ts,ps,us,u0)

    
    def forward_model(self,
                      p0=[0,0,120e3],  # initial position  
                      v0=[0,0,-70e3],  # initial velocity
                      rho_m_r=0.1,     # reduced meteoroid density * radius (mass/area)
                      alpha=0,         # don't touch this! 
                      max_t=0.5,       # maximum duration. 
                      rho_m=1000.0,    # 1000 kg/m^3, used only for plotting. 
                      dt=1e-3,         # time-step for evaluation of the trajectory
                      plot=False       # plot the trajectory
                      ):
        """
        Atmospheric drag only.
        Ignore Magnus effect.
        """
        # positions
        ps = []
        h=self.enu2h(p0)
        # unit vector towards meteor direction 
        u=n.linalg.norm(v0)
        u0=v0/u

        us = []
        p_prev = p0
        ts=[]
        t=0
        while(t <= max_t):
            rho_m_r_t = rho_m_r*n.exp(-alpha*t)
            # propagate object forward
            # rho_m_r is meteoroid density multiplied with meteoroid radius
            k = (3/4)*(self.rho_a(h)/rho_m_r)
            # distance that we move forward in 1 ms
            us.append(u)
            u = 1/((1/u)+k*dt)
            x_1ms = n.log(k*dt*u + 1)/k
            # move forward
            p_1ms = u0*x_1ms + p_prev
            ps.append(p_prev)
            p_prev=p_1ms
            ts.append(t)
            t+=dt
            # update height
            h = self.enu2h(p_1ms)#[2]

        ts=n.array(ts)
        ps=n.array(ps)
        us=n.array(us)
        r = rho_m_r/rho_m
        mass = rho_m*(4/3)*n.pi*(r**3.0)
        if plot:
            plt.plot(ts,us/1e3)
            plt.title("Dynamic mass: %1.2g kg  (assuming 1000 kg/m$^3$)\n $\\rho_m r$ = %1.2g (kg/m$^2$)"%(mass,rho_m_r))
            plt.xlabel("Time (s)")
            plt.ylabel("Velocity (km/s)")
            plt.show()
        return(ts,ps,us)

    def forward_model_maarsy(self,
                             pos0,
                             v0,
                             rho_m_r,
                             time_vec,
                             ipp=1e-3,
                             wavelength=5.603597345794393,
                             rho_m=1e3):
        """
         Evaluate e,n,u positions and pulse-to-pulse doppler
        """
        dt=mc.ipp
        # numerically propagate meteor with atmospheric drag
        m_t, m_p, m_u=self.forward_model(p0=pos0,
                                         v0=v0,
                                         rho_m_r=rho_m_r,
                                         max_t=n.max(time_vec)+10*mc.ipp,
                                         rho_m=rho_m,     # assumption of meteor density, 
                                         dt=dt)           # not really used here, as we estimate pressure on meteor surface: (rho_m * r) (kg/m^3)*m = kg/m^2

        n_t=len(time_vec)
        zpp_model=n.zeros([1,n_t],dtype=n.complex64)
        tau=mc.ipp
        posfun_e=interp.interp1d(m_t, m_p[:,0])
        posfun_n=interp.interp1d(m_t, m_p[:,1])
        posfun_u=interp.interp1d(m_t, m_p[:,2])

        model_pos = n.vstack([posfun_e(time_vec),posfun_n(time_vec),posfun_u(time_vec)])
        # distance from transmitter to meteor
        L = n.linalg.norm(model_pos,axis=0)

        # iterate to include approximate speed of light propagation time
        model_pos = n.vstack([posfun_e(time_vec+L/c.c),posfun_n(time_vec+L/c.c),posfun_u(time_vec+L/c.c)])
        model_pos_tau = n.vstack([posfun_e(time_vec+tau),posfun_n(time_vec+tau),posfun_u(time_vec+tau)])
        
        # distance from transmitter to meteor
        L_tau = n.linalg.norm(model_pos_tau,axis=0)

        # iterate to include approximate speed of light propagation time
        #model_pos_tau = n.vstack([posfun_e(time_vec+tau+L_tau/c.c),posfun_n(time_vec+tau+L_tau/c.c),posfun_u(time_vec+tau+L_tau/c.c)])

        zpp_model[0,:] = n.exp(-1j*2.0*n.pi*(L - L_tau)/mc.lam)*n.exp(-1j*2.0*n.pi*(L - L_tau)/mc.lam)

        return({"posfun_e":posfun_e,
                "posfun_n":posfun_n,
                "posfun_u":posfun_u,
                "model_t":m_t,
                "pos_e":model_pos[0,:],
                "pos_n":model_pos[1,:],
                "pos_u":model_pos[2,:],
                "zpp":zpp_model
                })

    def fit_drag_model(self,
                       fname="test_data/20231212_003545766_event.ud3.h5",
                       flip_en=True,
                       plot_fit=True,
                       rho_m=1000,
                       ):
        h=h5py.File(fname,"r")

        # if no position, then ignore.
        if "pos_e" not in h.keys():
            print("pos_e key not found. ignoring")
            h.close()
            return
        
        # set msis density for this observation date
        self.set_date_unix(h["t0"][()])#_unix(self, t0)

        
        # figure out what range resolution we have
        reso=300
        if "rvec" in h.keys():
            rv=h["rvec"][()]
            reso=rv[1]-rv[0]
        print("resolution %1.2f"%(reso))

        # if already analyzed, we might want to ignore.
        # now: always reanalyze all!
        ignore_analyzed=False
        if ignore_analyzed:
            # tbd, reanalyze high res
            if "msis_xhat" in h.keys() and reso > 290:
                print("%s already analyzed"%(fname))
                h.close()
                return

        # match function
        mf=n.copy(h["anemone_mf"][()])
        # good measurement indices
        gidx=n.copy(h["gidx"][()])
        user_region_mask = user_region_mask_for_gidx(h, gidx=gidx, ipp=mc.ipp)
        if not n.all(user_region_mask):
            print("user defined range-time region keeps %d/%d measurements" %
                  (n.count_nonzero(user_region_mask), len(user_region_mask)))
            gidx = gidx[user_region_mask]
            mf = mf[user_region_mask]
        if len(gidx) < 5:
            print("too few measurements after user defined range-time region. ignoring measurement")
            h.close()
            return
        
        # how many positions have a bad coherence
        bad_fraction=n.sum(mf<0.8)/len(mf)
        bad_coh_idx=n.where( mf < 0.8)[0]
        
        # 
        if (len(gidx) < 5) or (bad_fraction > 0.3):
            print("too short or too many bad coherences. ignoring measurement")
            h.close()
            return

        # measured positions
        pos_e=h["pos_e"][()][user_region_mask]
        pos_n=h["pos_n"][()][user_region_mask]
        pos_u=h["pos_u"][()][user_region_mask]
        
        # are n and e flipped? 
        if flip_en:
            pe = n.copy(-pos_n)
            pn = n.copy(-pos_e)
            pos_e=pe
            pos_n=pn
        
        # time and snr need to be indexed, positions are already indexed by aoa
        t_idx=h["t_idx"][gidx]
        snr=h["snr"][gidx]

#        cx0,cv0=cluster(pos_e, pos_n, pos_u, t_idx*mc.ipp, snr)

        snr_weight=n.copy(snr)
        # do not overweight extremely high snr, as they are not as good as linearized
        # error theory would indicate
        snr_weight[snr_weight>100]=100

        zpp=n.copy(h["zpp"][()])
        zpp=zpp[:,gidx]

        time_vec = t_idx*mc.ipp
        
        # guess for position uncertainty
        global e_std, n_std, u_std, a_std, e_resid, n_resid, u_resid, a_resid, resid_snr
        e_std=1e3
        n_std=1e3
        u_std=1e3
        a_std=0.1
        
        # use a linear least-squares fit to guess what the initial position and initial
        # velocity is
#        x0,v0,bidx=initial_guess(pos_e,
 #                                pos_n,
  #                               pos_u,
   #                              time_vec,                        
    #                             snr,
     #                            plot=False)

        # cluster measurements that belong together
        idx,x0,v0=cluster(pos_e,
                          pos_n,
                          pos_u,
                          time_vec,                        
                          snr,
                          plot=False)
        if len(idx) == 0:
            print("no clustering found")
            h.close()
            return()

        print("fitting trajectory")
        # original
        pos_eo=n.copy(pos_e)
        pos_no=n.copy(pos_n)
        pos_uo=n.copy(pos_u)
#        range_mo = n.sqrt(pos_eo**2.0 +  pos_no**2.0 + pos_uo**2.0)
        
        time_veco=n.copy(time_vec)
        zppo=n.copy(zpp)
        
        pos_e=pos_e[idx]
        pos_n=pos_n[idx]
        pos_u=pos_u[idx]
#        range_m = range_mo[idx]
        time_vec=time_vec[idx]
        snr=snr[idx]
        zpp=zpp[:,idx]
        snr_weight=snr_weight[idx]
        # direction cosines from imaging
        # original positions
        anemone_lo=n.copy(h["anemone_l"][()])[user_region_mask]
        anemone_mo=n.copy(h["anemone_m"][()])[user_region_mask]
        hex_lo=n.copy(h["hex_l"][()])[user_region_mask]
        hex_mo=n.copy(h["hex_m"][()])[user_region_mask]
        m_range = h["rvec"][()][0]
        # clustered subset of positions
        anemone_l=anemone_lo[idx]
        anemone_m=anemone_mo[idx]
        hex_l=hex_lo[idx]
        hex_m=hex_mo[idx]
        
        u0=v0/n.linalg.norm(v0)
        vabs=n.linalg.norm(v0)

        min_alt=n.min(pos_u)-2e3
        #        global sprev
        #       sprev=1e99
        debug_ss=False
        snr_dB=10.0*n.log10(snr)
        up_w = 4**2.0             
        def ss(x,est_std=False):
  #          global sprev
            pos0=x[0:3]
            v0=x[3:6]
            rho_m_r=x[6]

            model=self.forward_model_maarsy(pos0,v0,rho_m_r,time_vec)

            e_var=1/snr_weight
            n_var=1/snr_weight
            u_var=1/(snr_weight*up_w)
            ph_var=1/((1000**2)*snr_weight)
            # up directions is about 4 times better than e-w and n-s
            # in terms of measurement error std


            s=n.sum( (1/e_var)*(model["pos_e"]-pos_e)**2.0 +
                     (1/n_var)*(model["pos_n"]-pos_n)**2.0 +
                     (1/u_var)*(model["pos_u"]-pos_u)**2.0)

            # pulse to pulse doppler phase is about 600 times better in terms of
            # measurement uncertainty std compared to e-w and n-s
            sphase=n.sum( (1/ph_var)*n.angle( n.exp(1j*n.angle(zpp[0,:]))*n.exp(-1j*n.angle(model["zpp"][0,:])))**2.0 )

#            sphase=(1000**2)*n.sum( snr_weight*n.angle( n.exp(1j*n.angle(zpp[0,:]))*n.exp(-1j*n.angle(model["zpp"][0,:])))**2.0 )
            
            if debug_ss:
                print("sphase/s %1.2f"%(sphase/s))
            s+=sphase
            
            # also fit for smoothness of snr, as mismatched range gates affect snr
            if reso > 290:#mc.sampling_rate == 500e3:
                rcs_dist = n.sqrt(model["pos_e"]**2.0 + model["pos_n"]**2.0 + model["pos_u"]**2.0)
                snrc=snr_correct(rcs_dist-m_range, snr)
                sreg=1e6*n.sum(n.abs(n.diff(10.0*n.log10(snrc))))
                #                print(s)
                #               print(sreg)
                if debug_ss:
                    print("sreg/s %1.2f"%(sreg/s))
                s+=sreg

#            print(s)
            if est_std:
                global e_std, n_std, u_std, a_std, e_resid, n_resid, u_resid, a_resid,resid_snr
                e_resid=model["pos_e"]-pos_e
                n_resid=model["pos_n"]-pos_n
                u_resid=model["pos_u"]-pos_u
                a_resid=n.angle( n.exp(1j*n.angle(zpp[0,:]))*n.exp(-1j*n.angle(model["zpp"][0,:])))
                e_std=n.std( e_resid )#model["pos_e"]-pos_e )
                n_std=n.std( n_resid )
                u_std=n.std( u_resid )
                a_std=n.std( a_resid )
                resid_snr = snr
                
            return(s)

        # 700 km/s is the maximum Doppler shift in 500 kHz band
        fit_bounds=[(-30e3,30e3),
                    (-30e3,30e3),
                    (50e3,150e3),
                    (-700e3,700e3),
                    (-700e3,700e3),
                    (-1000e3,1000e3),
                    (1e-4,1)]

        def clip_start(xstart):
            xstart=n.asarray(xstart, dtype=n.float64)
            for bi, bounds in enumerate(fit_bounds):
                xstart[bi]=n.clip(xstart[bi], bounds[0], bounds[1])
            return xstart

        def fit_from_start(xstart):
            ores=so.minimize(ss,
                             clip_start(xstart),
                             bounds=fit_bounds,
                             method="Nelder-Mead")
            ores=so.minimize(ss,
                             clip_start(ores.x),
                             bounds=fit_bounds,
                             method="Nelder-Mead")
            return clip_start(ores.x), ores.fun

        def trajectory_fit_starts(x0, v0):
            starts=[n.array([x0[0],x0[1],x0[2],v0[0],v0[1],v0[2],1e-1],
                            dtype=n.float64)]
            vabs=n.linalg.norm(v0)
            if vabs == 0:
                vdir=n.array([0.0,0.0,-1.0])
                vabs=50e3
            else:
                vdir=v0/vabs

            for scale in [0.6, 0.8, 1.2, 1.5]:
                starts.append(n.r_[x0, scale*vabs*vdir, 1e-1])

            cross_dirs=[n.array([1.0,0.0,0.0]),
                        n.array([0.0,1.0,0.0]),
                        n.array([0.0,0.0,1.0])]
            for direction in cross_dirs:
                starts.append(n.r_[x0, v0 + 15e3*direction, 1e-1])
                starts.append(n.r_[x0, v0 - 15e3*direction, 1e-1])

            for du in [-2e3, 2e3]:
                starts.append(n.r_[x0 + n.array([0.0,0.0,du]), v0, 1e-1])

            return starts

        starts=trajectory_fit_starts(x0, v0)
        max_starts=max(1, min(len(starts), 1 + max(0, mc.opts.fit_restarts)))
        print("trajectory fit starts: %d"%(max_starts))
        best_xhat=None
        best_cost=n.inf
        for si, xstart in enumerate(starts[0:max_starts]):
            xhat_i, cost_i=fit_from_start(xstart)
            speed_i=n.linalg.norm(xhat_i[3:6])/1e3
            print("  start %02d cost=%1.3e speed=%1.2f km/s"%(si, cost_i, speed_i))
            if cost_i < best_cost:
                best_cost=cost_i
                best_xhat=xhat_i
        xhat=best_xhat
        print("selected trajectory fit cost=%1.3e speed=%1.2f km/s"%
              (best_cost, n.linalg.norm(xhat[3:6])/1e3))

        # also updates std estimates!
        ss(xhat,est_std=True)

        calc_cov=True
        if calc_cov:
            n_t=len(pos_e)
            n_meas=len(pos_e)*4
            n_par=7
            J=n.zeros([n_meas,n_par])

            model=self.forward_model_maarsy(xhat[0:3],xhat[3:6],xhat[6],time_vec)            
            dpar=[50,50,50, 50, 50, 50, 0.1*xhat[6]+1e-4]

            for i in range(len(xhat)):
                x2=n.copy(xhat)
                x2[i]+=dpar[i]
                pos0 = x2[0:3]
                v0 = x2[3:6]
                rho_m_r=x2[6]

                model_dp=self.forward_model_maarsy(pos0,v0,rho_m_r,time_vec)
                
                J[0:n_t,i]=(model_dp["pos_e"]-model["pos_e"])/dpar[i]/e_std
                J[n_t:(n_t+n_t),i]=(model_dp["pos_n"]-model["pos_n"])/dpar[i]/n_std
                J[(n_t+n_t):(n_t+n_t+n_t),i]=(model_dp["pos_u"]-model["pos_u"])/dpar[i]/u_std
                J[(n_t+n_t+n_t):(n_t+n_t+n_t+n_t),i]=n.angle( n.exp(1j*n.angle(model_dp["zpp"][0,:]))*n.exp(-1j*n.angle(model["zpp"][0,:])))/dpar[i]/a_std
                
            C=n.linalg.inv(n.dot(n.transpose(J),J))
            plotcov=False
            if plotcov:
                plt.figure(figsize=(2*8,6.4))
                plt.subplot(121)
                plt.pcolormesh(C)
                plt.title("Covariance matrix")
                plt.xlabel("$x_1$, $x_2$, $x_3$, $v_1$, $v_2$, $v_3$, $\\rho_m r$")
                plt.ylabel("$x_1$, $x_2$, $x_3$, $v_1$, $v_2$, $v_3$, $\\rho_m r$")
                plt.colorbar()
            
            NC=correlation_from_covariance(C)
            if plotcov:
                plt.subplot(122)
                plt.pcolormesh(NC)
                plt.title("Correlation matrix")
                plt.xlabel("$x_1$, $x_2$, $x_3$, $v_1$, $v_2$, $v_3$, $\\rho_m r$")
                plt.ylabel("$x_1$, $x_2$, $x_3$, $v_1$, $v_2$, $v_3$, $\\rho_m r$")
                plt.colorbar()
                plt.tight_layout()
                plt.savefig("%sfit_cov.png"%(fname),dpi=150)
                plt.close()
                plt.clf()
#            print("stdevs")

            par_stdevs=n.sqrt(n.diag(C))
#            print(par_stdevs)

            vel_std=2*n.linalg.norm(par_stdevs[3:6])/1e3

            # only pick parts of trajectory that are well within the main lobe of the TX gain pattern
            rcs_idx=n.where( n.sqrt(anemone_l**2.0 + anemone_m**2.0) < 0.05 )[0]
            rcs_dist = n.sqrt(model["pos_e"]**2.0 + model["pos_n"]**2.0 + model["pos_u"]**2.0)
            
            # only correct if critically sampled
            if reso>290:
                snrc=snr_correct(rcs_dist-m_range, snr)
            else:
                snrc=snr
                
            rcs_est=mc.estimate_rcs(anemone_l, anemone_m, rcs_dist, snrc)
            
            if len(rcs_idx) == 0:
                max_rcs_est=n.nan
            else:
                max_rcs_est=n.max(rcs_est)
            
            plot_overview=True

            if (vel_std < 10) and (plot_overview):

                n_models=95
                models=[]
                rmodels=[]
                for mi in range(n_models):
                    if mi == 0:
                        xhat2=n.copy(xhat)#+n.random.multivariate_normal(n.zeros(7), C)
                    else:
                        xhat2=n.copy(xhat)+n.random.multivariate_normal(n.zeros(7), C)
                    models.append(self.forward_model_maarsy(xhat2[0:3],xhat2[3:6],xhat2[6],time_vec))
                    rmodels.append(self.reverse_model(xhat2[0:3],xhat2[3:6],xhat2[6]))

                u_f, g_f=mc.get_beam_pattern_full()

                fig=plt.figure(figsize=(7.05,4.7))
                #fig,((ax11,ax12),(ax21,ax22))=plt.subplots(2,2,figsize=(7.05,7.05))
                ax11 = fig.add_subplot(111)
                plot_w=0.25
                plot_h=0.38
                marks=2
                ax11.set_position([0.08,0.6,plot_w,plot_h])
                ax11.plot(pos_e/1e3, pos_n/1e3,".",markersize=marks,color="blue",zorder=5)
                #ax11.errorbar(pos_e/1e3, pos_n/1e3, xerr=2*e_std/1e3, yerr=2*n_std/1e3, fmt="none", color="blue",zorder=5)
                ax11.set_xlabel("East (km)")
                ax11.set_ylabel("North (km)")

                for mi in range(n_models):
#                    ax11.plot(rmodels[mi][1][:,0]/1e3,rmodels[mi][1][:,1]/1e3,color="red",alpha=0.1)
                    ax11.plot(models[mi]["pos_e"]/1e3, models[mi]["pos_n"]/1e3,alpha=0.5,color="gray")

                #ax11.contour(u_f*100,u_f*100,20.0*n.log10(g_f),cmap="gray",zorder=1)
                #ax11.contour(u_f*100,u_f*100,20.0*n.log10(g_f),zorder=1)

#                ax11.set_xlim([-0.11*5*100,0.11*5*100])
 #               ax11.set_ylim([-0.11*5*100,0.11*5*100])
                fig.text(0.09,0.61,r"$\sigma_E, \sigma_N=%1.0f, %1.0f$ (m)"%(e_std, n_std))
                fig.text(0.01,0.97,"a)")
                fig.text(0.34,0.97,"b)")
                fig.text(0.69,0.97,"c)")

                fig.text(0.01,0.47,"d)")
                fig.text(0.34,0.47,"e)")
                fig.text(0.69,0.47,"f)")

                ax12 = fig.add_subplot(111)
                ax12.set_position([0.41,0.6,plot_w,plot_h])

                ax12.plot(time_vec, pos_u/1e3,".",markersize=marks,color="blue",zorder=5,label="measurement")
                #ax12.errorbar(time_vec, pos_u/1e3, yerr=2*u_std/1e3,fmt="none", color="blue",zorder=5)

#                for mi in range(n_models):
 #                   ax12.plot(time_vec, models[mi]["pos_n"]/1e3,alpha=0.5,color="gray")
#
  #              ax12.plot(pos_e/1e3, pos_n/1e3, ,".",color="red")
                ax12.set_xlabel("Time (s)")
                ax12.set_ylabel("Up (km)")
                fig.text(0.09+0.333,0.61,r"$\sigma_U=%1.0f$ (m)"%(u_std))#"$\sigma_E, \sigma_N=%1.0f, %1.0f$ (m)"%(e_std, n_std))
#                ax12.set_title("$\sigma_U=%1.0f$ (m)"%(u_std))

                for mi in range(n_models):
                    #ax12.plot(rmodels[mi][0],rmodels[mi][1][:,2]/1e3,color="red",alpha=0.1)
                    if mi == 0:
                        ax12.plot(time_vec, models[mi]["pos_u"]/1e3,alpha=0.5,color="gray",label="fit")
                    else:
                        ax12.plot(time_vec, models[mi]["pos_u"]/1e3,alpha=0.5,color="gray")

                ax12.set_ylim([n.min(pos_u/1e3)-1,1+n.max(pos_u/1e3)])
                ax12.set_xlim([n.min(time_vec)-0.02,n.max(time_vec)+0.02])
                ax12.legend()

                ax13 = fig.add_subplot(111)
                ax13.set_position([0.74,0.6,plot_w,plot_h])
#                ax13.plot(time_vec, pos_u/1e3,".",color="black")
                ax13.plot(time_vec, n.angle(zpp[0,:]),".",markersize=marks,color="blue",zorder=5)
                ax13.plot(time_vec, n.angle(model["zpp"][0,:]),color="black")                

                #ax13.errorbar(time_vec, n.angle(zpp[0,:]), yerr=2*a_std,fmt="none", color="blue",zorder=5)

                for mi in range(n_models):
                    ax13.plot(time_vec, n.angle(models[mi]["zpp"][0,:]),alpha=0.5,color="gray")


                ax13.set_ylim([-4-0.1,n.pi+0.1])
                ax13.set_xlabel("Time (s)")
                ax13.set_ylabel("Doppler phase (rad/ipp)")
                fig.text(0.09+0.66666,0.61,r"$\sigma_p=%1.2f$ (rad/ipp)"%(a_std))
                

               # ax13.set_title("$\sigma_p=%1.2f$ (rad/ipp)"%(a_std))


                ax21 = fig.add_subplot(111)
                ax21.set_position([0.08,0.1,plot_w,plot_h])

                ax21.set_xlabel("Time (s)")
                ax21.set_ylabel("Up (km)")
                                #plt.subplot(235)
                for mi in range(n_models):
                    if mi == 0:
                        vel_e=n.gradient(models[mi]["posfun_e"](models[mi]["model_t"]),1e-3,edge_order=2)
                        vel_n=n.gradient(models[mi]["posfun_n"](models[mi]["model_t"]),1e-3,edge_order=2)
                        vel_u=n.gradient(models[mi]["posfun_u"](models[mi]["model_t"]),1e-3,edge_order=2)            
                        ax21.plot(models[mi]["model_t"],n.sqrt(vel_e**2.0+vel_n**2.0+vel_u**2.0)/1e3,color="gray",alpha=1,label="observed")
                        ax21.plot(rmodels[mi][0],rmodels[mi][2]/1e3,color="red",alpha=1,label="extrapolated")

                    else:
                        vel_e=n.gradient(models[mi]["posfun_e"](models[mi]["model_t"]),1e-3,edge_order=2)
                        vel_n=n.gradient(models[mi]["posfun_n"](models[mi]["model_t"]),1e-3,edge_order=2)
                        vel_u=n.gradient(models[mi]["posfun_u"](models[mi]["model_t"]),1e-3,edge_order=2)            
                        ax21.plot(models[mi]["model_t"],n.sqrt(vel_e**2.0+vel_n**2.0+vel_u**2.0)/1e3,color="gray",alpha=0.2)
                        ax21.plot(rmodels[mi][0],rmodels[mi][2]/1e3,color="red",alpha=0.2)

                #rmodels.append(self.reverse_model(xhat2[0:3],xhat2[3:6],xhat2[6]))


                vel_e=n.gradient(model["posfun_e"](model["model_t"]),1e-3,edge_order=2)
                vel_n=n.gradient(model["posfun_n"](model["model_t"]),1e-3,edge_order=2)
                vel_u=n.gradient(model["posfun_u"](model["model_t"]),1e-3,edge_order=2)            
                #ax21.plot(model["model_t"],n.sqrt(vel_e**2.0+vel_n**2.0+vel_u**2.0)/1e3,color="black")
                #ax21.plot(rmodels[0][0],rmodels[0][2]/1e3,color="black")
                #ax21.legend()
                ax21.set_xlabel("Time (s)")
                ax21.set_ylabel("Velocity (km/s)")            

                fig.text(0.09,0.11,r"$\rho_m r=%1.2f\pm %1.2f$ (kg/m$^2$)"%(rho_m_r,2*par_stdevs[6]))
                #ax21.set_title("$\\rho_m r=%1.3f\pm %1.3f$ (kg/m$^2$)"%(rho_m_r,2*par_stdevs[6]))

                ax22 = fig.add_subplot(111)
                ax22.set_position([0.41,0.1,plot_w,plot_h])
                #ax22 = fig.add_subplot(111)
                #ax22.set_position([0.08,0.6,plot_w,plot_h])
                for mi in range(n_models):
                    mp_t=models[mi]["model_t"]
                    mp_e=models[mi]["posfun_e"](mp_t)
                    mp_n=models[mi]["posfun_n"](mp_t)
                    mp_u=models[mi]["posfun_u"](mp_t)            

                    if mi == 0:
                        ax22.plot(rmodels[mi][0],rmodels[mi][1][:,2]/1e3,color="red",alpha=1,label="extrapolated")
                        ax22.plot(mp_t, mp_u/1e3,alpha=1,color="gray",label="fit")
                    else:
                        ax22.plot(rmodels[mi][0],rmodels[mi][1][:,2]/1e3,color="red",alpha=0.1)
                        ax22.plot(mp_t, mp_u/1e3,alpha=0.5,color="gray")

                ax22.set_xlabel("Time (s)")
                ax22.legend()
                ax22.set_ylabel("Up (km)")            


                ax23 = fig.add_subplot(111)
                ax23.set_position([0.74,0.1,plot_w,plot_h])

#                ax23.plot(time_vec,10.0*n.log10(rcs_est),".",color="red")
                ax23.plot(time_vec,10.0*n.log10(rcs_est),".",markersize=marks,color="blue") 
 #               rcsdbm=10.0*n.log10(rcs_est)         
   #             n_knots=32
  #              if len(time_vec)  < 32:
 #                   n_knots=int(len(time_vec)/2)
#                t_knots=n.linspace(n.min(time_vec)-2,n.max(time_vec)+2,n_knots)
#                rcs_spline=sint.splrep(time_vec,rcsdbm,k=1)
  #              tint_vec=n.linspace(n.min(time_vec),n.max(time_vec),200)
   #             ax23.plot(tint_vec,sint.splev(tint_vec,rcs_spline),color="gray",zorder=5)
                ax23.set_xlabel("Time (s)")
                ax23.set_ylabel("RCS (dBsm)")        
                #ax23.set_title("RCS=%1.2f (dBsm)"%(10.0*n.log10(max_rcs_est)))
                #ax232 = ax23.twinx()
                #ax232.plot(time_vec,10.0*n.log10(snr),".",color="lightblue")
                #ax232.set_ylabel("SNR (dB)")
                if not mc.opts.interactive:
                    plt.savefig("%sbest_fit.png"%(fname),dpi=150)
                    plt.close()
                    plt.clf()
                else:
                    #plt.savefig("tmp.png",dpi=300,bbox_inches='tight')
                    plt.show()

                if False: # old style plot
                    fig,((ax11,ax12,ax13),(ax21,ax22,ax23),(ax31,ax32,ax33))=plt.subplots(3,3,figsize=(12,9))



                        #                plt.figure(figsize=(3*8*0.6,2*6.4*0.6))                
                        #               plt.subplot(231)
                    # all measurements
                    ax11.plot(time_veco, pos_eo/1e3,".",color="blue")
                    # clustered measurements
                    ax11.plot(time_vec, pos_e/1e3,".",color="red")
                    
                    # best fit model plus uncertainty
                    for mi in range(n_models):
                        ax11.plot(time_vec, models[mi]["pos_e"]/1e3,alpha=0.5,color="gray")
                    # best fit model 
                    ax11.plot(time_vec, model["pos_e"]/1e3,color="black")
                    ax11.set_title(r"$\sigma_E=%1.0f$ (m)"%(e_std))
                    ax11.set_xlabel("Time (s)")
                    ax11.set_ylabel("East (km)")

                    #                plt.subplot(232)
                    ax12.plot(time_veco, pos_no/1e3,".",color="blue")                            
                    ax12.plot(time_vec, pos_n/1e3,".",color="red")            
                    for mi in range(n_models):
                        ax12.plot(time_vec, models[mi]["pos_n"]/1e3,alpha=0.5,color="gray")

                    ax12.plot(time_vec, model["pos_n"]/1e3,color="black")            

                    ax12.set_title(r"$\sigma_N=%1.0f$ (m)"%(n_std))                
                    ax12.set_xlabel("Time (s)")
                    ax12.set_ylabel("North (km)")            

                    #                plt.subplot(233)
                    ax13.plot(time_veco, pos_uo/1e3,".",color="blue")                                            
                    ax13.plot(time_vec, pos_u/1e3,".",color="red")            
                    for mi in range(n_models):
                        ax13.plot(time_vec, models[mi]["pos_u"]/1e3,alpha=0.5,color="gray")

                    ax13.plot(time_vec, model["pos_u"]/1e3,color="black")
                    ax13.set_xlabel("Time (s)")
                    ax13.set_ylabel("Up (km)")            
                    ax13.set_title(r"$\sigma_U=%1.0f$ (m)"%(u_std))

                    # plt.subplot(234)
                    ax21.plot(time_veco, n.angle(zppo[0,:]),".",color="blue")
                    for mi in range(n_models):
                        ax21.plot(time_vec, n.angle(models[mi]["zpp"][0,:]),alpha=0.5,color="gray")


                    ax21.plot(time_vec, n.angle(zpp[0,:]),".",color="red")
                    ax21.plot(time_vec, n.angle(model["zpp"][0,:]),color="black")                

                    ax21.set_xlabel("Time (s)")
                    ax21.set_ylabel("Pulse-to-pulse Doppler phase (rad/ipp)")
                    ax21.set_title(r"$\sigma_p=%1.2f$ (rad/ipp)"%(a_std))

                    #plt.subplot(235)
                    for mi in range(n_models):
                        vel_e=n.gradient(models[mi]["posfun_e"](models[mi]["model_t"]),1e-3,edge_order=2)
                        vel_n=n.gradient(models[mi]["posfun_n"](models[mi]["model_t"]),1e-3,edge_order=2)
                        vel_u=n.gradient(models[mi]["posfun_u"](models[mi]["model_t"]),1e-3,edge_order=2)            
                        ax22.plot(models[mi]["model_t"],n.sqrt(vel_e**2.0+vel_n**2.0+vel_u**2.0)/1e3,color="gray",alpha=0.5)
                        ax22.plot(rmodels[mi][0],rmodels[mi][2]/1e3,color="red",alpha=0.5)

                    vel_e=n.gradient(model["posfun_e"](model["model_t"]),1e-3,edge_order=2)
                    vel_n=n.gradient(model["posfun_n"](model["model_t"]),1e-3,edge_order=2)
                    vel_u=n.gradient(model["posfun_u"](model["model_t"]),1e-3,edge_order=2)            
                    ax22.plot(model["model_t"],n.sqrt(vel_e**2.0+vel_n**2.0+vel_u**2.0)/1e3,color="black")
                    ax22.set_xlabel("Time (s)")
                    ax22.set_ylabel("Velocity (km/s)")            
                    ax22.set_title(r"$\rho_m r=%1.3f\pm %1.3f$ (kg/m$^2$)"%(rho_m_r,2*par_stdevs[6]))

                    #                plt.subplot(236)

                    for mi in range(n_models):
                        vel_e=n.gradient(models[mi]["posfun_e"](models[mi]["model_t"]),1e-3,edge_order=2)
                        vel_n=n.gradient(models[mi]["posfun_n"](models[mi]["model_t"]),1e-3,edge_order=2)
                        vel_u=n.gradient(models[mi]["posfun_u"](models[mi]["model_t"]),1e-3,edge_order=2)            
                        acc_e=n.gradient(vel_e,1e-3)
                        acc_n=n.gradient(vel_n,1e-3)
                        acc_u=n.gradient(vel_u,1e-3)
                        ax23.plot(models[mi]["model_t"],n.sqrt(acc_e**2.0+acc_n**2.0+acc_u**2.0)/1e3,color="gray",alpha=0.5)
                    vel_e=n.gradient(model["posfun_e"](model["model_t"]),1e-3,edge_order=2)
                    vel_n=n.gradient(model["posfun_n"](model["model_t"]),1e-3,edge_order=2)
                    vel_u=n.gradient(model["posfun_u"](model["model_t"]),1e-3,edge_order=2)            
                    acc_e=n.gradient(vel_e,1e-3)
                    acc_n=n.gradient(vel_n,1e-3)
                    acc_u=n.gradient(vel_u,1e-3)

                    ax23.plot(model["model_t"],n.sqrt(acc_e**2.0+acc_n**2.0+acc_u**2.0)/1e3,color="black")
                    ax23.set_xlabel("Time (s)")
                    ax23.set_title(r"$v_0=%1.2f \pm %1.2f$ (km/s)"%(n.linalg.norm(xhat[3:6])/1e3,2*n.linalg.norm(par_stdevs[3:6])/1e3))
                    ax23.set_ylabel("Deceleration (km/s$^2$)")


                    # null at 0.08
                    ax31.contourf(u_f,u_f,20.0*n.log10(g_f),cmap="gray",zorder=1)
                    ax31.plot(hex_lo,hex_mo,".",label="hex",color="blue",zorder=2)
                    ax31.plot(anemone_lo,anemone_mo,".",label="hex",color="blue",zorder=2)                                
                    ax31.plot(hex_l,hex_m,".",label="hex",color="orange",zorder=3)
                    ax31.scatter(anemone_l,anemone_m,c=10.0*n.log10(snr),zorder=4,s=4)                
                    ax31.set_aspect("equal")
                    om=n.linspace(0,2*n.pi,num=200)
                    ax31.set_xlabel("East-West (dcos)")
                    ax31.set_ylabel("North-South (dcos)")
                    # anemone aliasing
                    ax31.plot(0.11*n.cos(om),0.105*n.sin(om),color="blue",label="anomony unambiguous")
                    # hexagon aliasing
                    ax31.plot(0.3*n.cos(om),0.31*n.sin(om),color="orange",label="hexagon unambiguous")
                    # tx main lobe
                    ax31.plot(0.082*n.cos(om),0.082*n.sin(om),color="red",label="transmit main lobe")
                    # L = n.sqrt( pos[0,0]**2.0 + pos[0,1]**2.0 + pos[0,2]**2.0 )
                    # L*n.sin(elang)=n.arcsin(pos[0,2]/L)
                    #L0 = n.sqrt( vel_model[0,0]**2.0 + vel_model[0,1]**2.0 + vel_model[0,2]**2.0 )
                    #initial_elevation=180.0*n.arcsin(-vel_model[0,2]/L0)/n.pi
                    #ax31.set_title("el=%1.2f$^{\circ}$"%(initial_elevation))
                    ax31.set_xlim([-0.35,0.35])
                    ax31.set_ylim([-0.35,0.35])

                    ax32.scatter(anemone_l,anemone_m,c=10.0*n.log10(snr),zorder=2,s=4)
                    ax32.contourf(u_f,u_f,20.0*n.log10(g_f),cmap="gray")
                    ax32.set_aspect("equal")
                    ax32.plot(0.11*n.cos(om),0.105*n.sin(om),color="blue",label="anomony unambiguous")        
                    ax32.plot(0.082*n.cos(om),0.082*n.sin(om),color="red",label="transmit main lobe")
                    ax32.plot(0.05*n.cos(om),0.05*n.sin(om),color="green",label="rcs region")                             
                    ax32.set_xlim([-0.11,0.11])
                    ax32.set_ylim([-0.11,0.11])
                    ax32.set_xlabel("East-West (dcos)")
                    ax32.set_ylabel("North-South (dcos)")                

                    ax33.plot(time_vec,10.0*n.log10(rcs_est),".",color="red")
                    ax33.plot(time_vec[rcs_idx],10.0*n.log10(rcs_est[rcs_idx]),".",color="green")            
                    ax33.set_xlabel("Time (s)")
                    ax33.set_ylabel("RCS (dBsm)")
            
                
                    ax33.set_title("RCS=%1.2f (dBsm)"%(10.0*n.log10(max_rcs_est)))
                    ax332 = ax33.twinx()
                    ax332.plot(time_vec,10.0*n.log10(snr),".",color="lightblue")
                    ax332.set_ylabel("SNR (dB)")
                    
                    plt.tight_layout()
                    if not mc.opts.interactive:
                        plt.savefig("%sbest_fit.png"%(fname),dpi=150)
                        plt.close()
                        plt.clf()
                    else:
                        plt.show()
  
        h.close()
#        vel_e=n.gradient(model["posfun_e"](model["model_t"]),1e-3,edge_order=2)
 #       vel_n=n.gradient(model["posfun_n"](model["model_t"]),1e-3,edge_order=2)
  #      vel_u=n.gradient(model["posfun_u"](model["model_t"]),1e-3,edge_order=2)   

        h=h5py.File(fname,"a")
        if "msis_xhat" in h.keys():
            del h["msis_xhat"]
        h["msis_xhat"]=xhat
        
        if "msis_cov" in h.keys():
            del h["msis_cov"]
        h["msis_cov"]=C
        
        if "msis_timevec" in h.keys():
            del h["msis_timevec"]
        h["msis_timevec"]=time_vec
        
        if "msis_resid_std" in h.keys():
            del h["msis_resid_std"]
        h["msis_resid_std"]=n.array([e_std,n_std,u_std,a_std])

        if "msis_rcs" in h.keys():
            del(h["msis_rcs"])
        h["msis_rcs"]=rcs_est
        
        if "msis_pos_e" in h.keys():
            del(h["msis_pos_e"])
        h["msis_pos_e"]=model["pos_e"]
        
        if "msis_pos_n" in h.keys():
            del(h["msis_pos_n"])
        h["msis_pos_n"]=model["pos_n"]

        if "msis_pos_u" in h.keys():
            del(h["msis_pos_u"])
        h["msis_pos_u"]=model["pos_u"]

        if "a_resid" in h.keys():
            del(h["a_resid"])
        h["a_resid"]=a_resid
        if "n_resid" in h.keys():
            del(h["n_resid"])
        h["n_resid"]=n_resid

        if "e_resid" in h.keys():
            del(h["e_resid"])
        h["e_resid"]=e_resid

        if "u_resid" in h.keys():
            del(h["u_resid"])
        h["u_resid"]=u_resid

        if "resid_snr" in h.keys():
            del(h["resid_snr"])
        h["resid_snr"]=resid_snr
        if "reso" in h.keys():
            del(h["reso"])
        h["reso"]=reso

        h.close()

if __name__ == "__main__":
    mt=msis_trajectory(mc.coords["lat"],mc.coords["lon"],mc.coords["alt"])

    if mc.opts.interactive and False:
        mt.set_date(date0=n.datetime64("2023-09-01T12:00"))
        tf,pf,uf=mt.forward_model(p0=[0,0,120e3],v0=[0,0,-70e3], rho_m_r=0.1, max_t=0.5, plot=False)
        tr,pr,ur,u0=mt.reverse_model(p0=[0,0,120e3],v0=[0,0,-70e3], rho_m_r=0.1, max_t=1.0,plot=False)
        plt.plot(tf,uf)
        plt.plot(tr,ur)
        plt.plot(tf[0],uf[0],".")
        plt.show()
        
    import glob
    import traceback
    test=False
    print(mc.opts.fname)

    if mc.opts.fname != None:
        print("analyzing %s"%(mc.opts.fname))
        mt.fit_drag_model(fname=mc.opts.fname)
        exit(0)

    do_all=True

    if do_all:
        dirs=glob.glob("/mnt/data/juha/maarsy/2*/??")
        print(dirs)
        for d in dirs:
            fl=glob.glob("%s/2*.h5"%(d))
            for fi in range(rank,len(fl),size):
                try:
                    mt.fit_drag_model(fname=fl[fi])
                except:
                    traceback.print_exc()
        exit(0)
    elif test:
        fl=glob.glob("test_data/2*.h5")
        for fi in range(rank,len(fl),size):
            mt.fit_drag_model(fname=fl[fi])
    else:
        fl=glob.glob("%s/2*.h5"%(mc.data_path))
        fl.sort()
        for fi in range(rank,len(fl),size):
            print(fl[fi])
            try:
                mt.fit_drag_model(fname=fl[fi])
            except:
                traceback.print_exc()
        
            
