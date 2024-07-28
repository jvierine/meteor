from pymsis import msis
import matplotlib.pyplot as plt
import numpy as n
import h5py
import scipy.interpolate as interp
import os
import scipy.optimize as so
import scipy.constants as c

import fastecef2h
import jcoord

import maarsy_config as mc
from mpi4py import MPI

comm = MPI.COMM_WORLD
size = comm.Get_size()
rank = comm.Get_rank()

def correlation_from_covariance(covariance):
    """
    from github.com/wiso
    """
    v = n.sqrt(n.diag(covariance))
    outer_v = n.outer(v, v)
    correlation = covariance / outer_v
    correlation[covariance == 0] = 0
    return(correlation)



def initial_guess(ea,no,up,t,snr,plot=False):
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
    for i in range(3):
        xhat_ea=n.linalg.lstsq(A1,ea)[0]
        xhat_no=n.linalg.lstsq(A1,no)[0]
        xhat_up=n.linalg.lstsq(A1,up)[0]
        resid_ea=ea-n.dot(A1,xhat_ea)
        resid_no=no-n.dot(A1,xhat_no)
        resid_up=up-n.dot(A1,xhat_up)
        std_ea=1.4*n.median(n.abs(resid_ea))
        std_no=1.4*n.median(n.abs(resid_no))
        std_up=1.4*n.median(n.abs(resid_up))
        bidx=n.where( (n.abs(resid_ea)>2.5*std_ea) | (n.abs(resid_no)>2.5*std_no) | (n.abs(resid_up)>2.5*std_up) )[0]
        w[bidx]=0.0

        for j in range(nmeas):
            A1[i,:]=w[j]*A0[i,:]

    x0_guess=n.array( [xhat_ea[0], xhat_no[0], xhat_up[0]] )
    v0_guess=n.array( [xhat_ea[1],xhat_no[1],xhat_up[1]] )
    print(x0_guess)        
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

    return(x0_guess, v0_guess)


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

#        self.p_0=jcoord.geodetic2ecef(obs_lat,obs_lon,95e3)
        
        # compute coefficients for fast polynomial conversion from ECEF to height
        #        self.ecef2h=fastecef2h.get_fastecef2h(self.p_0)

        self.enu2h=fastecef2h.get_fastenu2h(n.array([0,0,95e3]),
                                            self.obs_lat,
                                            self.obs_lon,
                                            self.obs_alt,
                                            dx=100e3)        

        self.msisfile="msis_density-%1.1f-%1.1f.h5"%(self.obs_lat,self.obs_lon)
        
        if os.path.exists(self.msisfile) == False:
            self.create_msis_file()
            
        ho=h5py.File(self.msisfile,"r")
        hgt=n.copy(ho["hgt"][()])
        rho=n.copy(ho["rho"][()])
        self.rhof=interp.interp1d(hgt,rho)
        ho.close()
        
    def create_msis_file(self, plot=False):
        msis_dates = n.array([n.datetime64("2023-01-01T12:00"),n.datetime64("2023-04-01T12:00"),n.datetime64("2023-06-20T12:00"),n.datetime64("2023-09-01T12:00")])

        hgt=n.linspace(0,200,num=200)
        # lon, lat, h
        data=msis.run(msis_dates, self.obs_lon, self.obs_lat, hgt, geomagnetic_activity=-1)
        print(data.shape)    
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

    def rho_a(self,h):
        """
        return atmospheric density
        hgt in meters
        restrict to 0..140 km
        """
        if h>140e3:
            h=140e3
        if h<0:
            h=0
        return(self.rhof(h/1e3))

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
        # unit vector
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
            k = (3/8)*(self.rho_a(h)/rho_m_r)
            # distance that we move forward in 1 ms
            us.append(u)
            u = 1/((1/u)+k*dt)
            x_1ms = n.log(k*dt*u + 1)/k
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
        print(h.keys())
        if "pos_e" not in h.keys():
            print("pos_e key not found. ignoring")
            h.close()
            return

        mf=n.copy(h["anemone_mf"][()])
        gidx=n.copy(h["gidx"][()])
        
        # how many positions have a bad coherence
        bad_fraction=n.sum(mf<0.8)/len(mf)
        bad_coh_idx=n.where( mf < 0.8)[0]
        
        if (len(gidx) < 5) or (bad_fraction > 0.3):
            print("too short or too many bad coherences. ignoring measurement")
            h.close()
            return
        
        
        pos_e=h["pos_e"][()]
        pos_n=h["pos_n"][()]
        pos_u=h["pos_u"][()]
        
        if flip_en:
            pe = n.copy(-pos_n)
            pn = n.copy(-pos_e)
            pos_e=pe
            pos_n=pn
        
        gidx=h["gidx"][()]
        t_idx=h["t_idx"][gidx]
        snr=h["snr"][gidx]

        snr_weight=n.copy(snr)
        # do not overweight extremely high snr, as they are not as good as linearized
        # error theory would indocate
        snr_weight[snr_weight>100]=100

        zpp=n.copy(h["zpp"][()])
        zpp=zpp[:,gidx]

        time_vec = t_idx*mc.ipp
        
        # guess for position uncertainty
        global e_std, n_std, u_std, a_std
        e_std=1e3
        n_std=1e3
        u_std=1e3
        a_std=0.1
        
        # use a linear least-squares fit to guess what the initial position and initial
        # velocity is
        x0,v0=initial_guess(pos_e,
                            pos_n,
                            pos_u,
                            time_vec,                        
                            snr,
                            plot=False)

        u0=v0/n.linalg.norm(v0)
        vabs=n.linalg.norm(v0)

        min_alt=n.min(pos_u)-2e3
#        global sprev
 #       sprev=1e99
        def ss(x,est_std=False):
  #          global sprev
            pos0=x[0:3]
            v0=x[3:6]
            rho_m_r=x[6]

            model=self.forward_model_maarsy(pos0,v0,rho_m_r,time_vec)

            # up directions is about 4 times better than e-w and n-s
            # in terms of measurement error std
            up_w = 4**2.0 
            s=n.sum( snr_weight*(model["pos_e"]-pos_e)**2.0 +
                     snr_weight*(model["pos_n"]-pos_n)**2.0 +
                     snr_weight*up_w*(model["pos_u"]-pos_u)**2.0)

            # pulse to pulse doppler phase is about 200 times better in terms of
            # measurement uncertainty std compared to e-w and n-s
            s+=(200**2)*n.sum( snr_weight*n.angle( n.exp(1j*n.angle(zpp[0,:]))*n.exp(-1j*n.angle(model["zpp"][0,:])))**2.0 )

#            print(s)
            if est_std:
                global e_std, n_std, u_std, a_std
                e_std=n.std( model["pos_e"]-pos_e )
                n_std=n.std( model["pos_n"]-pos_n )
                u_std=n.std( model["pos_u"]-pos_u )
                a_std=n.std(n.angle( n.exp(1j*n.angle(zpp[0,:]))*n.exp(-1j*n.angle(model["zpp"][0,:]))))
                
#                sprev=s

            return(s)

        xhat=so.fmin(ss,[x0[0],x0[1],x0[2],v0[0],v0[1],v0[2],1e-1])
        xhat=so.fmin(ss,xhat)
        print(xhat)

        # also updates std estimates!
        ss(xhat,est_std=True)

        calc_cov=True
        if calc_cov:
            n_t=len(pos_e)
            n_meas=len(pos_e)*4
            n_par=7
            J=n.zeros([n_meas,n_par])

            model=self.forward_model_maarsy(xhat[0:3],xhat[3:6],xhat[6],time_vec)            
            dpar=[50,50,50, 50,50,50, 0.1*xhat[6]+1e-5]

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
            plt.figure(figsize=(2*8,6.4))
            plt.subplot(121)
            plt.pcolormesh(C)
            plt.title("Covariance matrix")
            plt.xlabel("$x_1$, $x_2$, $x_3$, $v_1$, $v_2$, $v_3$, $\\rho_m r$")
            plt.ylabel("$x_1$, $x_2$, $x_3$, $v_1$, $v_2$, $v_3$, $\\rho_m r$")
            plt.colorbar()
            
            NC=correlation_from_covariance(C)
            plt.subplot(122)
            plt.pcolormesh(NC)
            plt.title("Correlation matrix")
            plt.xlabel("$x_1$, $x_2$, $x_3$, $v_1$, $v_2$, $v_3$, $\\rho_m r$")
            plt.ylabel("$x_1$, $x_2$, $x_3$, $v_1$, $v_2$, $v_3$, $\\rho_m r$")
            plt.colorbar()
            plt.tight_layout()
            plt.savefig("%sfit_cov.png"%(fname),dpi=150)
            plt.close()
            print("stdevs")

            par_stdevs=n.sqrt(n.diag(C))
            print(par_stdevs)

            vel_std=2*n.linalg.norm(par_stdevs[3:6])/1e3

            if vel_std < 10:

                n_models=95
                models=[]
                for mi in range(n_models):
                    xhat2=n.copy(xhat)+n.random.multivariate_normal(n.zeros(7), C)
                    models.append(self.forward_model_maarsy(xhat2[0:3],xhat2[3:6],xhat2[6],time_vec))

                plt.figure(figsize=(3*8*0.6,2*6.4*0.6))                
                plt.subplot(231)
                plt.plot(time_vec, pos_e/1e3,".",color="red")            
                for mi in range(n_models):
                    plt.plot(time_vec, models[mi]["pos_e"]/1e3,alpha=0.5,color="gray")

                plt.plot(time_vec, model["pos_e"]/1e3,color="black")


                plt.title("$\sigma_E=%1.0f$ (m)"%(e_std))
                plt.xlabel("Time (s)")
                plt.ylabel("East (km)")

                plt.subplot(232)
                plt.plot(time_vec, pos_n/1e3,".",color="red")            
                for mi in range(n_models):
                    plt.plot(time_vec, models[mi]["pos_n"]/1e3,alpha=0.5,color="gray")

                plt.plot(time_vec, model["pos_n"]/1e3,color="black")            

                plt.title("$\sigma_N=%1.0f$ (m)"%(n_std))                
                plt.xlabel("Time (s)")
                plt.ylabel("North (km)")            

                plt.subplot(233)
                plt.plot(time_vec, pos_u/1e3,".",color="red")            
                for mi in range(n_models):
                    plt.plot(time_vec, models[mi]["pos_u"]/1e3,alpha=0.5,color="gray")

                plt.plot(time_vec, model["pos_u"]/1e3,color="black")
                plt.xlabel("Time (s)")
                plt.ylabel("Up (km)")            
                plt.title("$\sigma_U=%1.0f$ (m)"%(u_std))

                plt.subplot(234)

                for mi in range(n_models):
                    plt.plot(time_vec, n.angle(models[mi]["zpp"][0,:]),alpha=0.5,color="gray")


                plt.plot(time_vec, n.angle(zpp[0,:]),".",color="red")
                plt.plot(time_vec, n.angle(model["zpp"][0,:]),color="black")                

                plt.xlabel("Time (s)")
                plt.ylabel("Pulse-to-pulse Doppler phase (rad/ipp)")
                plt.title("$\sigma_p=%1.2f$ (rad/ipp)"%(a_std))

                plt.subplot(235)
                for mi in range(n_models):
                    vel_e=n.gradient(models[mi]["posfun_e"](models[mi]["model_t"]),1e-3,edge_order=2)
                    vel_n=n.gradient(models[mi]["posfun_n"](models[mi]["model_t"]),1e-3,edge_order=2)
                    vel_u=n.gradient(models[mi]["posfun_u"](models[mi]["model_t"]),1e-3,edge_order=2)            
                    plt.plot(models[mi]["model_t"],n.sqrt(vel_e**2.0+vel_n**2.0+vel_u**2.0)/1e3,color="gray",alpha=0.5)

                vel_e=n.gradient(model["posfun_e"](model["model_t"]),1e-3,edge_order=2)
                vel_n=n.gradient(model["posfun_n"](model["model_t"]),1e-3,edge_order=2)
                vel_u=n.gradient(model["posfun_u"](model["model_t"]),1e-3,edge_order=2)            
                plt.plot(model["model_t"],n.sqrt(vel_e**2.0+vel_n**2.0+vel_u**2.0)/1e3,color="black")
                plt.xlabel("Time (s)")
                plt.ylabel("Velocity (km/s)")            
                plt.title("$\\rho_m r=%1.3f\pm %1.3f$ (kg/m$^2$)"%(rho_m_r,2*par_stdevs[6]))

                plt.subplot(236)

                for mi in range(n_models):
                    vel_e=n.gradient(models[mi]["posfun_e"](models[mi]["model_t"]),1e-3,edge_order=2)
                    vel_n=n.gradient(models[mi]["posfun_n"](models[mi]["model_t"]),1e-3,edge_order=2)
                    vel_u=n.gradient(models[mi]["posfun_u"](models[mi]["model_t"]),1e-3,edge_order=2)            
                    acc_e=n.gradient(vel_e,1e-3)
                    acc_n=n.gradient(vel_n,1e-3)
                    acc_u=n.gradient(vel_u,1e-3)
                    plt.plot(models[mi]["model_t"],n.sqrt(acc_e**2.0+acc_n**2.0+acc_u**2.0)/1e3,color="gray",alpha=0.5)
                vel_e=n.gradient(model["posfun_e"](model["model_t"]),1e-3,edge_order=2)
                vel_n=n.gradient(model["posfun_n"](model["model_t"]),1e-3,edge_order=2)
                vel_u=n.gradient(model["posfun_u"](model["model_t"]),1e-3,edge_order=2)            
                acc_e=n.gradient(vel_e,1e-3)
                acc_n=n.gradient(vel_n,1e-3)
                acc_u=n.gradient(vel_u,1e-3)

                plt.plot(model["model_t"],n.sqrt(acc_e**2.0+acc_n**2.0+acc_u**2.0)/1e3,color="black")
                plt.xlabel("Time (s)")
                plt.title("$v_0=%1.2f \pm %1.2f$ (km/s)"%(n.linalg.norm(xhat[3:6])/1e3,2*n.linalg.norm(par_stdevs[3:6])/1e3))
                plt.ylabel("Deceleration (km/s$^2$)")
                plt.tight_layout()
                plt.savefig("%sbest_fit.png"%(fname),dpi=150)
                plt.close()
    #            plt.show()
            
        h.close()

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
        h.close()

if __name__ == "__main__":
    mt=msis_trajectory(mc.coords["lat"],mc.coords["lon"],mc.coords["alt"])
    import glob
    import traceback
    test=False
    if test:
        fl=glob.glob("test_data/2*.h5")
        for fi in range(rank,len(fl),size):
            mt.fit_drag_model(fname=fl[fi])
    else:
        fl=glob.glob("%s/2*.h5"%(mc.data_path))
        for fi in range(rank,len(fl),size):
            try:
                mt.fit_drag_model(fname=fl[fi])
            except:
                traceback.print_exc()
        
            


