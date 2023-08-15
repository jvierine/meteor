import maarsy_config as mc
import matplotlib
if not mc.opts.interactive:
    matplotlib.use('Agg')
else:
    print("interactive plots")

import random    
import h5py
import matplotlib.pyplot as plt
import numpy as n
import scipy.optimize as so
import sys
import glob
import traceback
from mpi4py import MPI
comm = MPI.COMM_WORLD
size = comm.Get_size()
rank = comm.Get_rank()

def forward(x,
            t,
            tau=1e-3,
            calc_vel=False
            ): 

    # antenna positions
    ax,ay=mc.antenna_pos()
    
    p = x[0:3]
    v = x[3:6]
    
    v0=n.linalg.norm(v)
    # unit vector
    u=v/v0

    # acceleration terms make sure these are positive
    a0 = 10**x[6]
    a1 = 10**x[7]

    # all positions
    pos=n.zeros([len(t),3])
    pos_tau=n.zeros([len(t),3])    
    # set initial position as 

    # p(t) = p_0 + u*[v0*t - a0*(e^{a1*t} - a0)]

    pos[:,0]=p[0] + u[0]*(v0*t - a0*(n.exp(a1*t)-0))
    pos[:,1]=p[1] + u[1]*(v0*t - a0*(n.exp(a1*t)-0))
    pos[:,2]=p[2] + u[2]*(v0*t - a0*(n.exp(a1*t)-0))

    pos_tau[:,0]=p[0] + u[0]*(v0*(t+tau) - a0*(n.exp(a1*(t+tau))-0))
    pos_tau[:,1]=p[1] + u[1]*(v0*(t+tau) - a0*(n.exp(a1*(t+tau))-0))
    pos_tau[:,2]=p[2] + u[2]*(v0*(t+tau) - a0*(n.exp(a1*(t+tau))-0))

    # doppler shifts
    # L(t+\tau) - L(t)
    n_t=len(t)
    n_pairs=len(mc.doppler_pairs)
    zpp=n.zeros([n_pairs,n_t],dtype=n.complex64)
    for i in range(n_t):
        for j in range(n_pairs):
            # tx to target phase
            L = n.linalg.norm(pos[i,:])
            L_tau = n.linalg.norm(pos_tau[i,:])
            
            
            # target  to antenna 0
            L0 = n.linalg.norm(pos[i,:]-n.array([ -ay[mc.doppler_pairs[j][0]],
                                                  -ax[mc.doppler_pairs[j][0]],
                                                  0.0
                                                 ]))

            # target to antenna 1
            L1_tau = n.linalg.norm(pos_tau[i,:]-n.array([ -ay[mc.doppler_pairs[j][1]],
                                                          -ax[mc.doppler_pairs[j][1]],
                                                          0.0
                                                         ]))
            zpp[j,i]=n.exp(-1j*2.0*n.pi*(L - L_tau)/mc.lam)*n.exp(-1j*2.0*n.pi*(L0 - L1_tau)/mc.lam)

    vel=n.zeros([n_t,3])
    acc=n.zeros([n_t,3])
    
    if calc_vel:
        vel[:,0]=u[0]*v0 - u[0]*a0*a1*n.exp(a1*t)
        vel[:,1]=u[1]*v0 - u[1]*a0*a1*n.exp(a1*t)
        vel[:,2]=u[2]*v0 - u[2]*a0*a1*n.exp(a1*t)
        
        acc[:,0]=- u[0]*a0*a1*a1*n.exp(a1*t)
        acc[:,1]=- u[1]*a0*a1*a1*n.exp(a1*t)
        acc[:,2]=- u[2]*a0*a1*a1*n.exp(a1*t)


    return({"pos":pos,"zpp":zpp,"vel":vel,"acc":acc})




def forward0(x,
             t,
             tau=1e-3,
             calc_vel=False
             ):
    # just velocity
    # antenna positions
    ax,ay=mc.antenna_pos()
    
    p = x[0:3]
    v = x[3:6]
    
    v0=n.linalg.norm(v)
    # unit vector
    u=v/v0

    # all positions
    pos=n.zeros([len(t),3])
    pos_tau=n.zeros([len(t),3])


    # set initial position as 

    # p(t) = p_0 + u*[v0*t - a0*(e^{a1*t} - a0)]

    pos[:,0]=p[0] + u[0]*v0*t
    pos[:,1]=p[1] + u[1]*v0*t
    pos[:,2]=p[2] + u[2]*v0*t

    pos_tau[:,0]=p[0] + u[0]*v0*(t+tau)
    pos_tau[:,1]=p[1] + u[1]*v0*(t+tau)
    pos_tau[:,2]=p[2] + u[2]*v0*(t+tau)

    n_t=len(t)
    n_pairs=len(mc.doppler_pairs)
    zpp=n.zeros([n_pairs,n_t],dtype=n.complex64)
    for i in range(n_t):
        for j in range(n_pairs):
            # tx to target phase
            L = n.linalg.norm(pos[i,:])
            L_tau = n.linalg.norm(pos_tau[i,:])
            
            
            # target  to antenna 0
            L0 = n.linalg.norm(pos[i,:]-n.array([ -ay[mc.doppler_pairs[j][0]],
                                                  -ax[mc.doppler_pairs[j][0]],
                                                  0.0
                                                 ]))

            # target to antenna 1
            L1_tau = n.linalg.norm(pos_tau[i,:]-n.array([ -ay[mc.doppler_pairs[j][1]],
                                                          -ax[mc.doppler_pairs[j][1]],
                                                          0.0
                                                         ]))
            zpp[j,i]=n.exp(-1j*2.0*n.pi*(L - L_tau)/mc.lam)*n.exp(-1j*2.0*n.pi*(L0 - L1_tau)/mc.lam)

    vel=n.zeros([n_t,3])
    acc=n.zeros([n_t,3])
    
    if calc_vel:
        vel[:,0]=u[0]*v0
        vel[:,1]=u[1]*v0
        vel[:,2]=u[2]*v0
        
        acc[:,0]=0
        acc[:,1]=0
        acc[:,2]=0

    return({"pos":pos,"zpp":zpp,"vel":vel,"acc":acc})

def forward1(x,
             t,
             tau=1e-3,
             calc_vel=False
             ):
    # just velocity
    # antenna positions
    ax,ay=mc.antenna_pos()
    
    p = x[0:3]
    v = x[3:6]
    a = x[6]    
    
    v0=n.linalg.norm(v)
    # unit vector
    u=v/v0

    # all positions
    pos=n.zeros([len(t),3])
    pos_tau=n.zeros([len(t),3])

    # set initial position as 

    pos[:,0]=p[0] + u[0]*(v0*t + 0.5*a*t**2.0)
    pos[:,1]=p[1] + u[1]*(v0*t + 0.5*a*t**2.0)
    pos[:,2]=p[2] + u[2]*(v0*t + 0.5*a*t**2.0)

    pos_tau[:,0]=p[0] + u[0]*(v0*(t+tau) + 0.5*a*(t+tau)**2.0)
    pos_tau[:,1]=p[1] + u[1]*(v0*(t+tau) + 0.5*a*(t+tau)**2.0)
    pos_tau[:,2]=p[2] + u[2]*(v0*(t+tau) + 0.5*a*(t+tau)**2.0)

    n_t=len(t)
    n_pairs=len(mc.doppler_pairs)
    zpp=n.zeros([n_pairs,n_t],dtype=n.complex64)
    for i in range(n_t):
        for j in range(n_pairs):
            # tx to target phase
            L = n.linalg.norm(pos[i,:])
            L_tau = n.linalg.norm(pos_tau[i,:])
            
            
            # target  to antenna 0
            L0 = n.linalg.norm(pos[i,:]-n.array([ -ay[mc.doppler_pairs[j][0]],
                                                  -ax[mc.doppler_pairs[j][0]],
                                                  0.0
                                                 ]))

            # target to antenna 1
            L1_tau = n.linalg.norm(pos_tau[i,:]-n.array([ -ay[mc.doppler_pairs[j][1]],
                                                          -ax[mc.doppler_pairs[j][1]],
                                                          0.0
                                                         ]))
            zpp[j,i]=n.exp(-1j*2.0*n.pi*(L - L_tau)/mc.lam)*n.exp(-1j*2.0*n.pi*(L0 - L1_tau)/mc.lam)

    vel=n.zeros([n_t,3])
    acc=n.zeros([n_t,3])
    
    if calc_vel:
        vel[:,0]=u[0]*(v0+a*t)
        vel[:,1]=u[1]*(v0+a*t)
        vel[:,2]=u[2]*(v0+a*t)
        
        acc[:,0]=a
        acc[:,1]=a
        acc[:,2]=a

    return({"pos":pos,"zpp":zpp,"vel":vel,"acc":acc})


def fit_simple_model(ea,no,up,t,zpp,mf,snr):
    # estimate starting position based on first measurement
    x0 = n.array([ea[0],no[0],up[0]])
    x1 = n.array([ea[-1],no[-1],up[-1]])
    dt = t[-1]-t[0]
    v0=(x1-x0)/dt
    v0_abs=n.linalg.norm(v0)

    # give no weight to measurements with low coherence (they are probably not point like targets in the main lobe)
    weight=n.repeat(1.0,len(t))
    weight[mf<0.8]=0.0

    # turn on and off durign fitting
    w2=n.repeat(1.0,len(t))
    w2[:]=1.0

    sig_i=150.0
    sig_u=300.0
    sig_rad=0.2    

    forward_model=None
    def ss(x):
        fr=forward0(x, t)
        p_model=fr["pos"]
        zpp_model=fr["zpp"]        

        s=n.sum(w2*weight*snr*(1/sig_i**2.0)*(p_model[:,0]-ea)**2.0 +
                w2*weight*snr*(1/sig_i**2.0)*(p_model[:,1]-no)**2.0  +
                w2*weight*snr*(1/sig_u**2.0)*(p_model[:,2]-up)**2.0)
        for dpi in range(len(mc.doppler_pairs)):
            s+=n.sum( w2*weight*snr*(1/sig_rad**2.0)*n.angle(n.exp(1j*n.angle(zpp[dpi,:]))*n.exp(-1j*n.angle(zpp_model[dpi,:])))**2.0 )
        return(s)

    # initial guess for 0 order model
    xhat_initial=n.zeros(6)
    xhat_initial[0:3]=x0
    xhat_initial[3:6]=v0
    
    xhat=so.fmin(ss,xhat_initial)
    s0=ss(xhat)
    rstd=[1e3,1e3,1e3,2e3,2e3,2e3]
    for i in range(3):
        xhat_e=n.random.randn(6)*rstd
        xhat1=so.fmin(ss,xhat+xhat_e)
        s1=ss(xhat)
        if s1<s0:
            xhat=xhat1
            s0=s1
    
    fr=forward0(xhat,t,calc_vel=True)
    p_model=fr["pos"]
    zpp_model=fr["zpp"]
    vel_model=fr["vel"]
    acc_model=fr["acc"]
    return({"pos_model":p_model,"zpp_model":zpp_model,"vel_model":vel_model,"acc_model":acc_model})

def fit_acc_model(ea,no,up,t,zpp,mf,snr):
    # constant acceleration

    x0 = n.array([ea[0],no[0],up[0]])
    x1 = n.array([ea[-1],no[-1],up[-1]])
    dt = t[-1]-t[0]
    v0=(x1-x0)/dt
    v0_abs=n.linalg.norm(v0)
    a0=-1e3

    # give no weight to measurements with low coherence (they are probably not point like targets in the main lobe)
    weight=n.repeat(1.0,len(t))
    weight[mf<0.8]=0.0

    # turn on and off durign fitting
    w2=n.repeat(1.0,len(t))
    w2[:]=1.0

    sig_i=150.0
    sig_u=300.0
    sig_rad=0.2    

    forward_model=None
    def ss(x):
        fr=forward1(x, t)
        p_model=fr["pos"]
        zpp_model=fr["zpp"]        

        s=n.sum(w2*weight*snr*(1/sig_i**2.0)*(p_model[:,0]-ea)**2.0 +
                w2*weight*snr*(1/sig_i**2.0)*(p_model[:,1]-no)**2.0  +
                w2*weight*snr*(1/sig_u**2.0)*(p_model[:,2]-up)**2.0)
        for dpi in range(len(mc.doppler_pairs)):
            s+=n.sum( w2*weight*snr*(1/sig_rad**2.0)*n.angle(n.exp(1j*n.angle(zpp[dpi,:]))*n.exp(-1j*n.angle(zpp_model[dpi,:])))**2.0 )
        return(s)

    # initial guess for 0 order model
    xhat_initial=n.zeros(7)
    xhat_initial[0:3]=x0
    xhat_initial[3:6]=v0
    xhat_initial[6]=a0
    
    xhat=so.fmin(ss,xhat_initial)
    s0=ss(xhat)
    rstd=[1e3,1e3,1e3,2e3,2e3,2e3,1e3]
    for i in range(3):
        xhat_e=n.random.randn(7)*rstd
        xhat1=so.fmin(ss,xhat+xhat_e)
        s1=ss(xhat)
        if s1<s0:
            xhat=xhat1
            s0=s1
    
    fr=forward1(xhat,t,calc_vel=True)
    p_model=fr["pos"]
    zpp_model=fr["zpp"]
    vel_model=fr["vel"]
    acc_model=fr["acc"]
    return({"pos_model":p_model,"zpp_model":zpp_model,"vel_model":vel_model,"acc_model":acc_model})


def fit_exp_model(ea,no,up,t,zpp,mf,snr):
    # exponential deceleration

    x0 = n.array([ea[0],no[0],up[0]])
    x1 = n.array([ea[-1],no[-1],up[-1]])
    dt = t[-1]-t[0]
    v0=(x1-x0)/dt
    v0_abs=n.linalg.norm(v0)
    a0=1.0
    a1=1.0    

    # give no weight to measurements with low coherence (they are probably not point like targets in the main lobe)
    weight=n.repeat(1.0,len(t))
    weight[mf<0.8]=0.0

    # turn on and off durign fitting
    w2=n.repeat(1.0,len(t))
    w2[:]=1.0

    sig_i=150.0
    sig_u=300.0
    sig_rad=0.2    

    forward_model=None
    def ss(x):
        fr=forward(x, t)
        p_model=fr["pos"]
        zpp_model=fr["zpp"]        

        s=n.sum(w2*weight*snr*(1/sig_i**2.0)*(p_model[:,0]-ea)**2.0 +
                w2*weight*snr*(1/sig_i**2.0)*(p_model[:,1]-no)**2.0  +
                w2*weight*snr*(1/sig_u**2.0)*(p_model[:,2]-up)**2.0)
        for dpi in range(len(mc.doppler_pairs)):
            s+=n.sum( w2*weight*snr*(1/sig_rad**2.0)*n.angle(n.exp(1j*n.angle(zpp[dpi,:]))*n.exp(-1j*n.angle(zpp_model[dpi,:])))**2.0 )
        return(s)

    # initial guess for 0 order model
    xhat_initial=n.zeros(8)
    xhat_initial[0:3]=x0
    xhat_initial[3:6]=v0
    xhat_initial[6]=a0
    xhat_initial[7]=a1
    
    xhat=so.fmin(ss,xhat_initial)
    s0=ss(xhat)
    rstd=[1e3,1e3,1e3,2e3,2e3,2e3,0.5,0.5]
    for i in range(3):
        xhat_e=n.random.randn(8)*rstd
        xhat1=so.fmin(ss,xhat+xhat_e)
        s1=ss(xhat)
        if s1<s0:
            xhat=xhat1
            s0=s1
    
    fr=forward(xhat,t,calc_vel=True)
    p_model=fr["pos"]
    zpp_model=fr["zpp"]
    vel_model=fr["vel"]
    acc_model=fr["acc"]
    return({"pos_model":p_model,"zpp_model":zpp_model,"vel_model":vel_model,"acc_model":acc_model})

    

def fit_trajectory2(fname,
                   plot_initial_guess=False,
                   plot_estimate=True,
                   N_samples=500):
    """
    exponential model for acceleration
    """
    try:
        print(fname)
        h=h5py.File(fname,"a")
    except:
        print("couldn't open file %s"%(fname))
        traceback.print_exc()
        return
    if "pos_e" not in h.keys() or "anemone_mf" not in h.keys():
        print("no imaging results found. skipping")
        return

    if "expfit_xhat" in h.keys() and not mc.opts.reanalyze:
        print("already analyzed. skipping")
        return
        
    ea=n.copy(h["pos_e"][()])
    snr=n.copy(h["snr"][()])
    no=n.copy(h["pos_n"][()])
    up=n.copy(h["pos_u"][()])
    
    mf=n.copy(h["anemone_mf"][()])
        
    zpp=n.copy(h["zpp"][()])
    gidx=n.copy(h["gidx"][()])
    t=n.copy(h["t_idx"][()])
    tshift=n.min(t)*mc.ipp
    t0=h["t0"][()]
    t=t[gidx]*mc.ipp
    t=t-n.min(t)
    zpp=zpp[:,gidx]
    snr=snr[gidx]

    # how many positions have a bad coherence
    bad_fraction=n.sum(mf<0.8)/len(mf)
    bad_coh_idx=n.where( mf < 0.8)[0]
    
    if (len(gidx) < 5) or (bad_fraction > 0.5):
        print("too short or too many bad coherences. ignoring measurement")
        return


#    fitres=fit_simple_model(ea,no,up,t,zpp,mf,snr)
    fitres=fit_acc_model(ea,no,up,t,zpp,mf,snr)
#    fitres=fit_exp_model(ea,no,up,t,zpp,mf,snr)    


    vel_model=fitres["vel_model"]
    acc_model=fitres["acc_model"]
    zpp_model=fitres["zpp_model"]
    p_model=fitres["pos_model"]
    

        
    if plot_estimate:
        fig,((ax11,ax12,ax13),(ax21,ax22,ax23),(ax31,ax32,ax33))=plt.subplots(3,3,figsize=(12,9))
        
        ax11.plot(t,p_model[:,0]/1e3)
        ax11.plot(t,ea/1e3,".")
        ax11.set_xlabel("Time (s)")
        ax11.set_ylabel("East (km)")
        
        ax12.plot(t,p_model[:,1]/1e3)
        ax12.plot(t,no/1e3,".")
        ax12.set_xlabel("Time (s)")
        ax12.set_ylabel("North (km)")
        
        ax13.plot(t,p_model[:,2]/1e3)
        ax13.plot(t,up/1e3,".")
        ax13.set_xlabel("Time (s)")
        ax13.set_ylabel("Up (km)")

        for dpi in range(len(mc.doppler_pairs)):
            ax21.plot(t,n.angle(zpp_model[dpi,:]),color="C%d"%(dpi))
            ax21.plot(t,n.angle(zpp[dpi,:]),".",color="C%d"%(dpi))
        
        ax21.set_xlabel("Time (s)")
        ax21.set_ylabel("Doppler phase (rad)")


        abs_vel=n.sqrt(vel_model[:,0]**2.0+vel_model[:,1]**2.0+vel_model[:,2]**2.0)/1e3
        ax22.plot(t,abs_vel)
        ax22.set_title("$|\\vec{v}(0)|=%1.2f$ km/s"%(abs_vel[0]))
        ax22.set_xlabel("Time (s)")
        ax22.set_ylabel("Velocity (kms)")        

        ax23.plot(t,n.sqrt(acc_model[:,0]**2.0+acc_model[:,1]**2.0+acc_model[:,2]**2.0)/1e3)
        ax23.set_xlabel("Time (s)")
        ax23.set_ylabel("Deceleration (km/s$^{2}$)")


        hex_l=n.copy(h["hex_l"][()])
        hex_m=n.copy(h["hex_m"][()])            
        anemone_l=n.copy(h["anemone_l"][()])
        anemone_m=n.copy(h["anemone_m"][()])            
        ax31.plot(hex_l,hex_m,".",label="hex",color="orange",zorder=2)
        ax31.scatter(anemone_l,anemone_m,c=10.0*n.log10(snr),zorder=3,s=4)

        # null at 0.08
        u_f, g_f=mc.get_beam_pattern_full()
        ax31.contourf(u_f,u_f,20.0*n.log10(g_f),cmap="gray",zorder=1)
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
        L0 = n.sqrt( vel_model[0,0]**2.0 + vel_model[0,1]**2.0 + vel_model[0,2]**2.0 )
        initial_elevation=180.0*n.arcsin(-vel_model[0,2]/L0)/n.pi
        ax31.set_title("el=%1.2f$^{\circ}$"%(initial_elevation))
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

        
        # only pick parts of trajectory that are well within the main lobe of the TX gain pattern
        rcs_idx=n.where( n.sqrt(anemone_l**2.0 + anemone_m**2.0) < 0.05 )[0]
        rcs_dist=n.sqrt( ea**2.0 + no**2.0 + up**2.0 )
        rcs_est=mc.estimate_rcs(anemone_l,anemone_m,rcs_dist,snr)
        if len(rcs_idx) == 0:
            max_rcs_est=n.nan
        else:
            max_rcs_est=n.max(rcs_est[rcs_idx])

        ax33.plot(t,10.0*n.log10(rcs_est),".",color="red")
        ax33.plot(t[rcs_idx],10.0*n.log10(rcs_est[rcs_idx]),".",color="green")            
        ax33.set_xlabel("Time (s)")
        ax33.set_ylabel("RCS (dBsm)")
        
            
        ax33.set_title("RCS=%1.2f (dBsm)"%(10.0*n.log10(max_rcs_est)))
        ax332 = ax33.twinx()
        ax332.plot(t,10.0*n.log10(snr),".",color="lightblue")
        ax332.set_ylabel("SNR (dB)")

        plt.tight_layout()
        if mc.opts.interactive:
            plt.show()
        else:
            plt.savefig("%s_fimg.png"%(fname))
            plt.close()
            plt.clf()
        
        
    h.close()
    

if __name__ == "__main__":
    if mc.opts.fname != None:
        fl=[mc.opts.fname]
    else:
        fl=glob.glob("%s/2*.h5"%(mc.data_path))
        fl.sort()
    for fi in range(rank, len(fl), size):
        f=fl[fi]
        fit_trajectory2(f)
#    print(len(sys.argv))
 #   if len(sys.argv) == 2:
#        fit_trajectory_posvel(sys.argv[1])
  #      print(sys.argv[1])
   #     fit_trajectory2(sys.argv[1])

#        fit_trajectory_posvelacc(sys.argv[1])        

#        fit_trajectory3(sys.argv[1])
        
