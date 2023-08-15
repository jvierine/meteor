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

    # acceleration terms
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
            # note that the imaging has flipped coordinates, which is why -ay, -ax instead of x,y!
            L0 = n.linalg.norm(pos[i,:]-n.array([ -ay[mc.doppler_pairs[j][0]],
                                                  -ax[mc.doppler_pairs[j][0]],
                                                  0.0
                                                 ]))

            L0_tau = n.linalg.norm(pos_tau[i,:]-n.array([ -ay[mc.doppler_pairs[j][1]],
                                                          -ax[mc.doppler_pairs[j][1]],
                                                          0.0
                                                         ]))
            zpp[j,i]=n.exp(-1j*2.0*n.pi*(L0 - L0_tau)/mc.lam)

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
    #
    # p(t) = p0 - v0(1-

    # estimate starting position based on first measurement
    x0 = n.array([ea[0],no[0],up[0]])
    x1 = n.array([ea[-1],no[-1],up[-1]])
    dt = t[-1]-t[0]
    v0=(x1-x0)/dt
    v0_abs=n.linalg.norm(v0)
    a0=1.0
    a1=1.0

    xhat_initial=n.zeros(8)
    xhat_initial[0:3]=x0
    xhat_initial[3:6]=v0
    xhat_initial[6]=1.0
    xhat_initial[7]=1.0 

    if plot_initial_guess:
        colors=["C0","C1","C2","C3","C4"]
        fr=forward(xhat_initial, t)
        pos=fr["pos"]
        mzpp=fr["zpp"]        
        plt.subplot(221)
        plt.plot(t,pos[:,0])
        plt.plot(t,ea,".")
        plt.subplot(222)
        plt.plot(t,pos[:,1])
        plt.plot(t,no,".")
        plt.subplot(223)
        plt.plot(t,pos[:,2])
        plt.plot(t,up,".")
        plt.subplot(224)
        for dpi in range(len(mc.doppler_pairs)):
            plt.plot(t,n.angle(mzpp[dpi,:]),color=colors[dpi])
            plt.plot(t,n.angle(zpp[dpi,:]),".",color=colors[dpi])

        plt.show()

    # give no weight to measurements with low coherence (they are probably not point like targets in the main lobe)
    weight=n.repeat(1.0,len(t))
    weight[mf<0.8]=0.0

    # turn on and off durign fitting
    w2=n.repeat(1.0,len(t))
    w2[:]=1.0

    sig_i=150.0
    sig_u=150.0
    sig_rad=0.2
    
    def ss(x):
        fr=forward(x, t)
        p_model=fr["pos"]
        zpp_model=fr["zpp"]        

        s=n.sum(w2*weight*snr*(1/sig_i**2.0)*(p_model[:,0]-ea)**2.0 +
                w2*weight*snr*(1/sig_i**2.0)*(p_model[:,1]-no)**2.0  +
                w2*weight*snr*(1/sig_u**2.0)*snr*(p_model[:,2]-up)**2.0)
        for dpi in range(len(mc.doppler_pairs)):
            s+=n.sum( w2*weight*snr*(1/sig_rad**2.0)*n.angle(n.exp(1j*n.angle(zpp[dpi,:]))*n.exp(-1j*n.angle(zpp_model[dpi,:])))**2.0 )
#        print(x)
 #       print(s)
        return(s)

    # randomly turn measurements on and off
    
    xhat=so.fmin(ss,xhat_initial)
    xhat=so.fmin(ss,xhat)
    
    fr=forward(xhat,t,calc_vel=True)
    p_model=fr["pos"]
    zpp_model=fr["zpp"]
    vel_model=fr["vel"]
    acc_model=fr["acc"]            
        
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

        plt.show()
        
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
        
