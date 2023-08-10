import maarsy_config as mc
import matplotlib
if not mc.opts.interactive:
    matplotlib.use('Agg')
else:
    print("interactive plots")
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



min_pos_std=50.0
min_up_std=300.0

def forward_posvel(x0,v0,t):
    v0_abs=n.linalg.norm(v0)
    u=v0/v0_abs

    n_t=len(t)
    pos = n.zeros([n_t,3])
    dop_phase = n.zeros([2,n_t],dtype=n.complex64)

    for i in range(n_t):
        pos[i,:]=x0 + v0*t[i]
        vel_proj=n.dot(v0,pos[i,:])/n.linalg.norm(pos[i,:])
        dop_phase[0,i]=n.exp(1j*4.0*n.pi*vel_proj*mc.ipp/mc.lam)
        dop_phase[1,i]=n.exp(1j*4.0*n.pi*2*vel_proj*mc.ipp/mc.lam)

    return(pos,dop_phase)

def forward_posvelacc(x0,v0,a,t):
    v0_abs=n.linalg.norm(v0)
    u=v0/v0_abs

    n_t=len(t)
    pos = n.zeros([n_t,3])
    dop_phase = n.zeros([2,n_t],dtype=n.complex64)

    for i in range(n_t):
        pos[i,:]=x0 + v0*t[i] + 0.5*a*u*t[i]**2.0
        vel = v0 + a*u*t[i]
        vel_proj=n.dot(vel,pos[i,:])/n.linalg.norm(pos[i,:])
        dop_phase[0,i]=n.exp(1j*4.0*n.pi*vel_proj*mc.ipp/mc.lam)
        dop_phase[1,i]=n.exp(1j*4.0*n.pi*2*vel_proj*mc.ipp/mc.lam)

    return(pos,dop_phase)

def forward3(x0,v0,a,a1,t):
    v0_abs=n.linalg.norm(v0)
    u=v0/v0_abs

    n_t=len(t)
    pos = n.zeros([n_t,3])
    dop_phase = n.zeros([2,n_t],dtype=n.complex64)

    for i in range(n_t):
        pos[i,:]=x0 + v0*t[i] + 0.5*a*u*t[i]**2.0 + (1.0/3.0)*a1*u*t[i]**3.0
        vel = v0 + a*u*t[i] + a1*u*t[i]**2.0
        vel_proj=n.dot(vel,pos[i,:])/n.linalg.norm(pos[i,:])
        dop_phase[0,i]=n.exp(1j*4.0*n.pi*vel_proj*mc.ipp/mc.lam)
        dop_phase[1,i]=n.exp(1j*4.0*n.pi*2*vel_proj*mc.ipp/mc.lam)

    return(pos,dop_phase)


def forward(x0,t,a0=0.0,a1=0.0,v0=n.array([0,0,0])):
    v0_abs=n.linalg.norm(v0)    
    u=v0/v0_abs

    #vt = (v0_abs - a0*n.exp(a1*t))*u
    #dt=n.diff(t)

    # east, north, up
    pos=n.zeros([len(t),3])
    pos[0,:]=x0
    dop_phase = n.zeros(len(t),dtype=n.complex64)
    dop_phase2 = n.zeros(len(t),dtype=n.complex64)    

    # velocity projected towards the receiver
    vel_proj=n.dot( (v0_abs - a0*n.exp(a1*0.0))*u, pos[0,:])/n.linalg.norm(pos[0,:])
    
    dop_phase[0]=n.exp(1j*4.0*n.pi*vel_proj*mc.ipp/mc.lam)
    dop_phase2[0]=n.exp(1j*4.0*n.pi*vel_proj*2*mc.ipp/mc.lam)
    
    for i in range(1,len(t)):
        v = (v0_abs - a0*n.exp(a1*t[i]))*u
        dt=(t[i]-t[i-1])
        pos[i,:]=pos[i-1,:]+dt*v

        # velocity projected towards the receiver
        vel_proj=n.dot(v,pos[i,:])/n.linalg.norm(pos[i,:])
        
        # amount of doppler phase progression during an ipp
        dop_phase[i]=n.exp(1j*4.0*n.pi*vel_proj*mc.ipp/mc.lam)
        dop_phase2[i]=n.exp(1j*4.0*n.pi*2*vel_proj*mc.ipp/mc.lam)

    # return the two observables. position and doppler pulse-to-pulse phase as a function of time
    return(pos,dop_phase,dop_phase2)




def fit_trajectory_posvel(fname,
                          plot_initial_guess=False,
                          plot_estimate=True,
                          N_samples=500):
    
    h=h5py.File(fname,"r")
    ea=h["pos_e"][()]
    snr=h["snr"][()]    
    no=h["pos_n"][()]
    up=h["pos_u"][()]
    zpp=h["zpp"][()]
    gidx=h["gidx"][()]                        
    t=h["t_idx"][()]
    t=t[gidx]*mc.ipp
    t=t-n.min(t)
    zpp=zpp[:,gidx]
    snr=snr[gidx]

    # estimate starting position based on first measurement
    x0 = n.array([ea[0],no[0],up[0]])
    x1 = n.array([ea[-1],no[-1],up[-1]])
    dt = t[-1]-t[0]
    v0=(x1-x0)/dt

    if plot_initial_guess:
        pos,dop_phase=forward_posvel(x0,v0,t)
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
        plt.plot(t,n.angle(dop_phase[0,:]))
        plt.plot(t,n.angle(dop_phase[1,:]))        
        plt.plot(t,n.angle(zpp[0,:]),".")
        plt.plot(t,n.angle(zpp[1,:]),".")        
        plt.show()

    def ss(x):
        x0=x[0:3]
        v0=x[3:6]
        p_model,dop_model=forward_posvel(x0,v0,t)

        s=n.sum(snr*(p_model[:,0]-ea)**2.0 +
                snr*(p_model[:,1]-no)**2.0  +
                snr*(p_model[:,2]-up)**2.0 +
                snr*1e4*n.angle(n.exp(1j*n.angle(zpp[0,:]))*n.exp(-1j*n.angle(dop_model[0,:])))**2.0 +
                snr*1e4*n.angle(n.exp(1j*n.angle(zpp[1,:]))*n.exp(-1j*n.angle(dop_model[1,:])))**2.0)
        print(s)
        print(x)
        return(s)

    # try out several different doppler aliases!
    v0_abs=n.linalg.norm(v0)
    u0=v0/v0_abs
    best=1e99
    best_xhat=[]
    for vi in range(-5,5):
        v0_try = (v0_abs + vi*1e3)*u0
        if (v0_abs + vi*1e3) > 0:
            xhat=so.fmin(ss,[x0[0],x0[1],x0[2],v0_try[0],v0_try[1],v0_try[2]])
            rsum=ss(xhat)
            if rsum  < best:
                best_xhat=xhat
                best=rsum
            
    xhat=so.fmin(ss,best_xhat)

    x0=xhat[0:3]
    v0=xhat[3:6]

    pos,dop_phase=forward_posvel(x0,v0,t)
#    ea_var=n.var(pos[:,0]-ea)
 #   no_var=n.var(pos[:,1]-no)
  #  up_var=n.var(pos[:,2]-up)


    ea_var=n.var(pos[:,0]-ea)
    # make sure that position variance is not underestimated
    if n.sqrt(ea_var) < min_pos_std:
        ea_var = min_pos_std**2.0
        
    no_var=n.var(pos[:,1]-no)
    if n.sqrt(no_var) < min_pos_std:
        no_var = min_pos_std**2.0
    
    up_var=n.var(pos[:,2]-up)
    if n.sqrt(up_var) < min_up_std:
        up_var = min_up_std**2.0

    
    angle1_var=n.mean(n.angle(n.exp(1j*n.angle(zpp[0,:]))*n.exp(-1j*n.angle(dop_phase[0,:])))**2.0)
    angle2_var=n.mean(n.angle(n.exp(1j*n.angle(zpp[1,:]))*n.exp(-1j*n.angle(dop_phase[1,:])))**2.0)

    n_meas = len(t)*5
    n_t=len(t)
    n_par = len(xhat)
    
    J = n.zeros([n_meas,n_par])
    dxs=[10.0,10.0,10.0,10.0,10.0,10.0]
    for i in range(n_par):
        xhat_d=n.copy(xhat)
        dx=dxs[i]
        xhat_d[i]=xhat_d[i]+dx
        x0=xhat_d[0:3]
        v0=xhat_d[3:6]
        pos_d,dop_phase_d=forward_posvel(x0,v0,t)
        J[0:n_t,i]= ((pos_d[:,0]-pos[:,0])/dx)/n.sqrt(ea_var)
        J[n_t:(2*n_t),i]=((pos_d[:,1]-pos[:,1])/dx)/n.sqrt(no_var)
        J[(2*n_t):(3*n_t),i]=((pos_d[:,2]-pos[:,2])/dx)/n.sqrt(up_var)
        J[(3*n_t):(4*n_t),i]=(n.angle(n.exp(1j*n.angle(dop_phase_d[0,:]))*n.exp(-1j*n.angle(dop_phase[0,:])))/dx)/n.sqrt(angle1_var)
        J[(4*n_t):(5*n_t),i]=(n.angle(n.exp(1j*n.angle(dop_phase_d[1,:]))*n.exp(-1j*n.angle(dop_phase[1,:])))/dx)/n.sqrt(angle2_var)

    Sigma_p=n.linalg.inv(n.dot(n.transpose(J),J))

    err_std=n.sqrt(n.diag(Sigma_p))
    print("max likelihood")    
    print(xhat)
    print("vel %1.2f +/- %1.2f km/s a1 %1.2f a2 %1.2f"%(n.linalg.norm(xhat[3:6])/1e3, n.linalg.norm(err_std[3:6]*2)/1e3, n.sqrt(angle1_var), n.sqrt(angle2_var)))
    
    print("error std")    
    print(err_std)
#    if n.max(err_std[3:6]) > 2e3:
 #       print("too large standard deviation. not saving")
  #      return
    
    x0p=xhat[0:3]
    v0p=xhat[3:6]
    
    if plot_estimate:
        fig,((ax11,ax12,ax13),(ax21,ax22,ax23))=plt.subplots(2,3,figsize=(12,6))
        
        pos,dop_phase=forward_posvel(x0p,v0p,t)
        ax11.plot(t,pos[:,0])
        ax11.plot(t,ea,".")
        
        ax12.plot(t,pos[:,1])
        ax12.plot(t,no,".")
        
        ax13.plot(t,pos[:,2])
        ax13.plot(t,up,".")


        ax21.plot(t,n.angle(dop_phase[0,:]),color="lightblue")
        ax21.plot(t,n.angle(zpp[0,:]),".",color="darkblue")

        ax21.plot(t,n.angle(dop_phase[1,:]),color="pink")
        ax21.plot(t,n.angle(zpp[1,:]),".",color="darkred")

        
#        ax21.plot(t,n.angle(dop_phase[0,:]),color="blue")
 #       ax21.plot(t,n.angle(zpp[0,:]),".",color="blue")

  #      ax21.plot(t,n.angle(dop_phase[1,:]),color="orange")
   #     ax21.plot(t,n.angle(zpp[1,:]),".",color="orange")

        if True:
            for i in range(N_samples):
            
                parr_err=n.random.multivariate_normal(n.zeros(n_par),Sigma_p)
                xhat_e = xhat+2*parr_err
                x0=xhat_e[0:3]
                v0=xhat_e[3:6]

                pos,dop_phase=forward_posvel(x0,v0,t)
                ax11.plot(t,pos[:,0],color="lightgray",zorder=0)
                ax12.plot(t,pos[:,1],color="lightgray",zorder=0)
                ax13.plot(t,pos[:,2],color="lightgray",zorder=0)
                
                ax21.plot(t,n.angle(dop_phase[0,:]),color="lightgray",zorder=0)
                ax21.plot(t,n.angle(dop_phase[1,:]),color="lightgray",zorder=0)
                
        plt.show()
        
    

    
        
    h.close()


def fit_trajectory_posvelacc(fname,
                             plot_initial_guess=False,
                             plot_estimate=True,
                             N_samples=500):
    
    h=h5py.File(fname,"r")
    ea=h["pos_e"][()]
    snr=h["snr"][()]    
    no=h["pos_n"][()]
    up=h["pos_u"][()]
    zpp=h["zpp"][()]
    gidx=h["gidx"][()]                        
    t=h["t_idx"][()]
    t=t[gidx]*mc.ipp
    t=t-n.min(t)
    zpp=zpp[:,gidx]
    snr=snr[gidx]

    # estimate starting position based on first measurement
    x0 = n.array([ea[0],no[0],up[0]])
    x1 = n.array([ea[-1],no[-1],up[-1]])
    dt = t[-1]-t[0]
    v0=(x1-x0)/dt

    if plot_initial_guess:
        pos,dop_phase=forward_posvelacc(x0,v0,0.0,t)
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
        plt.plot(t,n.angle(dop_phase[0,:]))
        plt.plot(t,n.angle(dop_phase[1,:]))        
        plt.plot(t,n.angle(zpp[0,:]),".")
        plt.plot(t,n.angle(zpp[1,:]),".")        
        plt.show()

    def ss(x):
        x0=x[0:3]
        v0=x[3:6]
        a=x[6]
        p_model,dop_model=forward_posvelacc(x0,v0,a,t)

        s=n.sum(snr*(p_model[:,0]-ea)**2.0 +
                snr*(p_model[:,1]-no)**2.0  +
                snr*(p_model[:,2]-up)**2.0 +
                snr*1e4*n.angle(n.exp(1j*n.angle(zpp[0,:]))*n.exp(-1j*n.angle(dop_model[0,:])))**2.0 +
                snr*1e4*n.angle(n.exp(1j*n.angle(zpp[1,:]))*n.exp(-1j*n.angle(dop_model[1,:])))**2.0)
        print(s)
        print(x)
        return(s)

    # try out several different doppler aliases!
    v0_abs=n.linalg.norm(v0)
    u0=v0/v0_abs
    best=1e99
    best_xhat=[]
    for vi in range(-3,3):
        v0_try = (v0_abs + vi*1e3)*u0
        if (v0_abs + vi*1e3) > 0:
            xhat=so.fmin(ss,[x0[0],x0[1],x0[2],v0_try[0],v0_try[1],v0_try[2],-20e3])
            rsum=ss(xhat)
            if rsum  < best:
                best_xhat=xhat
                best=rsum
            
    xhat=so.fmin(ss,best_xhat)

    x0=xhat[0:3]
    v0=xhat[3:6]
    a=xhat[6]

    pos,dop_phase=forward_posvelacc(x0,v0,a,t)
    ea_var=n.var(pos[:,0]-ea)
    no_var=n.var(pos[:,1]-no)
    up_var=n.var(pos[:,2]-up)
    angle1_var=n.var(n.angle(n.exp(1j*n.angle(zpp[0,:]))*n.exp(-1j*n.angle(dop_phase[0,:]))))
    angle2_var=n.var(n.angle(n.exp(1j*n.angle(zpp[1,:]))*n.exp(-1j*n.angle(dop_phase[1,:]))))

    n_meas = len(t)*5
    n_t=len(t)
    n_par = len(xhat)
    
    J = n.zeros([n_meas,n_par])
    dxs=[10.0,10.0,10.0,10.0,10.0,10.0,10.0]
    for i in range(n_par):
        xhat_d=n.copy(xhat)
        dx=dxs[i]
        xhat_d[i]=xhat_d[i]+dx
        x0=xhat_d[0:3]
        v0=xhat_d[3:6]
        a=xhat_d[6]
        pos_d,dop_phase_d=forward_posvelacc(x0,v0,a,t)
        J[0:n_t,i]= ((pos_d[:,0]-pos[:,0])/dx)/n.sqrt(ea_var)
        J[n_t:(2*n_t),i]=((pos_d[:,1]-pos[:,1])/dx)/n.sqrt(no_var)
        J[(2*n_t):(3*n_t),i]=((pos_d[:,2]-pos[:,2])/dx)/n.sqrt(up_var)
        J[(3*n_t):(4*n_t),i]=(n.angle(n.exp(1j*n.angle(dop_phase_d[0,:]))*n.exp(-1j*n.angle(dop_phase[0,:])))/dx)/n.sqrt(angle1_var)
        J[(4*n_t):(5*n_t),i]=(n.angle(n.exp(1j*n.angle(dop_phase_d[1,:]))*n.exp(-1j*n.angle(dop_phase[1,:])))/dx)/n.sqrt(angle2_var)

    Sigma_p=n.linalg.inv(n.dot(n.transpose(J),J))

    err_std=n.sqrt(n.diag(Sigma_p))
    print("max likelihood")    
    print(xhat)
    print("vel %1.2f +/- %1.2f km/s"%(n.linalg.norm(xhat[3:6])/1e3, n.linalg.norm(err_std[3:6]*2)/1e3))
    
    print("error std")    
    print(err_std)
#    if n.max(err_std[3:6]) > 2e3:
 #       print("too large standard deviation. not saving")
  #      return
    
    x0p=xhat[0:3]
    v0p=xhat[3:6]
    ap=xhat[6]
    if plot_estimate:
        fig,((ax11,ax12,ax13),(ax21,ax22,ax23))=plt.subplots(2,3,figsize=(12,6))
        
        pos,dop_phase=forward_posvelacc(x0p,v0p,ap,t)
        ax11.plot(t,pos[:,0])
        ax11.plot(t,ea,".")
        
        ax12.plot(t,pos[:,1])
        ax12.plot(t,no,".")
        
        ax13.plot(t,pos[:,2])
        ax13.plot(t,up,".")

        ax21.plot(t,n.angle(dop_phase[0,:]),color="lightblue")
        ax21.plot(t,n.angle(zpp[0,:]),".",color="darkblue")

        ax21.plot(t,n.angle(dop_phase[1,:]),color="pink")
        ax21.plot(t,n.angle(zpp[1,:]),".",color="darkred")

        ax22.plot(t,(n.linalg.norm(v0p)+ap*t)/1e3)
        ax22.set_xlabel("Time (s)")
        ax22.set_ylabel("Velocity (km/s)")        

        ax23.plot(t,n.repeat(ap,len(t))/1e3)
        ax23.set_xlabel("Time (s)")
        ax23.set_ylabel("Acceleration (km/s$^2$)")        
        
        if True:
            for i in range(N_samples):
            
                parr_err=n.random.multivariate_normal(n.zeros(n_par),Sigma_p)
                xhat_e = xhat+2*parr_err
                x0=xhat_e[0:3]
                v0=xhat_e[3:6]
                a=xhat_e[6]

                pos,dop_phase=forward_posvelacc(x0,v0,a,t)
                ax11.plot(t,pos[:,0],color="lightgray",zorder=0)
                ax12.plot(t,pos[:,1],color="lightgray",zorder=0)
                ax13.plot(t,pos[:,2],color="lightgray",zorder=0)
                
                ax21.plot(t,n.angle(dop_phase[0,:]),color="lightgray",zorder=0)
                ax21.plot(t,n.angle(dop_phase[1,:]),color="lightgray",zorder=0)

                ax22.plot(t,(n.linalg.norm(v0)+a*t)/1e3,color="lightgray",zorder=0)

                ax23.plot(t,n.repeat(a,len(t))/1e3,color="lightgray",zorder=0)
        plt.tight_layout()
        plt.show()
        
    h.close()



def fit_trajectory3(fname,
                    plot_initial_guess=False,
                    plot_estimate=True,
                    N_samples=500):
    # third order polynomial trajectory
    
    h=h5py.File(fname,"r")
    ea=n.copy(h["pos_e"][()])
    snr=n.copy(h["snr"][()])
    no=n.copy(h["pos_n"][()])
    up=n.copy(h["pos_u"][()])
    zpp=n.copy(h["zpp"][()])
    gidx=n.copy(h["gidx"][()])
    t=h["t_idx"][()]
    t=t[gidx]*mc.ipp
    t=t-n.min(t)
    zpp=zpp[:,gidx]
    snr=snr[gidx]

    # estimate starting position based on first measurement
    x0 = n.array([ea[0],no[0],up[0]])
    x1 = n.array([ea[-1],no[-1],up[-1]])
    dt = t[-1]-t[0]
    v0=(x1-x0)/dt

    if plot_initial_guess:
        pos,dop_phase=forward3(x0,v0,0.0,0.0,t)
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
        plt.plot(t,n.angle(dop_phase[0,:]))
        plt.plot(t,n.angle(dop_phase[1,:]))        
        plt.plot(t,n.angle(zpp[0,:]),".")
        plt.plot(t,n.angle(zpp[1,:]),".")        
        plt.show()

    def ss(x):
        x0=x[0:3]
        v0=x[3:6]
        a=x[6]
        a1=x[7]        
        p_model,dop_model=forward3(x0,v0,a,a1,t)

        s=n.sum(snr*(p_model[:,0]-ea)**2.0 +
                snr*(p_model[:,1]-no)**2.0  +
                snr*(p_model[:,2]-up)**2.0 +
                snr*1e4*n.angle(n.exp(1j*n.angle(zpp[0,:]))*n.exp(-1j*n.angle(dop_model[0,:])))**2.0 +
                snr*1e4*n.angle(n.exp(1j*n.angle(zpp[1,:]))*n.exp(-1j*n.angle(dop_model[1,:])))**2.0)
        print(s)
        print(x)
        return(s)

    # try out several different doppler aliases!
    v0_abs=n.linalg.norm(v0)
    u0=v0/v0_abs
    best=1e99
    best_xhat=[]
    for vi in range(-3,3):
        v0_try = (v0_abs + vi*1e3)*u0
        if (v0_abs + vi*1e3) > 0:
            xhat=so.fmin(ss,[x0[0],x0[1],x0[2],v0_try[0],v0_try[1],v0_try[2],-20e3,-2e3])
            rsum=ss(xhat)
            if rsum  < best:
                best_xhat=xhat
                best=rsum
            
    xhat=so.fmin(ss,best_xhat)

    x0=xhat[0:3]
    v0=xhat[3:6]
    a=xhat[6]
    a1=xhat[7]    

    pos,dop_phase=forward3(x0,v0,a,a1,t)
    ea_var=n.var(pos[:,0]-ea)
    no_var=n.var(pos[:,1]-no)
    up_var=n.var(pos[:,2]-up)
    angle1_var=n.var(n.angle(n.exp(1j*n.angle(zpp[0,:]))*n.exp(-1j*n.angle(dop_phase[0,:]))))
    angle2_var=n.var(n.angle(n.exp(1j*n.angle(zpp[1,:]))*n.exp(-1j*n.angle(dop_phase[1,:]))))

    n_meas = len(t)*5
    n_t=len(t)
    n_par = len(xhat)
    
    J = n.zeros([n_meas,n_par])
    dxs=[10.0,10.0,10.0,10.0,10.0,10.0,10.0,10.0]
    for i in range(n_par):
        xhat_d=n.copy(xhat)
        dx=dxs[i]
        xhat_d[i]=xhat_d[i]+dx
        x0=xhat_d[0:3]
        v0=xhat_d[3:6]
        a=xhat_d[6]
        a1=xhat_d[7]        
        pos_d,dop_phase_d=forward3(x0,v0,a,a1,t)
        J[0:n_t,i]= ((pos_d[:,0]-pos[:,0])/dx)/n.sqrt(ea_var)
        J[n_t:(2*n_t),i]=((pos_d[:,1]-pos[:,1])/dx)/n.sqrt(no_var)
        J[(2*n_t):(3*n_t),i]=((pos_d[:,2]-pos[:,2])/dx)/n.sqrt(up_var)
        J[(3*n_t):(4*n_t),i]=(n.angle(n.exp(1j*n.angle(dop_phase_d[0,:]))*n.exp(-1j*n.angle(dop_phase[0,:])))/dx)/n.sqrt(angle1_var)
        J[(4*n_t):(5*n_t),i]=(n.angle(n.exp(1j*n.angle(dop_phase_d[1,:]))*n.exp(-1j*n.angle(dop_phase[1,:])))/dx)/n.sqrt(angle2_var)

    Sigma_p=n.linalg.inv(n.dot(n.transpose(J),J))

    err_std=n.sqrt(n.diag(Sigma_p))
    print("max likelihood")    
    print(xhat)
    print("vel %1.2f +/- %1.2f km/s"%(n.linalg.norm(xhat[3:6])/1e3, n.linalg.norm(err_std[3:6]*2)/1e3))
    
    print("error std")    
    print(err_std)
    
    x0p=xhat[0:3]
    v0p=xhat[3:6]
    ap=xhat[6]
    a1p=xhat[7]    
    if plot_estimate:
        fig,((ax11,ax12,ax13),(ax21,ax22,ax23))=plt.subplots(2,3,figsize=(12,6))
        
        pos,dop_phase=forward3(x0p,v0p,ap,a1p,t)
        ax11.plot(t,pos[:,0])
        ax11.plot(t,ea,".")
        
        ax12.plot(t,pos[:,1])
        ax12.plot(t,no,".")
        
        ax13.plot(t,pos[:,2])
        ax13.plot(t,up,".")

        ax21.plot(t,n.angle(dop_phase[0,:]),color="lightblue")
        ax21.plot(t,n.angle(zpp[0,:]),".",color="darkblue")

        ax21.plot(t,n.angle(dop_phase[1,:]),color="pink")
        ax21.plot(t,n.angle(zpp[1,:]),".",color="darkred")

        ax22.plot(t,(n.linalg.norm(v0p)+ap*t + a1p*t**2.0)/1e3)
        ax22.set_xlabel("Time (s)")
        ax22.set_ylabel("Velocity (km/s)")        

        ax23.plot(t,(ap + 2.0*a1p*t)/1e3)
        ax23.set_xlabel("Time (s)")
        ax23.set_ylabel("Acceleration (km/s$^2$)")        
        
        if True:
            for i in range(N_samples):
            
                parr_err=n.random.multivariate_normal(n.zeros(n_par),Sigma_p)
                xhat_e = xhat+2*parr_err
                x0=xhat_e[0:3]
                v0=xhat_e[3:6]
                a=xhat_e[6]
                a1=xhat_e[7]                

                pos,dop_phase=forward3(x0,v0,a,a1,t)
                ax11.plot(t,pos[:,0],color="lightgray",zorder=0)
                ax12.plot(t,pos[:,1],color="lightgray",zorder=0)
                ax13.plot(t,pos[:,2],color="lightgray",zorder=0)
                
                ax21.plot(t,n.angle(dop_phase[0,:]),color="lightgray",zorder=0)
                ax21.plot(t,n.angle(dop_phase[1,:]),color="lightgray",zorder=0)

                ax22.plot(t,(n.linalg.norm(v0)+a*t+a1*t**2.0)/1e3,color="lightgray",zorder=0)

                ax23.plot(t,(a+2*a1*t)/1e3,color="lightgray",zorder=0)
        plt.tight_layout()
        plt.show()
        
    h.close()
    

    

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
#    print(v0_abs)
 #   print(v0)
  #  print(x0)
   # print(x1)
    a0=0.0
    a1=0.0
    u0 = v0/v0_abs

    if plot_initial_guess:
        pos,dop_phase,dop_phase2=forward(x0,t,0,0,v0)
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
        plt.plot(t,n.angle(dop_phase),".")
        plt.plot(t,n.angle(dop_phase2),".")        
        plt.plot(t,n.angle(zpp),".")
        plt.show()

    sig_i=n.repeat(150,len(t))
    sig_i[snr<10]=500.0
    om_i=sig_i*3.0

    sig_u=n.repeat(300.0,len(t))
    sig_u[snr<10]=600.0
    om_u=sig_i*3.0

    sig_rad=n.repeat(0.1,len(t))
    sig_rad[snr<10]=0.5
    om_rad=sig_i*3.0

    # give no weight to measurements with low coherence (they are probably not point like targets in the main lobe)
    weight=n.repeat(1.0,len(t))
    weight[mf<0.8]=0.0

    
#    sig_i=150.0
#    om_i=3*150.0
#    sig_u=300.0
 #   om_u=3*300.0
#    sig_rad=0.2
 #   om_rad=sig_rad*3.0
        
    def ss(x):
        x0=x[0:3]
        v0=x[3:6]
        a0=10**x[6]
        a1=10**x[7]
 #       a0=x[6]
  #      a1=x[7]
        p_model,dop_model,dop_model2=forward(x0,t,a0,a1,v0)
        # angles and positions have to match
        # estimate goodness propto snr
        # tbd: add outlier tolerant norm here!!!
        # log of Pearson VII should be okay
#        s=n.sum(snr*(p_model[:,0]-ea)**2.0 + snr*(p_model[:,1]-no)**2.0  + (1/10.0)*snr*(p_model[:,2]-up)**2.0
 #               + snr*1e4*n.angle(n.exp(1j*n.angle(zpp[0,:]))*n.exp(-1j*n.angle(dop_model)))**2.0
  #              + snr*1e4*n.angle(n.exp(1j*n.angle(zpp[1,:]))*n.exp(-1j*n.angle(dop_model2)))**2.0)

        
        s= n.sum( weight*2.0*om_i**2.0*(n.log( (p_model[:,0]-ea)**2.0/sig_i**2.0 + (om_i)**2.0) - 2*(om_i)**2.0*n.log(om_i**2.0))+
                  weight*2.0*om_i**2.0*(n.log((p_model[:,1]-no)**2.0/sig_i**2.0 + (om_i)**2.0) - 2*(om_i)**2.0*n.log(om_i**2.0))+
                  weight*2.0*om_u**2.0*(n.log((p_model[:,2]-up)**2.0/sig_u**2.0 + (om_u)**2.0) - 2*(om_u)**2.0*n.log(om_u**2.0))+
                  weight*2.0*om_rad**2.0*(n.log(n.angle(n.exp(1j*n.angle(zpp[0,:]))*n.exp(-1j*n.angle(dop_model)))**2.0/sig_rad**2.0 + om_rad**2.0) - 2*om_rad**2.0*n.log(om_rad**2.0)) +
                  weight*2.0*om_rad**2.0*(n.log(n.angle(n.exp(1j*n.angle(zpp[1,:]))*n.exp(-1j*n.angle(dop_model2)))**2.0/sig_rad**2.0 + om_rad**2.0) - 2*om_rad**2.0*n.log(om_rad**2.0))
                 )
#            + snr*1e4*n.angle(n.exp(1j*n.angle(zpp[1,:]))*n.exp(-1j*n.angle(dop_model2)))**2.0)            
        
#        2*
        #2.0*

        
        
#        print(s)
 #       print(x)
        return(s)

    xhat=so.fmin(ss,[x0[0],x0[1],x0[2],v0[0],v0[1],v0[2],2.5,1])
    xhat=so.fmin(ss,xhat)
    xhat=so.fmin(ss,xhat)

    xhat_ml = n.copy(xhat)
    x0=xhat[0:3] 
    v0=xhat[3:6]
    a0=10**xhat[6]
    a1=10**xhat[7]
#    a0=xhat[6]
 #   a1=xhat[7]


    # todo, estimate linearized error estimates
    # maximum likelihood forward model
    pos,dop_phase,dop_phase2=forward(x0,t,a0,a1,v0)
    ea_var=n.var(pos[:,0]-ea)
    orig_ea_var=ea_var
    # make sure that position variance is not underestimated
    if n.sqrt(ea_var) < min_pos_std:
        ea_var = min_pos_std**2.0
        
    no_var=n.var(pos[:,1]-no)
    orig_no_var=no_var
    if n.sqrt(no_var) < min_pos_std:
        no_var = min_pos_std**2.0
    
    up_var=n.var(pos[:,2]-up)
    orig_up_var=up_var
    if n.sqrt(up_var) < min_pos_std:
        up_var = min_pos_std**2.0


    angle1_var=n.mean(n.angle(n.exp(1j*n.angle(zpp[0,:]))*n.exp(-1j*n.angle(dop_phase)))**2.0)
    angle2_var=n.mean(n.angle(n.exp(1j*n.angle(zpp[1,:]))*n.exp(-1j*n.angle(dop_phase2)))**2.0)
        
#    angle1_var=n.var(n.angle(n.exp(1j*n.angle(zpp[0,:]))*n.exp(-1j*n.angle(dop_phase))))
 #   angle2_var=n.var(n.angle(n.exp(1j*n.angle(zpp[1,:]))*n.exp(-1j*n.angle(dop_phase2))))

    if "expfit_dop_phase0_std" in h.keys():
        del h["expfit_dop_phase0_std"]
    h["expfit_dop_phase0_std"]=n.sqrt(angle1_var)
    
    if "expfit_dop_phase1_std" in h.keys():
        del h["expfit_dop_phase1_std"]
    h["expfit_dop_phase1_std"]=n.sqrt(angle2_var)
    
 #   print(n.std(angle1_var))
#    print(n.std(angle2_var))
    
    n_meas = len(t)*5
    n_t=len(t)
    n_par = len(xhat)
    
    J = n.zeros([n_meas,n_par])
    dxs=[1.0,1.0,1.0,1.0,1.0,1.0,0.01,0.01]
    for i in range(n_par):
        xhat_d=n.copy(xhat)
        dx=dxs[i]
        xhat_d[i]=xhat_d[i]+dx
        x0=xhat_d[0:3]
        v0=xhat_d[3:6]
        if i==6:
            a0=10**xhat[6]+dx
        if i==7:
            a1=10**xhat[7]+dx
#        a0=xhat_d[6]
 #       a1=xhat_d[7]
        
        pos_d,dop_phase_d,dop_phase2_d=forward(x0,t,a0,a1,v0)
        J[0:n_t,i]= ((pos_d[:,0]-pos[:,0])/dx)/n.sqrt(ea_var)
        J[n_t:(2*n_t),i]=((pos_d[:,1]-pos[:,1])/dx)/n.sqrt(no_var)
        J[(2*n_t):(3*n_t),i]=((pos_d[:,2]-pos[:,2])/dx)/n.sqrt(up_var)
        J[(3*n_t):(4*n_t),i]=(n.angle(n.exp(1j*n.angle(dop_phase_d))*n.exp(-1j*n.angle(dop_phase)))/dx)/n.sqrt(angle1_var)
        J[(4*n_t):(5*n_t),i]=(n.angle(n.exp(1j*n.angle(dop_phase2_d))*n.exp(-1j*n.angle(dop_phase2)))/dx)/n.sqrt(angle2_var)

    Sigma_p=n.linalg.inv(n.dot(n.transpose(J),J))
    #print(Sigma_p)

    err_std=n.sqrt(n.diag(Sigma_p))
    
#    print("xhat")    
 #   print(xhat)
    print("vel %1.2f +/- %1.2f km/s std_phi %1.2f std_phi2 %1.2f"%( (n.linalg.norm(xhat[3:6]) - 10**xhat[6])/1e3, n.linalg.norm(err_std[3:6]*2)/1e3, n.sqrt(angle1_var), n.sqrt(angle2_var)))
#    print("error std")    
 #   print(err_std)

    if "expfit_doppler_phase0_std" in h.keys():
        del h["expfit_doppler_phase0_std"]
    h["expfit_doppler_phase0_std"]=n.sqrt(angle1_var)

    if "expfit_doppler_phase1_std" in h.keys():
        del h["expfit_doppler_phase1_std"]
    h["expfit_doppler_phase1_std"]=n.sqrt(angle2_var)    
    
#    if n.max(err_std[3:6]) > 2e3:
 #       print("too large standard deviation. not saving")
#        return
    
    x0p=xhat_ml[0:3]
    v0p=xhat_ml[3:6]
    a0p=10**xhat_ml[6]
    a1p=10**xhat_ml[7]
 #   a0p=xhat[6]
#    a1p=xhat[7]
    
    if plot_estimate:
        fig,((ax11,ax12,ax13),(ax21,ax22,ax23),(ax31,ax32,ax33))=plt.subplots(3,3,figsize=(12,9))
        
        pos,dop_phase,dop_phase2=forward(x0p,t,a0p,a1p,v0p)
        ax11.plot(t,pos[:,0]/1e3)
        ax11.plot(t,ea/1e3,".")
        ax11.plot(t[bad_coh_idx],ea[bad_coh_idx]/1e3,".",color="red")        
        ax11.set_title("$\\sigma = %1.2f$ (km)"%(n.sqrt(orig_ea_var)/1e3))
        ax11.set_ylim([n.min(ea)/1e3-2,n.max(ea)/1e3+2])
        ax11.set_xlabel("Time (s)")
        ax11.set_ylabel("East (km)")
        
        ax12.plot(t,pos[:,1]/1e3)
        ax12.set_title("$\\sigma = %1.2f$ (km)"%(n.sqrt(orig_no_var)/1e3))
        ax12.set_ylim([n.min(no)/1e3-2,n.max(no)/1e3+2])        
        ax12.plot(t,no/1e3,".")
        ax12.plot(t[bad_coh_idx],no[bad_coh_idx]/1e3,".",color="red")        
        ax12.set_xlabel("Time (s)")
        ax12.set_ylabel("North (km)")
        
        ax13.plot(t,pos[:,2]/1e3)
        ax13.set_title("$\\sigma = %1.2f$ (km)"%(n.sqrt(orig_up_var)/1e3))
        ax13.set_ylim([n.min(up)/1e3-2,n.max(up)/1e3+2])                
        ax13.plot(t,up/1e3,".")
        ax13.plot(t[bad_coh_idx],up[bad_coh_idx]/1e3,".",color="red")        
        ax13.set_xlabel("Time (s)")
        ax13.set_ylabel("Up (km)")
        

        ax21.plot(t,n.angle(dop_phase),color="blue")
        ax21.plot(t,n.angle(zpp[0,:]),".",color="darkblue")
        ax21.set_title("$\\sigma_0 = %1.2f$ (rad) $\\sigma_1 = %1.2f$ (rad)"%(n.sqrt(angle1_var),n.sqrt(angle2_var)))
        
        ax21.set_xlabel("Time (s)")
        ax21.set_ylabel("Doppler phase (rad)")
        

        ax21.plot(t,n.angle(dop_phase2),color="red")
        ax21.plot(t,n.angle(zpp[1,:]),".",color="darkred")
        
        v0_abs=n.linalg.norm(v0p)
        v_model=(v0_abs-a0p*n.exp(a1p*t))/1e3
        ax22.plot(t,v_model)

        ax22.set_ylim([n.min(v_model)-2,n.max(v_model)+2])
        
        ax22.set_xlabel("Time (s)")
        ax22.set_ylabel("Velocity (km/s)")
        ax22.set_title("$|\\vec{v}(0)|=%1.2f \\pm %1.2f$ km/s"%( (n.linalg.norm(xhat[3:6]) - a0p)/1e3, (n.linalg.norm(err_std[3:6]*2) + 2*err_std[6])/1e3))


        if "expfit_pos" in h.keys():
            del h["expfit_pos"]
        h["expfit_pos"]=pos

        if "expfit_t" in h.keys():
            del h["expfit_t"]
        h["expfit_t"]=t+t0+tshift

        if "expfit_vel" in h.keys():
            del h["expfit_vel"]
        h["expfit_vel"]=(n.linalg.norm(xhat[3:6]) - a0p)/1e3

        if "expfit_vel_std" in h.keys():
            del h["expfit_vel_std"]
        h["expfit_vel_std"]=(n.linalg.norm(err_std[3:6]*2) + 2*err_std[6])/1e3
        
#    print("vel %1.2f +/- %1.2f km/s std_phi %1.2f std_phi2 %1.2f"%( (n.linalg.norm(xhat[3:6]) - 10**xhat[6])/1e3, n.linalg.norm(err_std[3:6]*2)/1e3, n.sqrt(angle1_var), n.sqrt(angle2_var)))        

        a_model=-a1p*a0p*n.exp(a1p*t)/1e3
        ax23.plot(t,a_model)

        ax23.set_ylim([n.min(a_model)-2,n.max(a_model)+2])
        ax23.set_xlabel("Time (s)")
        ax23.set_title("$|\\vec{a}(0)|=%1.2f \\pm %1.2f$ (km/s$^2$)"%(a1p*a0p/1e3,2*err_std[6]*2*err_std[7]/1e3))

        if "expfit_acc" in h.keys():
            del h["expfit_acc"]
        h["expfit_acc"]=a1p*a0p/1e3
        
        if "expfit_acc_std" in h.keys():
            del h["expfit_acc_std"]
        h["expfit_acc_std"]=2*err_std[6]*2*err_std[7]/1e3
        
        ax23.set_ylabel("Acceleration (km/s$^2$)")
        

        xhat_orig=n.copy(xhat)
        if True:#err_std[7] < 0.1 and xhat[7]<4:
            for i in range(N_samples):
            
                parr_err=n.random.multivariate_normal(n.zeros(n_par),Sigma_p)
                xhat_e = n.copy(xhat_orig)+parr_err
                x0=xhat_e[0:3]
                v0=xhat_e[3:6]
                a0=(10**xhat_orig[6])#+parr_err[6]
                a1=(10**xhat_orig[7])#+parr_err[7]
 #               a0=xhat_e[6]
  #              a1=xhat_e[7]
                pos,dop_phase,dop_phase2=forward(x0,t,a0,a1,v0)            
                ax11.plot(t,pos[:,0]/1e3,color="lightgray",zorder=0)
                ax12.plot(t,pos[:,1]/1e3,color="lightgray",zorder=0)
                ax13.plot(t,pos[:,2]/1e3,color="lightgray",zorder=0)
                
                ax21.plot(t,n.angle(dop_phase),color="lightgray",zorder=0)
                ax21.plot(t,n.angle(dop_phase2),color="lightgray",zorder=0)
                
                v0_abs=n.linalg.norm(v0)
                ax22.plot(t,(v0_abs-a0*n.exp(a1*t))/1e3,color="lightgray",zorder=0)
                ax23.plot(t,-a1*a0*n.exp(a1*t)/1e3,color="lightgray",zorder=0)


        if True:
#            fig,((ax,ax1,ax1r),(ax2,ax3,ax2r))=plt.subplots(2,3,figsize=(12,6))
            #for ci in range(len(confs)):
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

            if "expfit_rcs" in h.keys():
                del h["expfit_rcs"]
            h["expfit_rcs"]=max_rcs_est
            
            ax33.set_title("RCS=%1.2f (dBsm)"%(10.0*n.log10(max_rcs_est)))
            ax332 = ax33.twinx()
            ax332.plot(t,10.0*n.log10(snr),".",color="lightblue")
            ax332.set_ylabel("SNR (dB)")
        # save results
        if "expfit_xhat" in h.keys():
            del h["expfit_xhat"]
        h["expfit_xhat"]=xhat

        if "expfit_Sigma_p" in h.keys():
            del h["expfit_Sigma_p"]
        h["expfit_Sigma_p"]=Sigma_p
        
        if "expfit_err_std" in h.keys():
            del h["expfit_err_std"]
        h["expfit_err_std"]=err_std


                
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
        
