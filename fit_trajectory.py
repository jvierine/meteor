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

def initial_guess(ea,no,up,t,snr,plot=False):
    # three iterations with outlier removal
    nmeas=len(ea)
    A0=n.zeros([nmeas,2])
    tnorm=t-n.min(t)
    A0[:,0]=1.0
    A0[:,1]=tnorm
#    A0[:,2]=0.5*tnorm**2.0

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
 #   a0_guess=n.sqrt(xhat_ea[2]**2.0+xhat_no[2]**2.0+xhat_up[2]**2.0)

#    a0=n.array([xhat_ea[2],xhat_no[2],xhat_up[2]])
 #   v0=n.array([xhat_ea[1],xhat_no[1],xhat_up[1]])
  #  angle=n.arccos(n.dot(a0,v0)/(n.sqrt(n.dot(a0,a0))*n.sqrt(n.dot(v0,v0))))

   # updot=n.dot(a0,n.array([0,0,1]))/n.sqrt(n.dot(a0,a0))
#    vdot=n.dot(a0,v0)/n.sqrt(n.dot(v0,v0))/n.sqrt(n.dot(a0,a0))
 #   print("up %1.2f v_par %1.2f"%(updot,vdot))
        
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
        plt.title("%1.2f angle %1.2f (deg)"%(n.std(n.dot(A0,xhat_up)-up),180.0*angle/n.pi))
        plt.show()
    
    return(x0_guess, v0_guess)#, a0_guess, updot, vdot)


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

    pos[:,0]=p[0] + u[0]*(v0*t - a0*(n.exp(a1*t)))
    pos[:,1]=p[1] + u[1]*(v0*t - a0*(n.exp(a1*t)))
    pos[:,2]=p[2] + u[2]*(v0*t - a0*(n.exp(a1*t)))

    pos_tau[:,0]=p[0] + u[0]*(v0*(t+tau) - a0*(n.exp(a1*(t+tau))))
    pos_tau[:,1]=p[1] + u[1]*(v0*(t+tau) - a0*(n.exp(a1*(t+tau))))
    pos_tau[:,2]=p[2] + u[2]*(v0*(t+tau) - a0*(n.exp(a1*(t+tau))))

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
        vel[:,0]=u[0]*(v0 - a0*a1*n.exp(a1*t))
        vel[:,1]=u[1]*(v0 - a0*a1*n.exp(a1*t))
        vel[:,2]=u[2]*(v0 - a0*a1*n.exp(a1*t))
        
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

    # p(t) = p_0 + u*[v0*t - a0*e^{a1*t}]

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
        
        acc[:,0]=u[0]*a
        acc[:,1]=u[1]*a
        acc[:,2]=u[2]*a

    return({"pos":pos,"zpp":zpp,"vel":vel,"acc":acc})


def forward2(x,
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
    a2 = x[7]
    a3 = x[8]        
    
    v0=n.linalg.norm(v)
    # unit vector
    u=v/v0

    # all positions
    pos=n.zeros([len(t),3])
    pos_tau=n.zeros([len(t),3])

    # set initial position as 

    pos[:,0]=p[0] + u[0]*(v0*t + 0.5*a*t**2.0 + (1/6.0)*a2*t**3.0 + (1/24)*a3*t**4.0)
    pos[:,1]=p[1] + u[1]*(v0*t + 0.5*a*t**2.0 + (1/6.0)*a2*t**3.0 + (1/24)*a3*t**4.0)
    pos[:,2]=p[2] + u[2]*(v0*t + 0.5*a*t**2.0 + (1/6.0)*a2*t**3.0 + (1/24)*a3*t**4.0)

    pos_tau[:,0]=p[0] + u[0]*(v0*(t+tau) + 0.5*a*(t+tau)**2.0 + (1/6.0)*a2*(t+tau)**3.0 + (1/24)*a3*(t+tau)**4.0)
    pos_tau[:,1]=p[1] + u[1]*(v0*(t+tau) + 0.5*a*(t+tau)**2.0 + (1/6.0)*a2*(t+tau)**3.0 + (1/24)*a3*(t+tau)**4.0)
    pos_tau[:,2]=p[2] + u[2]*(v0*(t+tau) + 0.5*a*(t+tau)**2.0 + (1/6.0)*a2*(t+tau)**3.0 + (1/24)*a3*(t+tau)**4.0)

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
        vel[:,0]=u[0]*(v0+a*t + 0.5*a2*t**2 + (1/6.0)*a3*t**3.0)
        vel[:,1]=u[1]*(v0+a*t + 0.5*a2*t**2 + (1/6.0)*a3*t**3.0)
        vel[:,2]=u[2]*(v0+a*t + 0.5*a2*t**2 + (1/6.0)*a3*t**3.0)
        
        acc[:,0]=u[0]*(a + a2*t + (1/2)*a3*t**2.0)
        acc[:,1]=u[1]*(a + a2*t + (1/2)*a3*t**2.0)
        acc[:,2]=u[2]*(a + a2*t + (1/2)*a3*t**2.0)

    return({"pos":pos,"zpp":zpp,"vel":vel,"acc":acc})


def fit_simple_model(ea,no,up,t,zpp,mf,snr,incoh_dec=4):


    x0,v0=initial_guess(ea,no,up,t,snr)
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

    done=False
    forward_model=None

    # once snr is above a certain threshold, it doesn't give any better position
    snr_weight=n.copy(snr)
    snr_weight[snr>50]=50.0
    
    def ss(x):
        fr=forward0(x, t)
        p_model=fr["pos"]
        zpp_model=fr["zpp"]

        s=n.sum(w2*weight*snr_weight*(1/sig_i**2.0)*(p_model[:,0]-ea)**2.0 +
                w2*weight*snr_weight*(1/sig_i**2.0)*(p_model[:,1]-no)**2.0  +
                w2*weight*snr_weight*(1/sig_u**2.0)*(p_model[:,2]-up)**2.0)
        for dpi in range(len(mc.doppler_pairs)):
            s+=n.sum( w2*weight*snr_weight*(1/sig_rad**2.0)*n.angle(n.exp(1j*n.angle(zpp[dpi,:]))*n.exp(-1j*n.angle(zpp_model[dpi,:])))**2.0 )
        return(s)

    # initial guess for 0 order model
    xhat_initial=n.zeros(6)
    xhat_initial[0:3]=x0
    xhat_initial[3:6]=v0
    
    xhat=so.fmin(ss,xhat_initial,disp=False)
    s0=ss(xhat)
    rstd=[1e3,1e3,1e3,2e3,2e3,2e3]
    for i in range(3):
        xhat_e=n.random.randn(6)*rstd
        xhat1=so.fmin(ss,xhat+xhat_e,disp=False)
        s1=ss(xhat)
        if s1<s0:
            xhat=xhat1
            s0=s1
    
    fr=forward0(xhat,t,calc_vel=True)
    p_model=fr["pos"]
    zpp_model=fr["zpp"]
    vel_model=fr["vel"]
    acc_model=fr["acc"]

    res0=(p_model[:,0]-ea)
    res1=(p_model[:,1]-no)
    res2=(p_model[:,2]-up)
    res3=n.angle(n.exp(1j*n.angle(zpp[0,:]))*n.exp(-1j*n.angle(zpp_model[0,:])))

    std_pos=n.sqrt(n.mean((n.abs(n.concatenate([res0,res1,res2]))**2.0)))
    std_ang=n.sqrt(n.mean(n.abs(res3)**2.0))
    
    outlier_idx=n.where( (n.abs(res0) > 3*std_pos) |
                         (n.abs(res1) > 3*std_pos) |
                         (n.abs(res2) > 3*std_pos))[0]


    weight[outlier_idx]=0.0
    done=True
    xhat=so.fmin(ss,xhat,disp=False)
    
    fr=forward0(xhat,t,calc_vel=True)
    p_model=fr["pos"]
    zpp_model=fr["zpp"]
    vel_model=fr["vel"]
    acc_model=fr["acc"]


    # todo calculate linearized error covariance matrix
    # recall incoherent decimation creates correlations in measurements, which should be
    # taken into account when scaling error standard deviations!
    #
    n_t=len(t)
    n_meas=n_t*3 + n_t*zpp_model.shape[0]
    n_par=6
    J=n.zeros([n_meas,n_par])
    dx=100.0
    for i in range(n_par):
        xhat_dx=n.copy(xhat)
        xhat_dx[i]=xhat_dx[i]+dx
        fr_dx=forward0(xhat_dx,t)
        J[0:n_t,i]=((fr_dx["pos"][:,0]-fr["pos"][:,0])/dx)/(std_pos*n.sqrt(incoh_dec))
        J[n_t:(2*n_t),i]=((fr_dx["pos"][:,1]-fr["pos"][:,1])/dx)/(std_pos*n.sqrt(incoh_dec))
        J[(2*n_t):(3*n_t),i]=((fr_dx["pos"][:,2]-fr["pos"][:,2])/dx)/(std_pos*n.sqrt(incoh_dec))
        for j in range(zpp_model.shape[0]):
            J[((3+j)*n_t):((3+j+1)*n_t),i]=(n.angle(n.exp(1j*n.angle(fr_dx["zpp"][j,:]))*n.exp(-1j*n.angle(fr["zpp"][j,:])))/dx)/(std_ang*n.sqrt(incoh_dec))


    JtJ=n.dot(n.transpose(J),J)
    cn=n.linalg.cond(JtJ)
    print("Condition number %d"%(cn))
            
    Sigma_p=n.linalg.inv(JtJ)
    fit_std=n.sqrt(n.diag(Sigma_p))

    if False:
        plt.pcolormesh(J)
        plt.colorbar()
        plt.show()
        plt.pcolormesh(Sigma_p)
        plt.colorbar()
        plt.show()
            
    return({"pos_model":p_model,
            "zpp_model":zpp_model,
            "vel_model":vel_model,
            "acc_model":acc_model,
            "outlier_idx":outlier_idx,
            "std_pos":std_pos,
            "std_ang":std_ang,
            "fit_type":"vel",
            "xhat":xhat,
            "cn":cn,
            "Sigma_p":Sigma_p,
            "fit_std":fit_std
            })


def fit_acc_model(ea,no,up,t,zpp,mf,snr,incoh_dec=8):

    x0,v0=initial_guess(ea,no,up,t,snr)
    v0_abs=n.linalg.norm(v0)
    a0=-1e3


    # better initial guess!
    # use e.g., all measurements

    # give no weight to measurements with low coherence (they are probably not point like targets in the main lobe)
    weight=n.repeat(1.0,len(t))
    weight[mf<0.8]=0.0

    # turn on and off durign fitting
    w2=n.repeat(1.0,len(t))
    w2[:]=1.0

    sig_i=150.0
    sig_u=mc.sigma_u
    sig_rad=0.2    

    forward_model=None
    
    # once snr is above a certain threshold, it doesn't give any better position
    snr_weight=n.copy(snr)
    snr_weight[snr>50]=50.0
    
    def ss(x):
        fr=forward1(x, t)
        p_model=fr["pos"]
        zpp_model=fr["zpp"]        

        s=n.sum(w2*weight*snr_weight*(1/sig_i**2.0)*(p_model[:,0]-ea)**2.0 +
                w2*weight*snr_weight*(1/sig_i**2.0)*(p_model[:,1]-no)**2.0  +
                w2*weight*snr_weight*(1/sig_u**2.0)*(p_model[:,2]-up)**2.0)
        for dpi in range(len(mc.doppler_pairs)):
            s+=n.sum( w2*weight*snr_weight*(1/sig_rad**2.0)*n.angle(n.exp(1j*n.angle(zpp[dpi,:]))*n.exp(-1j*n.angle(zpp_model[dpi,:])))**2.0 )
        return(s)

    
    
    # initial guess for 0 order model
    xhat_initial=n.zeros(7)
    xhat_initial[0:3]=x0
    xhat_initial[3:6]=v0
    xhat_initial[6]=a0
    
    xhat=so.fmin(ss,xhat_initial,disp=False)
    s0=ss(xhat)
    rstd=[1e3,1e3,1e3,2e3,2e3,2e3,1e3]
    for i in range(3):
        xhat_e=n.random.randn(7)*rstd
        xhat1=so.fmin(ss,xhat+xhat_e,disp=False)
        s1=ss(xhat)
        if s1<s0:
            xhat=xhat1
            s0=s1
    
    fr=forward1(xhat,t,calc_vel=True)
    p_model=fr["pos"]
    zpp_model=fr["zpp"]
    vel_model=fr["vel"]
    acc_model=fr["acc"]

    res0=(p_model[:,0]-ea)
    res1=(p_model[:,1]-no)
    res2=(p_model[:,2]-up)
    res3=n.angle(n.exp(1j*n.angle(zpp[0,:]))*n.exp(-1j*n.angle(zpp_model[0,:])))

    std_pos=n.sqrt(n.mean((n.abs(n.concatenate([res0,res1,res2]))**2.0)))
    std_ang=n.sqrt(n.mean(n.abs(res3)**2.0))
    
    outlier_idx=n.where( (n.abs(res0) > 3*std_pos) |
                         (n.abs(res1) > 3*std_pos) |
                         (n.abs(res2) > 3*std_pos))[0]

    weight[outlier_idx]=0.0
    xhat=so.fmin(ss,xhat,disp=False)
    
    fr=forward1(xhat,t,calc_vel=True)
    p_model=fr["pos"]
    zpp_model=fr["zpp"]
    vel_model=fr["vel"]
    acc_model=fr["acc"]

    # todo calculate linearized error covariance matrix
    # recall incoherent decimation creates correlations in measurements, which should be
    # taken into account when scaling error standard deviations!
    #
    n_t=len(t)
    n_meas=n_t*3 + n_t*zpp_model.shape[0]
    n_par=7
    J=n.zeros([n_meas,n_par])
    dx=100.0
    for i in range(n_par):
        xhat_dx=n.copy(xhat)
        xhat_dx[i]=xhat_dx[i]+dx
        fr_dx=forward1(xhat_dx,t)
        J[0:n_t,i]=((fr_dx["pos"][:,0]-fr["pos"][:,0])/dx)/(std_pos*n.sqrt(incoh_dec))
        J[n_t:(2*n_t),i]=((fr_dx["pos"][:,1]-fr["pos"][:,1])/dx)/(std_pos*n.sqrt(incoh_dec))
        J[(2*n_t):(3*n_t),i]=((fr_dx["pos"][:,2]-fr["pos"][:,2])/dx)/(std_pos*n.sqrt(incoh_dec))
        for j in range(zpp_model.shape[0]):
            J[((3+j)*n_t):((3+j+1)*n_t),i]=(n.angle(n.exp(1j*n.angle(fr_dx["zpp"][j,:]))*n.exp(-1j*n.angle(fr["zpp"][j,:])))/dx)/(std_ang*n.sqrt(incoh_dec))


    JtJ=n.dot(n.transpose(J),J)
    cn=n.linalg.cond(JtJ)
    print("Condition number %d"%(cn))
            
    Sigma_p=n.linalg.inv(JtJ)
    fit_std=n.sqrt(n.diag(Sigma_p))
   # print(fit_std)
  #  plt.pcolormesh(Sigma_p)
 #   plt.colorbar()
#    plt.show()
    
    return({"pos_model":p_model,
            "zpp_model":zpp_model,
            "vel_model":vel_model,
            "acc_model":acc_model,
            "outlier_idx":outlier_idx,
            "std_pos":std_pos,
            "std_ang":std_ang,
            "fit_type":"acc",
            "xhat":xhat,
            "cn":cn,
            "Sigma_p":Sigma_p,
            "fit_std":fit_std
            })


def fit_acc2_model(ea,no,up,t,zpp,mf,snr,incoh_dec=8):
    # linearly changing acceleration

    x0 = n.array([ea[0],no[0],up[0]])
    x1 = n.array([ea[-1],no[-1],up[-1]])
    dt = t[-1]-t[0]
    v0=(x1-x0)/dt
    v0_abs=n.linalg.norm(v0)
    a0=-1e3
    a1=-1e3
    a2=-1e3    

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
        fr=forward2(x, t)
        p_model=fr["pos"]
        zpp_model=fr["zpp"]        

        s=n.sum(w2*weight*snr*(1/sig_i**2.0)*(p_model[:,0]-ea)**2.0 +
                w2*weight*snr*(1/sig_i**2.0)*(p_model[:,1]-no)**2.0  +
                w2*weight*snr*(1/sig_u**2.0)*(p_model[:,2]-up)**2.0)
        for dpi in range(len(mc.doppler_pairs)):
            s+=n.sum( w2*weight*snr*(1/sig_rad**2.0)*n.angle(n.exp(1j*n.angle(zpp[dpi,:]))*n.exp(-1j*n.angle(zpp_model[dpi,:])))**2.0 )
        return(s)

    # initial guess for 0 order model
    xhat_initial=n.zeros(9)
    xhat_initial[0:3]=x0
    xhat_initial[3:6]=v0
    xhat_initial[6]=a0
    xhat_initial[7]=a1
    xhat_initial[8]=a2    
    
#    xhat=so.fmin(ss,xhat_initial,disp=False)
    res=so.minimize(ss,xhat_initial,bounds=[(-30e3,30e3),(-30e3,30e3),(50e3,150e3),(-300e3,300e3),(-300e3,300e3),(-300e3,300e3),(-100e3,0),(-100e3,0),(-100e3,0)],method="Nelder-Mead")
    xhat=res.x
    s0=ss(xhat)
    rstd=[1e3,1e3,1e3,2e3,2e3,2e3,1e3,1e3,1e3]
    for i in range(3):
        xhat_e=n.random.randn(9)*rstd
        res1=so.minimize(ss,xhat+xhat_e,bounds=[(-30e3,30e3),(-30e3,30e3),(50e3,150e3),(-300e3,300e3),(-300e3,300e3),(-300e3,300e3),(-100e3,0),(-100e3,0),(-100e3,0)],method="Nelder-Mead")        
#        res1=so.minimize(ss,xhat+xhat_e)
        xhat1=res1.x#=so.minimize(ss,xhat+xhat_e)        
        s1=ss(xhat)
        if s1<s0:
            xhat=xhat1
            s0=s1
    
    fr=forward2(xhat,t,calc_vel=True)
    p_model=fr["pos"]
    zpp_model=fr["zpp"]
    vel_model=fr["vel"]
    acc_model=fr["acc"]

    res0=(p_model[:,0]-ea)
    res1=(p_model[:,1]-no)
    res2=(p_model[:,2]-up)
    res3=n.angle(n.exp(1j*n.angle(zpp[0,:]))*n.exp(-1j*n.angle(zpp_model[0,:])))

    std_pos=n.sqrt(n.mean((n.abs(n.concatenate([res0,res1,res2]))**2.0)))
    std_ang=n.sqrt(n.mean(n.abs(res3)**2.0))
    
    outlier_idx=n.where( (n.abs(res0) > 3*std_pos) |
                         (n.abs(res1) > 3*std_pos) |
                         (n.abs(res2) > 3*std_pos))[0]

    weight[outlier_idx]=0.0
    res=so.minimize(ss,xhat,bounds=[(-30e3,30e3),(-30e3,30e3),(50e3,150e3),(-300e3,300e3),(-300e3,300e3),(-300e3,300e3),(-100e3,0),(-100e3,0),(-100e3,0)],method="Nelder-Mead")
    xhat=res.x
#    xhat=so.fmin(ss,xhat,disp=False)
    
    fr=forward2(xhat,t,calc_vel=True)
    p_model=fr["pos"]
    zpp_model=fr["zpp"]
    vel_model=fr["vel"]
    acc_model=fr["acc"]

    # todo calculate linearized error covariance matrix
    # recall incoherent decimation creates correlations in measurements, which should be
    # taken into account when scaling error standard deviations!
    #
    n_t=len(t)
    n_meas=n_t*3 + n_t*zpp_model.shape[0]
    n_par=9
    J=n.zeros([n_meas,n_par])
    dx=100.0
    for i in range(n_par):
        xhat_dx=n.copy(xhat)
        xhat_dx[i]=xhat_dx[i]+dx
        fr_dx=forward2(xhat_dx,t)
        J[0:n_t,i]=((fr_dx["pos"][:,0]-fr["pos"][:,0])/dx)/(std_pos*n.sqrt(incoh_dec))
        J[n_t:(2*n_t),i]=((fr_dx["pos"][:,1]-fr["pos"][:,1])/dx)/(std_pos*n.sqrt(incoh_dec))
        J[(2*n_t):(3*n_t),i]=((fr_dx["pos"][:,2]-fr["pos"][:,2])/dx)/(std_pos*n.sqrt(incoh_dec))
        for j in range(zpp_model.shape[0]):
            J[((3+j)*n_t):((3+j+1)*n_t),i]=(n.angle(n.exp(1j*n.angle(fr_dx["zpp"][j,:]))*n.exp(-1j*n.angle(fr["zpp"][j,:])))/dx)/(std_ang*n.sqrt(incoh_dec))

    Sigma_p=n.linalg.inv(n.dot(n.transpose(J),J))
    fit_std=n.sqrt(n.diag(Sigma_p))
   # print(fit_std)
  #  plt.pcolormesh(Sigma_p)
 #   plt.colorbar()
#    plt.show()
    
    return({"pos_model":p_model,
            "zpp_model":zpp_model,
            "vel_model":vel_model,
            "acc_model":acc_model,
            "outlier_idx":outlier_idx,
            "std_pos":std_pos,
            "std_ang":std_ang,
            "fit_type":"acc2",
            "xhat":xhat,
            "Sigma_p":Sigma_p,
            "fit_std":fit_std
            })


def fit_exp_model(ea,no,up,t,zpp,mf,snr,incoh_dec=4):

    x0,v0=initial_guess(ea,no,up,t,snr)
    v0_abs=n.linalg.norm(v0)
    
    a0=0.5
    a1=0.5    

    # give no weight to measurements with low coherence (they are probably not point like targets in the main lobe)
    weight=n.repeat(1.0,len(t))
    weight[mf<0.8]=0.0

    # turn on and off durign fitting
    w2=n.repeat(1.0,len(t))
    w2[:]=1.0

    sig_i=150.0
    sig_u=150.0/2.0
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
    
    xhat=so.fmin(ss,xhat_initial,disp=False)
    s0=ss(xhat)
    rstd=[1e3,1e3,1e3,2e3,2e3,2e3,0.1,0.1]
    for i in range(3):
        xhat_e=n.random.randn(8)*rstd
        xhat1=so.fmin(ss,xhat+xhat_e,disp=False)
        s1=ss(xhat)
        if s1<s0:
            xhat=xhat1
            s0=s1
    
    fr=forward(xhat,t,calc_vel=True)
    p_model=fr["pos"]
    zpp_model=fr["zpp"]
    vel_model=fr["vel"]
    acc_model=fr["acc"]

    res0=(p_model[:,0]-ea)
    res1=(p_model[:,1]-no)
    res2=(p_model[:,2]-up)
    res3=n.angle(n.exp(1j*n.angle(zpp[0,:]))*n.exp(-1j*n.angle(zpp_model[0,:])))

    std_pos=n.std((n.concatenate([res0,res1,res2])))
    std_ang=n.std(res3)
    
    outlier_idx=n.where( (n.abs(res0) > 3*std_pos) |
                         (n.abs(res1) > 3*std_pos) |
                         (n.abs(res2) > 3*std_pos) )[0]

    weight[outlier_idx]=0.0
    xhat=so.fmin(ss,xhat,disp=False)
    
    fr=forward(xhat,t,calc_vel=True)
    p_model=fr["pos"]
    zpp_model=fr["zpp"]
    vel_model=fr["vel"]
    acc_model=fr["acc"]

    n_t=len(t)
    n_meas=n_t*3 + n_t*zpp_model.shape[0]
    n_par=8
    J=n.zeros([n_meas,n_par])
    dx=[100.0,100.0,100.0,100.0,100.0,100.0,0.1,0.1]
    for i in range(n_par):
        xhat_dx=n.copy(xhat)
        xhat_dx[i]=xhat_dx[i]+dx[i]
        fr_dx=forward(xhat_dx,t)
        J[0:n_t,i]=((fr_dx["pos"][:,0]-fr["pos"][:,0])/dx[i])/(std_pos*n.sqrt(incoh_dec))
        J[n_t:(2*n_t),i]=((fr_dx["pos"][:,1]-fr["pos"][:,1])/dx[i])/(std_pos*n.sqrt(incoh_dec))
        J[(2*n_t):(3*n_t),i]=((fr_dx["pos"][:,2]-fr["pos"][:,2])/dx[i])/(std_pos*n.sqrt(incoh_dec))
        for j in range(zpp_model.shape[0]):
            J[((3+j)*n_t):((3+j+1)*n_t),i]=(n.angle(n.exp(1j*n.angle(fr_dx["zpp"][j,:]))*n.exp(-1j*n.angle(fr["zpp"][j,:])))/dx[i])/(std_ang*n.sqrt(incoh_dec))


    JtJ=n.dot(n.transpose(J),J)
    cn=n.linalg.cond(JtJ)
    print("Condition number %d"%(cn))

            
    Sigma_p=n.linalg.inv(JtJ)
    fit_std=n.sqrt(n.diag(Sigma_p))
    

    return({"pos_model":p_model,
            "zpp_model":zpp_model,
            "vel_model":vel_model,
            "acc_model":acc_model,
            "outlier_idx":outlier_idx,
            "xhat":xhat,
            "std_pos":std_pos,
            "std_ang":std_ang,
            "fit_type":"exp",
            "cn":cn,
            "Sigma_p":Sigma_p,
            "fit_std":fit_std            
            })
    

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

    if "poly1_xhat" in h.keys() and not mc.opts.reanalyze:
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

    duration = n.max(t)-n.min(t)

    # how many positions have a bad coherence
    bad_fraction=n.sum(mf<0.8)/len(mf)
    bad_coh_idx=n.where( mf < 0.8)[0]
    
    if (len(gidx) < 5) or (bad_fraction > 0.5):
        print("too short or too many bad coherences. ignoring measurement")
        return

    fitres=fit_simple_model(ea,no,up,t,zpp,mf,snr)
    
    if "poly1_xhat" in h.keys():
        del(h["poly1_xhat"])
    h["poly1_xhat"]=fitres["xhat"]
    if "fit_type" in h.keys():
        del(h["fit_type"])
    h["fit_type"]="poly1"
    
    
    if "poly1_Sigma_p" in h.keys():
        del(h["poly1_Sigma_p"])
    h["poly1_Sigma_p"]=fitres["Sigma_p"]    

    # only attempt fitting acceleration model if the arc is long enough and the linear fit is not good enough
    if (duration > 0.08) and ((n.max(up)-n.min(up)) > 2e3):
        print("trying to fit acc model")
        fitres_acc=fit_acc_model(ea,no,up,t,zpp,mf,snr)

#        # only accept if low enough condition number
 #       expres=fit_exp_model(ea,no,up,t,zpp,mf,snr)
  #      if expres["cn"] < 300e3:
   #         fitres_acc=expres
        
        linvel=n.linalg.norm(fitres["xhat"][3:6])
        accvel=n.linalg.norm(fitres_acc["xhat"][3:6])
#        accvel2=n.linalg.norm(fitres_acc2["xhat"][3:6])
        
        print("accfit %1.2f km/s %1.2f,%1.2f linear fit %1.2f km/s %1.2f,%1.2f"%(accvel/1e3,
                                                                                 fitres_acc["std_ang"],
                                                                                 fitres_acc["std_pos"]/1e3,
                                                                                 linvel/1e3,fitres["std_ang"],
                                                                                 fitres["std_pos"]/1e3))

        # only select if better
        if (fitres_acc["std_ang"] < fitres["std_ang"]) or (fitres_acc["std_pos"] < fitres["std_pos"]):
            fitres=fitres_acc
            if "fit_type" in h.keys():
                del(h["fit_type"])
            h["fit_type"]="poly2"
            
            if "poly2_xhat" in h.keys():
                del(h["poly2_xhat"])
            h["poly2_xhat"]=fitres_acc["xhat"]

            if "poly2_Sigma_p" in h.keys():
                del(h["poly2_Sigma_p"])
            h["poly2_Sigma_p"]=fitres_acc["Sigma_p"]
            
        else:
            if "fit_type" in h.keys():
                del(h["fit_type"])
            h["fit_type"]="poly1"
            
    vel_model=fitres["vel_model"]
    acc_model=fitres["acc_model"]
    zpp_model=fitres["zpp_model"]
    p_model=fitres["pos_model"]
        
    if plot_estimate:
        fig,((ax11,ax12,ax13),(ax21,ax22,ax23),(ax31,ax32,ax33))=plt.subplots(3,3,figsize=(12,9))
        
        ax11.plot(t,p_model[:,0]/1e3)
        ax11.plot(t,ea/1e3,".",color="C0")
        ax11.plot(t[fitres["outlier_idx"]],ea[fitres["outlier_idx"]]/1e3,".",color="red")
        ax11.set_title("$\\sigma = %1.2f$ (km)"%(fitres["std_pos"]/1e3))        
        ax11.set_xlabel("Time (s)")
        ax11.set_ylabel("East (km)")
        
        ax12.plot(t,p_model[:,1]/1e3)
        ax12.plot(t,no/1e3,".",color="C0")
        ax12.plot(t[fitres["outlier_idx"]],no[fitres["outlier_idx"]]/1e3,".",color="red")
#        ax12.set_title("$\\hat{a}\\cdot \\hat{z}=$%1.2f $\\hat{a}\\cdot \\hat{v}=$%1.2f"%(fitres["updot"],fitres["vdot"]))
        ax12.set_xlabel("Time (s)")
        ax12.set_ylabel("North (km)")
        
        ax13.plot(t,p_model[:,2]/1e3)
        ax13.plot(t,up/1e3,".",color="C0")
        ax13.set_title("$\\sigma_{\\mathrm{up}} = %1.2f$ (m)"%(n.std(up-p_model[:,2]) ))        
        ax13.plot(t[fitres["outlier_idx"]],up[fitres["outlier_idx"]]/1e3,".",color="red")                                
        ax13.set_xlabel("Time (s)")
        ax13.set_ylabel("Up (km)")

        for dpi in range(len(mc.doppler_pairs)):
            ax21.plot(t,n.angle(zpp_model[dpi,:]),color="C%d"%(dpi))
            ax21.plot(t,n.angle(zpp[dpi,:]),".",color="C%d"%(dpi))
        ax21.set_title("$\\sigma = %1.2f$ (rad)"%(fitres["std_ang"]))
        ax21.set_xlabel("Time (s)")
        ax21.set_ylabel("Doppler phase (rad)")

        abs_vel=n.sqrt(vel_model[:,0]**2.0+vel_model[:,1]**2.0+vel_model[:,2]**2.0)
        ax22.plot(t,abs_vel/1e3)
        ax22.set_title("$|\\vec{v}(0)|=%1.2f$ km/s"%(abs_vel[0]))
        ax22.set_xlabel("Time (s)")
        ax22.set_ylabel("Velocity (kms)")        

        abs_acc=n.sqrt(acc_model[:,0]**2.0+acc_model[:,1]**2.0+acc_model[:,2]**2.0)

        ax23.plot(t,abs_acc/1e3)
        ax23.set_xlabel("Time (s)")
        ax23.set_ylabel("Deceleration (km/s$^{2}$)")

        sample_trajectory=True
        if sample_trajectory:
            vel_samps=[]
            acc_samps=[]            
            for i in range(N_samples):
                if fitres["fit_type"]=="vel":
                    par_err=n.random.multivariate_normal(n.zeros(6),fitres["Sigma_p"])
                    frs=forward0(fitres["xhat"]+par_err,t,calc_vel=True)
                elif fitres["fit_type"]=="acc":
                    par_err=n.random.multivariate_normal(n.zeros(7),fitres["Sigma_p"])
                    frs=forward1(fitres["xhat"]+par_err,t,calc_vel=True)
                elif fitres["fit_type"]=="exp":
                    par_err=n.random.multivariate_normal(n.zeros(8),fitres["Sigma_p"])
                    frs=forward(fitres["xhat"]+par_err,t,calc_vel=True)
                    
                ax11.plot(t,frs["pos"][:,0]/1e3,color="lightgray",zorder=-1)
                ax12.plot(t,frs["pos"][:,1]/1e3,color="lightgray",zorder=-1)
                ax13.plot(t,frs["pos"][:,2]/1e3,color="lightgray",zorder=-1)
                ax21.plot(t,n.angle(frs["zpp"][0,:]),color="lightgray",zorder=-1)
                absvel=n.sqrt(frs["vel"][:,0]**2.0+frs["vel"][:,1]**2.0+frs["vel"][:,2]**2.0)
                absacc=n.sqrt(frs["acc"][:,0]**2.0+frs["acc"][:,1]**2.0+frs["acc"][:,2]**2.0)
                vel_samps.append(absvel[0])
                acc_samps.append(absacc[0])                
                ax22.plot(t,absvel/1e3,color="lightgray",zorder=-1)
                ax23.plot(t,absacc/1e3,color="lightgray",zorder=-1)
            ax22.set_title("$|\\vec{v}(0)|=%1.2f \\pm %1.2f$ km/s"%(abs_vel[0]/1e3,3*n.std(vel_samps)/1e3))
            ax23.set_title("$|\\vec{a}(0)|=%1.2f \\pm %1.2f$ km/s$^2$"%(abs_acc[0]/1e3,3*n.std(acc_samps)/1e3))

            if "fit_vel" in h.keys():
                del(h["fit_vel"])
            h["fit_vel"]=abs_vel[0]
            
            if "fit_acc" in h.keys():
                del(h["fit_acc"])
            h["fit_acc"]=abs_acc[0]
            

            if "fit_vel_std" in h.keys():
                del(h["fit_vel_std"])
            h["fit_vel_std"]=n.std(vel_samps)
            
            if "fit_acc_std" in h.keys():
                del(h["fit_acc_std"])
            h["fit_acc_std"]=n.std(acc_samps)

            print("vel %1.2f +/- %1.2f km/s"%(abs_vel[0]/1e3,3*h["fit_vel_std"][()]/1e3))
        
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

        if "fit_rcs" in h.keys():
            del(h["fit_rcs"])
        h["fit_rcs"]=max_rcs_est
        if "fit_t" in h.keys():
            del(h["fit_t"])
        h["fit_t"]=t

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
        try:
            fit_trajectory2(f)
        except:
            print("error with %s"%(f))
            traceback.print_exc()
#    print(len(sys.argv))
 #   if len(sys.argv) == 2:
#        fit_trajectory_posvel(sys.argv[1])
  #      print(sys.argv[1])
   #     fit_trajectory2(sys.argv[1])

#        fit_trajectory_posvelacc(sys.argv[1])        

#        fit_trajectory3(sys.argv[1])
        
