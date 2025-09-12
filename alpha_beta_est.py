import h5py
import matplotlib.pyplot as plt
import numpy as n
import scipy.interpolate as sint
import scipy.constants as c
import scipy.optimize as so

wavelength=c.c/53.5e6


def fit_vel(fname="eloy/event-000195.h5"):
    h=h5py.File(fname,"r")
    pos_e=h["pos_e"][()]
    pos_n=h["pos_n"][()]
    pos_u=h["pos_u"][()]
    dop_ph=h["zpp"][()]
    snr=h["snr"][()]    
    state=h["initial_state"][()]
    tvec=h["t"][()]    
    h.close()

    if False:
        plt.plot(tvec,pos_e,".")
        plt.show()
        plt.plot(tvec,10.0*n.log10(snr))
        plt.show()

    snr_dB=10.0*n.log10(snr)
    low_idx=n.where(snr_dB<12)[0]
    sigma=n.zeros(len(snr_dB))
    sigma[:]=200
    sigma[low_idx]=500

    dur=n.max(tvec)-n.min(tvec)
    # step between segments
    dseg=0.2
    n_p = 6#int(dur/dseg)
    xt=n.linspace(n.min(tvec)-1e-5,n.max(tvec)+1e-5,num=n_p)

    n_meas=len(pos_e)
    def forward_model(x,plot=False):
        # initial position
        x0=x[0:3]
        # final position
        x1=x[3:6]
        vels=x[6:(6+n_p)]
        velfun=sint.interp1d(xt,vels)
#        plt.plot(tvec,velfun(tvec))
 #       plt.show()
        u0=(x1-x0)
        u0=u0/n.linalg.norm(u0)
        pos=n.zeros([n_meas,3])
        vel=n.zeros([n_meas,3])
        pos[0,:]=x0
        vel[0,:]=u0*velfun(tvec[0])
        dops=n.zeros(n_meas)
        for i in range(n_meas-1):
            dt=tvec[i+1]-tvec[i]
            pos[i+1,:]=pos[i,:]+velfun(tvec[i])*dt*u0
            
            # 1 ms later
            dpos=pos[i+1,:]+velfun(tvec[i+1])*1e-3*u0
            
            vel[i+1,:]=u0*velfun(tvec[i+1])

            # change in length
            dr = 2*n.linalg.norm(pos[i+1,:])-2*n.linalg.norm(dpos)
            phase = -2*n.pi*dr/wavelength
            dops[i+1]=n.angle(n.exp(1j*phase))
#            k=4*n.pi*pos[i+1,:]/n.linalg.norm(pos[i+1,:])/wavelength
            # doppler in radians per second
 #           dop = n.dot(vel[i+1,:],k)
            # radians per 1 ms interpulse period
#            dops[i+1]=n.angle(n.exp(1j*dop*1e-3))
        dops[0]=dops[1]


        if plot:
            plt.subplot(231)
            plt.plot(tvec,pos[:,0])
            plt.plot(tvec,pos_e,".")
            plt.xlabel("Time (s)")
            plt.ylabel("East-West (m)")            
            
            plt.subplot(232)
            plt.plot(tvec,pos[:,1])
            plt.plot(tvec,pos_n,".")
            plt.xlabel("Time (s)")
            plt.ylabel("North-South (m)")
            
            plt.subplot(233)
            
            plt.plot(tvec,pos[:,2])
            plt.plot(tvec,pos_u,".")
            plt.xlabel("Time (s)")
            plt.ylabel("Up (m)")
            
            plt.subplot(234)
            plt.plot(tvec,dops)
            plt.plot(tvec,dop_ph,".")
            plt.xlabel("Time (s)")
            plt.ylabel("Doppler (rad/IPP)")            

            plt.subplot(235)
            plt.plot(velfun(tvec),pos[:,2],"x")
            plt.ylabel("Height (m)")
            plt.xlabel("Velocity (m/s")

            plt.subplot(236)
            plt.plot(tvec,10.0*n.log10(snr),".")
            plt.ylabel("Time (s)")
            plt.xlabel("SNR (dB)")            
            
            plt.tight_layout()
            plt.show()

 #           plt.plot(tvec,dop_ph,".")
  #          plt.plot(tvec,dops)
   #         plt.show()
            
        return(pos,dops)        

    
    xguess=n.zeros(n_p+6)
    xguess[0:3]=[pos_e[0],pos_n[0],pos_u[0]]
    xguess[3:6]=[pos_e[-1],pos_n[-1],pos_u[-1]]
    xguess[6:(6+n_p)]=n.linalg.norm(state[3:6])

    def ss(x):
        pos_model,dop_model=forward_model(x)
        # sum of squares with variance weighting
        s=n.sum( (n.abs(pos_model[:,0]-pos_e)**2)/sigma**2) + n.sum(n.abs(pos_model[:,1]-pos_n)**2/sigma**2) + n.sum(n.abs(pos_model[:,2]-pos_u)**2/150**2)
        # doppler phase constraint (2*pi wrapping sum of squares with variance weighting)
        s+=n.sum(n.abs(n.angle(n.exp(1j*dop_model)*n.exp(-1j*dop_ph)))**2.0/(0.1**2))
        vps=x[6:(6+n_p)]
        # regularize vel points
        s+=n.sum(n.abs(n.diff(vps))**2.0/100**2.0)
        print(s)
        return(s)
    xhat=so.fmin(ss,xguess)
    print(xhat)
    forward_model(xhat,plot=True)
        
    

fit_vel()
