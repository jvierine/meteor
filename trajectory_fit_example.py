import numpy as n
import matplotlib.pyplot as plt
import h5py
import scipy.constants as c


def pos_vel_model(m,t):
    # Aster book notation, m is parameter vector
    # initial position
    x=m[0:3]
    # initial velocity
    v=m[3:6]

    # e-position based on model
    model_e = v[0]*t+x[0]
    model_n = v[1]*t+x[1]
    model_u = v[2]*t+x[2]

    return(model_e, model_n, model_u)


def initial_guess(pos_e,pos_n,pos_u,t):
    # initial position guess
    x0=n.array([pos_e[0],pos_n[0],pos_u[0]])
    # initial velocity
    dt=t[-1]-t[0]
    v0=n.array([(pos_e[-1]-pos_e[0])/dt,(pos_n[-1]-pos_n[0])/dt,(pos_u[-1]-pos_u[0])/dt])
    return(x0,v0)


def fit_model(pos_e,pos_n,pos_u,t):
    # get best fit
    x0,v0=initial_guess(pos_e,pos_n,pos_u,t)
    print(x0)
    print(v0)
    
    import scipy.optimize as so
    # least-squares (maximum likelihood estimate of parameters)
    def ss(m):
        model_e, model_n, model_u = pos_vel_model(m,t)
        ss=0.0
        ss+=n.sum(pos_e-model_e)**2.0
        ss+=n.sum(pos_n-model_n)**2.0
        ss+=n.sum(pos_u-model_u)**2.0
        return(ss)
    
    xhat=so.fmin(ss,n.concatenate((x0,v0)))
    print(xhat)
    return(xhat)


def error_covariance(m_star,pos_e,pos_n,pos_u,t):
    # max likelihood model
    model_e, model_n, model_u = pos_vel_model(m_star,t)

    # estimate std from residuals
    std_e=n.std(pos_e-model_e)
    std_n=n.std(pos_n-model_n)
    std_u=n.std(pos_u-model_u)

    
    J = n.zeros([3*len(pos_e),6])
    # estimate Jacobian using numerical derivative
    delta=100.0
    idx=n.arange(len(pos_e),dtype=int)
    for i in range(6):
        m_p = n.copy(m_star)
        m_p[i]+=delta
        model_e_p, model_n_p, model_u_p = pos_vel_model(m_p,t)
        # normalize each row of the jacobian with measurement error standard
        # deviation
        J[idx,i]=(model_e_p-model_e)/delta/std_e
        J[idx+len(pos_e),i]=(model_n_p-model_n)/delta/std_n
        J[idx+2*len(pos_e),i]=(model_u_p-model_u)/delta/std_u

    linearized_cov=n.linalg.inv(n.dot(n.transpose(J),J))

    error_std=n.sqrt(n.diag(linearized_cov))
    print(error_std)
    

def fit_file(fname):
    h=h5py.File(fname,"r")
    print(h.keys())
    # east-west position 
    pos_e=h["pos_e"][()]
    # north-south position    
    pos_n=h["pos_n"][()]
    # up-down position (height over sea level)
    pos_u=h["pos_u"][()]

    # flip east-west and north-south, because they are labeled wrongly
    pe = n.copy(-pos_n)
    pn = n.copy(-pos_e)
    pos_e=pe
    pos_n=pn

    # pulse-to-pulse correlated phase
    z_pp=h["zpp"][()]

    # idx of good measurements
    gidx=h["gidx"][()]
    # time of each ipp (1 ms IPP)
    t=h["t_idx"][gidx]*1e-3
    t=t-t[0]

    # Aster notation for maximum likelihood
    m_star=fit_model(pos_e,pos_n,pos_u,t)
    model_e, model_n, model_u = pos_vel_model(m_star,t)
    
    error_covariance(m_star,pos_e,pos_n,pos_u,t)
    
    plt.subplot(221)
    plt.plot(t,pos_e,".")
    plt.plot(t,model_e)
    plt.ylabel("East-West position (m)")    
    plt.xlabel("Time (s)")
    plt.subplot(222)    
    plt.plot(t,pos_n,".")
    plt.plot(t,model_n)    
    plt.ylabel("North-South position (m)")        
    plt.xlabel("Time (s)")
    plt.subplot(223)    
    plt.plot(t,pos_u,".")
    plt.plot(t,model_u)        
    plt.ylabel("Altitude (m)")            
    plt.xlabel("Time (s)")
    plt.tight_layout()
    plt.show()
    h.close()
