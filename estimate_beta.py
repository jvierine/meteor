import numpy as n
import level2_keps as l2k
import matplotlib.pyplot as plt
import scipy.constants as c
import scipy.interpolate as sint
import kep2cart as k2k


L=3.846e26


M=2e30
G=6.6743e-11

N_y=1000
N_e=1000
es=n.linspace(0,1-1e-6,num=N_e)
yint=n.zeros(N_e)
for i in range(N_e):
    y=n.linspace(0,es[i],num=N_y)
    dy=y[1]-y[0]
    yint[i]=es[i]**(-8/5)*((1-es[i]**2)**2)*n.sum((y**(3/5))/((1-y**2)**(3/2)))*dy
#    print(yint[i])
es[-1]=1e99
efun=sint.interp1d(es,yint)

def lifetime(a,e,bc,L=3.846e26):
    return(efun(e)*8*n.pi*bc*c.c**2.0*a**2/(5*L))

def geminids_evolution(bc=1):
    gemkeps=[1.42*c.au,0.9,24.0,324.6,261.3]
    nu=n.linspace(0,360,num=100)
    times=n.linspace(0,5000,num=500)
    n_t=len(times)
    keps=n.zeros([n_t,6])
    dt=(times[1]-times[0])*24*3600*365.25
    keps[0,0:5]=gemkeps
    for i in range(1,n_t):
        know=keps[i-1,:]
        T0=-(L/bc)/(4*n.pi*know[0]**2.0*c.c**2.0)
        dadt_a = T0*(2+3*know[1]**2.0)/((1-know[1]**2.0)**(3/2))
        dedt = T0*5*know[1]/(2*n.sqrt(1-know[1]**2.0))
        knext=n.copy(know)
        knext[0]=knext[0] + knext[0]*dadt_a*dt
        knext[1]=knext[1] + dedt*dt
        if knext[0]>0:
            print(knext)
            keps[i,:]=knext
        else:
            keps[i,:]=know
    k2k.plot_orbits(keps,cpar=times,cpar_title=r"Time (years)",cpar_lim=[0,n.max(times)],alpha=1)


def pr_lifetime(r,rho=1000):
    bc=10**r["bc"]
    keps=r["keps"]
    L=3.846e26
    rad = (1/rho)*bc*(3/4)
    A=n.pi*(rad**2.0)
    m=(4/3)*n.pi*(rad**3.0)*rho
#    tau = n.pi*m*c.c**2.0*keps[:,0]**2.0/(L*A)
 #   tau = lifetime(keps[:,0],keps[:,1],bc)
    tau = lifetime(keps[:,0],keps[:,1],bc)
    r["tau"]=tau
    r["mass"]=m
    r["area_to_mass"]=A/m
    return(r)


def lifetimeplot():
    print("precomputing integral")


    r=l2k.merge_keps()
    keps=r["keps"]
    bc1=r["bc"]


    k2k.plot_orbits(keps[0:10,:],cpar=bc1[0:10],cpar_title=r"Ballistic coefficient $\log_{10}(\mathrm{kg}/\mathrm{m}^2)$",cpar_lim=[-2,0],alpha=1)

    plt.hist(r["bc"])
    plt.xlabel(r"Ballistic coefficient $\log_{10}(\mathrm{kg}/\mathrm{m}^2)$")
    plt.show()
    bc=10**r["bc"]
    rho=1000.0 # 


    r = (1/rho)*bc*(3/4)
    plt.hist(n.log10(r))
    plt.xlabel(r"Radius $\log_{10}(\mathrm{m})$")
    #plt.xlabel("Radius (log10(m))")
    plt.show()

    m=(4/3)*n.pi*(r**3.0)*rho
    plt.hist(n.log10(m))
    plt.xlabel(r"mass $\log_{10}(\mathrm{km})$")
    plt.show()

    A=n.pi*(r**2.0)

    L=3.846e26

    F_r=L*A/(4*n.pi*r**2*m*c.c)
    M=2e30
    G=6.6743e-11
    beta2= L*(r**2)/(4*G*M*m*c.c)
    plt.hist(n.log10(beta2))
    plt.xlabel(r"P-R coefficient $\log_{10}\beta$")
    plt.show()

    tau = n.pi*m*c.c**2.0*keps[:,0]**2.0/(L*A)
    tau = lifetime(keps[:,0],keps[:,1],bc)
    plt.hist(n.log10(tau/3600/24/365),bins=n.linspace(2,7,num=50))
    plt.xlabel(r"P-R lifetime $\log_{10}(\mathrm{yr})$")
    plt.show()

    #dedt = ((L*A/(4*n.pi*keps[:,0]**2.0*m*c.c**2.0))*(5*keps[:,1]/(2*n.sqrt((1-keps[:,1]**2.0)))))*24*3600*365
    #plt.hist(n.log10(dedt),bins=100)
    #plt.xlabel(r"log10(-de/dt) 1/yr")
    #plt.show()

    plt.scatter(keps[:,4],keps[:,2],c=n.log10(tau/24/3600/365),vmin=3,vmax=6.5,s=1,alpha=0.1,cmap="turbo")
    plt.xlim([0,360])
    plt.ylim([0,180])
    plt.scatter([-1,-1],[-1,-1],c=[3,6.5],cmap="turbo")
    cb=plt.colorbar()
    cb.set_label(r"P-R lifetime $\log_{10}(\mathrm{yr})$")
    plt.xlabel("Node")
    plt.ylabel("Inclination")
    plt.show()


if __name__ == "__main__":
    r=l2k.merge_keps()
    print(r)
    print(len(r))
    print(r["bc"])
    plt.hist(r["bc"])
    plt.show()
    r=pr_lifetime(r,rho=1000)
    gidx=n.where( (r["mass"]< 10**(-5.9))&(r["mass"]> 10**(-13)) )[0]
    
    plt.hist(n.log10(r["mass"][gidx]),bins=100,density=True)
    plt.xlabel(r"Mass $\log_{10}(\mathrm{kg})$")
    plt.ylabel("Density")
    plt.title("Dynamic mass estimates within MAARSY database")
    plt.show()

    geminids_evolution()
