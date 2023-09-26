import numpy as n
import matplotlib.pyplot as plt
import h5py

from pymsis import msis
import scipy.interpolate as sint

date = n.datetime64("2022-12-12T00:00")


hgts=n.linspace(50,150,num=100)

data = msis.run(date, 69, 20, hgts)
print("data")
print(data[0,0,0,0,:])
# mass density (kg/m^3)
rho=sint.interp1d(hgts,data[0,0,0,:,0])

if False:
    plt.semilogx(data[0,0,0,:,0],hgts)
    plt.show()
    print(data.shape)


def mass_estimate(v,a,h,rho_m=700.0, Gamma=1):
#    return((15.0/4.0)*(1/(rho_m**2))*(0.5*rho(h/1e3)*(v**2.0)/a)**3.0)
    return( ((9*n.pi)/(16*rho_m**2)) * (v**6) * (( Gamma * rho(h/1e3) / a )**3.0) )

def radius_estimate(v,a,h,rho_m=700.0, Gamma=1):
    return( n.abs( Gamma*(v**2.0)*3*rho(h/1e3)/(4*rho_m*a)) )


if __name__ == "__main__":
    print(mass_estimate(n.array([35e3,40e3]),n.array([1e3,10.0e3]),n.array([100e3,90e3])))

