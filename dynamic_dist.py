import glob
import matplotlib.pyplot as plt
import numpy as n
import scipy.constants as c
import pyorb

class energy_dist:
    def __init__(self,keps):
        self.orb=pyorb.Orbit(M0=pyorb.M_sol, degrees=True ,type="true")
        self.orb.allocate(keps.shape[0])
        self.orb.update(a=keps[:,0],e=keps[:,1],i=keps[:,2],omega=keps[:,3],Omega=keps[:,4],anom=n.repeat(0,keps.shape[0]))
        self.N=keps.shape[0]

    def delta_E(self,kep):
        orb1=pyorb.Orbit(M0=pyorb.M_sol, degrees=True ,type="true")
        orb1.allocate(1)
        orb1.update(a=kep[0],e=kep[1],i=kep[2],omega=kep[3],Omega=kep[4],anom=0)

        dE =0.5*((self.orb.vx-orb1.vx)**2.0 + 
                 (self.orb.vy-orb1.vy)**2.0 + 
                 (self.orb.vz-orb1.vz)**2.0)/(orb1.vx**2.0+orb1.vy**2.0+orb1.vz**2.0) 
        dE += 0.5*((self.orb.x-orb1.x)**2.0 +
                   (self.orb.y-orb1.y)**2.0 + 
                   (self.orb.z-orb1.z)**2.0)/(orb1.x**2.0+orb1.y**2.0+orb1.z**2.0)

        return(dE)
