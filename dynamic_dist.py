import glob
import matplotlib.pyplot as plt
import numpy as n
import scipy.constants as c
import pyorb
import dasst.functions.d_criteria

class energy_dist:
    def __init__(self,keps):
        self.orb=pyorb.Orbit(M0=pyorb.M_sol, degrees=True ,type="true")
        self.orb.allocate(keps.shape[0])
        self.orb.update(a=keps[:,0],e=keps[:,1],i=keps[:,2],omega=keps[:,3],Omega=keps[:,4],anom=n.repeat(0,keps.shape[0]))
        self.N=keps.shape[0]

        self.orb1=pyorb.Orbit(M0=pyorb.M_sol, degrees=True ,type="true")
        self.orb1.allocate(keps.shape[0])

    def delta_E(self,kep):
        orb1=pyorb.Orbit(M0=pyorb.M_sol, degrees=True ,type="true")
        orb1.allocate(1)
        orb1.update(a=kep[0],e=kep[1],i=kep[2],omega=kep[3],Omega=kep[4],anom=0)

        w=1/4.0
        self.orb.update(anom=0)
        dE =w*((self.orb.vx-orb1.vx)**2.0 + 
                 (self.orb.vy-orb1.vy)**2.0 + 
                 (self.orb.vz-orb1.vz)**2.0)/(orb1.vx**2.0+orb1.vy**2.0+orb1.vz**2.0) 
        dE += w*((self.orb.x-orb1.x)**2.0 +
                   (self.orb.y-orb1.y)**2.0 + 
                   (self.orb.z-orb1.z)**2.0)/(orb1.x**2.0+orb1.y**2.0+orb1.z**2.0)
        orb1.update(a=kep[0],e=kep[1],i=kep[2],omega=kep[3],Omega=kep[4],anom=180)
        self.orb.update(anom=180)
        dE +=w*((self.orb.vx-orb1.vx)**2.0 + 
                (self.orb.vy-orb1.vy)**2.0 + 
                (self.orb.vz-orb1.vz)**2.0)/(orb1.vx**2.0+orb1.vy**2.0+orb1.vz**2.0)
        dE += w*((self.orb.x-orb1.x)**2.0 +
                   (self.orb.y-orb1.y)**2.0 + 
                   (self.orb.z-orb1.z)**2.0)/(orb1.x**2.0+orb1.y**2.0+orb1.z**2.0)

        return(dE)

    def D_V(self,kep):
        self.orb1.update(a=kep[0],e=kep[1],i=kep[2],omega=kep[3],Omega=kep[4],anom=0)
        D_V=dasst.functions.d_criteria.D_V(self.orb,self.orb1)
        return(D_V)
