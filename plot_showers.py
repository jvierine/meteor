import level2_keps as l2k
import numpy as n
import matplotlib.pyplot as plt
import h5py
import plot_keps_art as ka
import kep2cart as k2c
import showers_list as sl
import scipy.constants as c

s=sl.iau_showers()

gem_kep=s.showers["GEM"]["keps"]

# get level 2 data with keplerians and other info
r=l2k.merge_keps()
keps=r["keps"]

#  self.a=n.array(a)
 #       self.q=n.array(q)
  #      self.e=n.array(e)
   #     self.om=n.array(om)
    #    self.Om=n.array(Om)
     #   self.inc=n.array(inc)
ns = len(s.a)

for si in range(ns):
    print(s.name[si])
    a=0.5
    print(s.a[si])
    print(s.e[si])
    print(s.inc[si])

    idx=n.where( ((keps[:,0]-c.au*n.abs(s.a[si]))**2.0 < (0.2*n.abs(s.a[si])*c.au)**2.0) &
                 ((keps[:,1]-s.e[si])**2.0 < 0.2**2.0) &
                 ((n.angle(n.exp(1j*n.pi*keps[:,2]/180)*n.exp(-1j*n.pi*s.inc[si]/180)))**2.0 < (n.pi*10/180)**2.0) &
                 ((n.angle(n.exp(1j*n.pi*keps[:,3]/180)*n.exp(-1j*n.pi*s.om[si]/180))**2.0 < (n.pi*30/180)**2.0)) &
                 ((n.angle(n.exp(1j*n.pi*keps[:,4]/180)*n.exp(-1j*n.pi*s.Om[si]/180))**2.0 < (n.pi*30/180)**2.0)))[0]
    print(len(idx))
    ka.pltkeps2(keps[idx,:],col=r["bc"][idx],vmin=-2,vmax=-0.5,a=a,cmap="turbo")
#    ka.pltkeps2(keps[idx,:],col=n.log10(keps[idx,0]/c.au),vmin=-0.2,vmax=1.5,a=a,cmap="turbo")

