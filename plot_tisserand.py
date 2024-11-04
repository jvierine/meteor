import level2_keps as l2k
import numpy as n
import matplotlib.pyplot as plt
import h5py
import plot_keps_art as ka
import kep2cart as k2c
import scipy.constants as c


# get level 2 data with keplerians and other info
r=l2k.merge_keps()
keps=r["keps"]
a=0.05
plt.hist(r["Tisserand"],bins=100)
plt.show()
ka.pltkeps2(keps[:,:],col=r["Tisserand"],a=a,vmin=-2,vmax=10,cmap="turbo")
