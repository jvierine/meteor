import kep2cart
import plot_keps_art as pk
import h5py
import matplotlib.pyplot as plt
import numpy as n

h=h5py.File("dynamic_clusters.h5","r")
keps=h["keps"][()]
spi=h["sporadic"][()]
h.close()
dists=kep2cart.planet_distance(keps[spi,:],"Jupiter")
pk.pltkeps3(keps[spi,:],dists,vmin=0,vmax=10,a=1,name="Jupiter")


