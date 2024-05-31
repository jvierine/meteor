
import sys

sys.path.append("..")
import maarsy_config as mc
import numpy as n
import matplotlib.pyplot as plt
import h5py
import sys

h=h5py.File(sys.argv[1],"r")
print(h.keys())

dist,min_rcs=mc.minimum_rcs()

vel=h["vels"][()]
plt.scatter(10.0*n.log10(h["rcs"][()]),h["hgts"][()],s=1,c=vel/1e3,vmin=10,vmax=70,cmap="jet")
plt.plot(10.0*n.log10(min_rcs),dist/1e3,"--")
plt.show()
