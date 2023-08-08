import h5py
import matplotlib.pyplot as plt
import numpy as n
h=h5py.File("combined_20221212.h5","r")
vels=h["vels"][()]
gd=h["geminid_distance"][()]
t=h["t0"][()]

gidx=n.where( (gd < n.pi*3.0/180.0) & (n.abs(vels-35e3) < 3e3))[0]

plt.hist(( t-n.min(t))/(24*3600.0),bins=4*24,label="All")
plt.hist(( t[gidx]-n.min(t))/(24*3600.0),bins=4*24,label="Geminids")
plt.legend()
plt.xlabel("Days since start of campaign (2022-12-12T00:00)")
plt.ylabel("Geminids per hour")
plt.tight_layout()
plt.savefig("flux.png",dpi=400)
plt.show()
h.close()
