import level2_keps as l2k
import matplotlib.pyplot as plt
import numpy as n


res=l2k.merge_keps(data_dir="./data/")


keps=res["keps"]
print("number of meteoroid orbits %d"%(keps.shape[0]))
# estimated standard deviations of keplerian parameters
keps_std=res["keps_std"]

# parameter order: a,e,inc,omega,Omega,nu
# find those orbits that are interstellar and statistically significant
idx=n.where( ((keps[:,1]-2*keps_std[:,1]) > 1) )[0]
print("found %d candidates"%(len(idx)))
plt.plot(keps[idx,1],keps[idx,2],".")
plt.xlabel("Eccentricity")
plt.ylabel("Inclination (deg)")
plt.show()


for i in idx:
    print(res["fn"][i])
