import level2_keps as l2k
import matplotlib.pyplot as plt
import numpy as n

r=l2k.merge_keps()

min_pathlength=20
plt.hist(r["path_length"],bins=100,log=True,cumulative=True)
plt.xlabel("Meteor trajectory length (km)")
plt.show()

idx=n.where(r["path_length"]>min_pathlength)[0]
event=0
for i in idx:
    print("%d %1.2f km %s"%(event,r["path_length"][i],r["fn"][i].decode("utf-8")))
    event+=1