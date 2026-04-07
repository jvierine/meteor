import numpy as n
import matplotlib.pyplot as plt
import h5py

import sys


h=h5py.File(sys.argv[1],"r")
print(h.keys())
sa=h["snr_array"][()]
tdx=sa.shape[0]




anemone_l=h["anemone_l"][()]
anemone_m=h["anemone_m"][()]

hex_l=h["hex_l"][()]
hex_m=h["hex_m"][()]

snr=h["snr"][()]
anemone_mf=h["anemone_mf"][()]


pose=h["pos_e"][()]
t_idx=h["t_idx"][()]
print(len(t_idx))
gidx=h["gidx"][()]
print(len(gidx))
mpose=h["msis_pos_e"][()]
posn=h["pos_n"][()]
mposn=h["msis_pos_n"][()]
posu=h["pos_u"][()]
mposu=h["msis_pos_u"][()]
print(len(posu))
print(len(mposu))


model_time=h["msis_timevec"][()]
print(len(model_time))


if False:
    plt.plot(10.0*n.log10(snr[gidx]),anemone_mf,".")
    plt.xlabel("SNR (dB)")
    plt.ylabel("MF")
    plt.show()


plt.subplot(221)
plt.pcolormesh(n.arange(tdx)*1e-3,h["rvec"][()]/1e3,10.0*n.log10(sa.T))
plt.xlabel("Time (s)")
plt.ylabel("Range (km)")
cb=plt.colorbar()
cb.set_label("SNR (dB)")



plt.subplot(222)
plt.plot(pose,posn,".")
plt.plot(mpose,mposn)
plt.xlabel("East-West (m)")
plt.xlabel("North-South (m)")

# times of radar pulses
tvec=n.arange(tdx)*1e-3
# pulses used for measurement

plt.subplot(223)
plt.plot(tvec[gidx],posu,".")
plt.plot(model_time,mposu)
plt.xlabel("Time (s)")
plt.xlabel("Up (m)")








plt.subplot(224)
plt.scatter(anemone_l,anemone_m,c=anemone_mf)
plt.plot(hex_l,hex_m,"o",color="orange",alpha=1,zorder=-1,markersize=5)
cb=plt.colorbar()
cb.set_label("Match Function")

om=n.linspace(0,2*n.pi,num=200)
plt.plot(n.cos(om),n.sin(om),color="gray")
# anemone aliasing
plt.plot(0.11*n.cos(om),0.105*n.sin(om),color="gray",label="anomony unambiguous")
# hexagon aliasing
plt.plot(0.3*n.cos(om),0.31*n.sin(om),color="gray",label="hexagon unambiguous")
# tx main lobe
plt.plot(0.082*n.cos(om),0.082*n.sin(om),color="red",label="transmit main lobe")                
plt.xlim([-0.35,0.35])
plt.ylim([-0.35,0.35])
plt.xlabel("East-West (angle of arrival unit vector)")
plt.ylabel("North-South (angle of arrival unit vector)")
#plt.aspect("equal")


plt.show()



               
