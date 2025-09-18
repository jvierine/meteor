import glob
import numpy as n
import matplotlib.pyplot as plt 
import h5py
import maarsy_config as mc
fl=glob.glob("%s/20231201*.h5"%(mc.data_path))
fl.sort()

e_resid=n.array([])
n_resid=n.array([])
u_resid=n.array([])
a_resid=n.array([])
resid_snr=n.array([])

for f in fl:
    h=h5py.File(f,"r")
    print(f)
    if "e_resid" in h.keys():
        if h["reso"][()] > 280:
            e_resid=n.concatenate( (e_resid, n.abs(h["e_resid"][()])))
            n_resid=n.concatenate( (n_resid, n.abs(h["n_resid"][()])))
            u_resid=n.concatenate( (u_resid, n.abs(h["u_resid"][()])))
            a_resid=n.concatenate( (a_resid, n.abs(h["a_resid"][()])))
            resid_snr=n.concatenate( (resid_snr, h["resid_snr"][()]))
    h.close()
plt.hist2d(10.0*n.log10(resid_snr),n.log10(e_resid),bins=(n.linspace(0,50,num=50),n.log10(n.linspace(10,10000,num=50))))
yticks = [1, 2, 3, 4]   # corresponds to log10(10), log10(100), etc.
plt.yticks(yticks, [f"$10^{y}$" for y in yticks])

plt.xlabel("SNR (dB)")
plt.ylabel("East-West residual (log 10 m)")
plt.show()

            