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
plt.subplot(221)
plt.hist2d(10.0*n.log10(resid_snr),n.log10(e_resid),bins=(n.linspace(0,40,num=25),n.linspace(10,5000,num=100)))
plt.xlabel("SNR (dB)")
plt.ylabel("East-West residual (m)")
plt.colorbar("Counts")
#plt.title("East-West fit residuals")

plt.subplot(222)
plt.hist2d(10.0*n.log10(resid_snr),n.log10(n_resid),bins=(n.linspace(0,40,num=25),n.linspace(10,5000,num=100)))
plt.xlabel("SNR (dB)")
plt.ylabel("North-South residual (m)")
plt.colorbar("Counts")
#plt.title("East-West fit residuals")
plt.subplot(223)
plt.hist2d(10.0*n.log10(resid_snr),n.log10(u_resid),bins=(n.linspace(0,40,num=25),n.linspace(10,5000,num=100)))
plt.xlabel("SNR (dB)")
plt.ylabel("Up residual (m)")
plt.colorbar("Counts")

plt.subplot(224)
plt.hist2d(10.0*n.log10(resid_snr),n.log10(a_resid),bins=(n.linspace(0,40,num=25),n.linspace(0,n.pi/2,num=100)))
plt.xlabel("SNR (dB)")
plt.ylabel("Phase fit residual (rad/IPP)")
plt.colorbar("Counts")
plt.show()

            