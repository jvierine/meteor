import level2_keps as l2k
import matplotlib.pyplot as plt
import numpy as n
import h5py

r=l2k.merge_keps()

min_pathlength=20
plt.hist(r["path_length"],bins=100,log=True,cumulative=True)
plt.xlabel("Meteor trajectory length (km)")
plt.show()

idx=n.where(r["path_length"]>min_pathlength)[0]
event=0
res={}
flip_en=True
for i in idx:
    print("%d %1.2f km %s"%(event,r["path_length"][i],r["fn"][i].decode("utf-8")))
    fn=r["fn"][i].decode("utf-8")
    print(fn)
    h=h5py.File(fn,"r")
    pos_n=h["pos_n"][()]
    pos_e=h["pos_e"][()]
    pos_u=h["pos_u"][()]
    snr=h["snr"][()]    
    gidx=h["gidx"][()]
    
    if flip_en:
        pe = n.copy(-pos_n)
        pn = n.copy(-pos_e)
        pos_e=pe
        pos_n=pn
        
    ev={}
    ev["fn"]=fn
    ev["pos_e"]=pos_e
    ev["pos_n"]=pos_n
    ev["pos_u"]=pos_u
    ev["snr"]=snr[gidx]
    ev["t0"]=h["t0"][()]
    tvec=h["t_idx"][()][gidx]*1e-3
    ev["t"]=tvec
    dop_ph=n.angle(h["zpp"][()][0,gidx])
    ev["zpp"]=h["zpp"][()][0,gidx]
    ev["initial_state"]=h["msis_xhat"][()][0:6]
    plt.subplot(221)
    
    plt.scatter(pos_e/1e3,pos_n/1e3,c=tvec)
    om=n.linspace(0,2*n.pi,200)
    plt.plot(7*n.cos(om),7*n.sin(om),color="blue")
    plt.ylabel("North (km)")
    plt.xlabel("East (km)")
    plt.axis("equal")
    cb=plt.colorbar()
    cb.set_label("Time (s)")
    plt.subplot(222)    
    plt.plot(tvec,pos_u/1e3,".")
    plt.xlabel("Time (s)")
    plt.ylabel("Up (km)")
    plt.subplot(223)    
    plt.plot(tvec,dop_ph,".")
    plt.ylabel("Doppler phase (rad/ipp)")
    plt.xlabel("Time (s)")    
    plt.subplot(224)    
    plt.plot(tvec,10.0*n.log10(snr[gidx]),".")
    plt.xlabel("Time (s)")
    plt.ylabel("SNR (dB)")
    plt.tight_layout()
    plt.show()
    print(h.keys())
    h.close()
    event+=1
