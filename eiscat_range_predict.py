import numpy as n
import matplotlib.pyplot as plt
import h5py
import jcoord
import stuffr

import glob
import maarsy_config as mc

# fit a 2nd order polynomial to x, y, and z coordinates for meteor
# trajectory, which is used later for angle calculations
def fit_meteor_trajectory(t,x,y,z):
    n_m=len(t)
    A=n.zeros([n_m,3])
    A[:,0]=1.0
    A[:,1]=t
    A[:,2]=t**2.0

    x_par=n.linalg.lstsq(A,x)[0]
    y_par=n.linalg.lstsq(A,y)[0]
    z_par=n.linalg.lstsq(A,z)[0]

    def xfun(t):
        return(x_par[0]+x_par[1]*t+x_par[2]*t**2.0)
    def yfun(t):
        return(y_par[0]+y_par[1]*t+y_par[2]*t**2.0)
    def zfun(t):
        return(z_par[0]+z_par[1]*t+z_par[2]*t**2.0)

    return(xfun,yfun,zfun)


he=h5py.File("/home/sarav/Documents/eiscat_maarsy_meteor_copy/all_cluster_outputs/2023_12_06_00_07.h5","r")
print(he.keys())
e_time=he["time"][()]
e_range=he["range"][()]
e_snr=he["snr"][()]

fl=glob.glob("/mnt/data/juha/maarsy/2023/12/2*.h5")
fl.sort()


eiscat_uhf_lat=69.58
eiscat_uhf_lon=19.23
eiscat_uhf_h=93.0

#eiscat_az=257.108
#eiscat_el=36.9
eiscat_az=257.0
eiscat_el=36.65

uhf_ecef=jcoord.geodetic2ecef(eiscat_uhf_lat,
                              eiscat_uhf_lon,
                              eiscat_uhf_h)


eiscat_k=jcoord.azel_ecef(eiscat_uhf_lat,
                          eiscat_uhf_lon,
                          eiscat_uhf_h,
                          eiscat_az,
                          eiscat_el)


maarsy_ecef=jcoord.geodetic2ecef(mc.coords["lat"],
                                 mc.coords["lon"],
                                 mc.coords["alt"])


eiscat_range_offset=0.845

mean_offsets=[]

for f in fl:
    try:
        h=h5py.File(f,"r")
    except:
        continue
        pass
    print(h.keys())
    if "gidx" in h.keys():
        n_good=len(h["gidx"][()])
    else:
        print("not enough measurements")
        continue

    if n_good < 2:
        print("not enough measurements")
        continue
            
    if "pos_e" in h.keys():
        print(f)
        t0=h["t0"][()]
        print(h.keys())
        ipp_time=h["gidx"][()]*mc.ipp
        time_vector=t0+ipp_time
        t_m=n.mean(time_vector)
        t_norm=time_vector-t_m
        
        north=-h["pos_e"][()]
        east=-h["pos_n"][()]
        up=h["pos_u"][()]

        gidx=h["gidx"][()]
        snr=h["snr"][()][gidx]
        
        ecef=jcoord.enu2ecef(mc.coords["lat"],mc.coords["lon"],mc.coords["alt"], east, north, up)
        ecef[0,:]+=maarsy_ecef[0]
        ecef[1,:]+=maarsy_ecef[1]
        ecef[2,:]+=maarsy_ecef[2]

        # EISCAT range based on MAARSY measurements
        r_eiscat=n.sqrt((ecef[0,:]-uhf_ecef[0])**2.0+
                        (ecef[1,:]-uhf_ecef[1])**2.0+
                        (ecef[2,:]-uhf_ecef[2])**2.0)

        
        p_e2m=n.copy(ecef)
        p_e2m[0,:]=ecef[0,:]-uhf_ecef[0]
        p_e2m[1,:]=ecef[1,:]-uhf_ecef[1]
        p_e2m[2,:]=ecef[2,:]-uhf_ecef[2]

        p_e2mx,p_e2my,p_e2mz=fit_meteor_trajectory(t_norm,
                                                   p_e2m[0,:],
                                                   p_e2m[1,:],
                                                   p_e2m[2,:])
        if False:
            plt.plot(t_norm,p_e2m[0,:],".")
            plt.plot(t_norm,p_e2mx(t_norm))
            plt.plot(t_norm,p_e2m[1,:],".")
            plt.plot(t_norm,p_e2my(t_norm))
            plt.plot(t_norm,p_e2m[2,:],".")
            plt.plot(t_norm,p_e2mz(t_norm))
            plt.show()


        print(len(time_vector))
        overlap_idx=n.where( (e_time > (n.min(time_vector)-0.1)) & ((e_time < (n.max(time_vector)+0.1))))[0]
        
        if len(overlap_idx)>0:
            print(overlap_idx)

            print("found match!")



            n_m=len(r_eiscat)

        
            A=n.zeros([n_m,3])
            
            A[:,0]=1.0
            A[:,1]=t_norm
            A[:,2]=t_norm**2.0
#            A[:,3]=t_norm**3.0
            xhat=n.linalg.lstsq(A,r_eiscat/1e3)[0]

            r_std=n.sqrt(n.mean(n.abs(r_eiscat/1e3-n.dot(A,xhat))**2.0))
            # apply time offset to polynomial model time (needs to be centered around zero approximately for
            # numerical stability issues)
            e_t_n=e_time[overlap_idx]-t_m
            
            r_model=xhat[0]+xhat[1]*e_t_n++xhat[2]*e_t_n**2.0#+xhat[3]*e_t_n**3.0
            mean_offset=n.mean(e_range[overlap_idx]-r_model)

            
            if n.abs(mean_offset) < 2:
                mean_offsets.append(mean_offset)
                ho=h5py.File("mean_offsets.h5","w")
                ho["mean_offsets"]=mean_offsets
                ho.close()
                print("offset %1.2f +/- %1.2f"%(n.median(mean_offsets),n.std(mean_offsets)/n.sqrt(len(mean_offsets))))
                plt.figure(figsize=(8,8))
                plt.subplot(221)
                plt.plot(time_vector,n.dot(A,xhat),label="Polynomial fit")
                plt.errorbar(time_vector,r_eiscat/1e3,yerr=2*r_std,fmt=".",label="EISCAT range inferred from MAARSY measurement")

                plt.plot(e_time[overlap_idx],e_range[overlap_idx]-eiscat_range_offset,"o",label="EISCAT range")


                plt.plot(e_time[overlap_idx],r_model,color="C0")
                plt.xlabel("Time (unix seconds)")
                plt.ylabel("EISCAT UHF Range (km)")
                plt.title("%s"%(stuffr.unix2datestr(t0)))
                plt.legend()

                plt.subplot(222)

                plt.plot( e_time[overlap_idx], e_range[overlap_idx]-r_model,"x", label="range offset")
                plt.axhline(mean_offset)
                plt.title("Mean offset %1.2f km"%(mean_offset))
                plt.xlabel("Time (unix seconds)")
                plt.ylabel("Range offset (km)")
                plt.tight_layout()            
                plt.legend()



                plt.subplot(223)
                #                try:
                plt.plot(time_vector, 10.0*n.log10(snr),".")

                plt.plot(e_time[overlap_idx], 10.0*n.log10(e_snr[overlap_idx]),".")
                plt.xlabel("Time (unix seconds)")
                plt.ylabel("SNR")

                plt.subplot(224)


                # calculate normalized position vector for maarsy detections at eiscat observation times
                # when maarsy and eiscat overlap
                p_e2m_len=n.sqrt(p_e2mx(e_t_n)**2.0+p_e2my(e_t_n)**2.0+p_e2mz(e_t_n)**2.0)
                p_e2m_overlap=n.zeros([3,len(e_t_n)])
                p_e2m_overlap[0,:]=p_e2mx(e_t_n)/p_e2m_len
                p_e2m_overlap[1,:]=p_e2my(e_t_n)/p_e2m_len
                p_e2m_overlap[2,:]=p_e2mz(e_t_n)/p_e2m_len
                antenna_boresight_angles=n.arccos(p_e2m_overlap[0,:]*eiscat_k[0]+p_e2m_overlap[1,:]*eiscat_k[1]+p_e2m_overlap[2,:]*eiscat_k[2])
                # same but for maarsy detection times
                p_e2m_len=n.sqrt(p_e2mx(t_norm)**2.0+p_e2my(t_norm)**2.0+p_e2mz(t_norm)**2.0)
                p_e2m_m=n.zeros([3,len(t_norm)])
                p_e2m_m[0,:]=p_e2mx(t_norm)/p_e2m_len
                p_e2m_m[1,:]=p_e2my(t_norm)/p_e2m_len
                p_e2m_m[2,:]=p_e2mz(t_norm)/p_e2m_len
                antenna_boresight_angles_m=n.arccos(p_e2m_m[0,:]*eiscat_k[0]+p_e2m_m[1,:]*eiscat_k[1]+p_e2m_m[2,:]*eiscat_k[2])
                

                plt.plot(time_vector,180.0*antenna_boresight_angles_m/n.pi,".")
                plt.plot(e_time[overlap_idx],180.0*antenna_boresight_angles/n.pi,".")
                plt.xlabel("Time (unix seconds)")
                plt.ylabel("EISCAT UHF boresight angle (deg)")
                plt.show()

                
#                plt.plot(e_time[overlap_idx], 10.0*n.log10(e_snr[overlap_idx]))
 #               plt.plot(time_vector, 10.0*n.log10(h["fit_rcs_vec"][()]))                
##                plt.xlabel("Time (unix seconds)")
  #              plt.ylabel("angle (deg)")

                    
   #             plt.show()
#        plt.plot(ecef[0,:],
 #                ecef[1,:],
  #               ecef[2,:],".")
   #     plt.show()
    h.close()
