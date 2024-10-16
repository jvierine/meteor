import glob
import h5py
import matplotlib.pyplot as plt
import numpy as n
#
# High quality RCS measurements:
# - Minimal power fringing due to sample spacing matched to radar code bit length
#   (2 us bits and 2 us samples are used for much of the dataset, but 1 MHz data found in December 2023 and August 2023)
# 
# - Small uncertainty in RCS, due to small antenna gain uncertainty
#   - avoid meteors too far outside the antenna gain pattern center P_rx = P_tx G(x,y)^2 * \sigma_{RCS}/R^4
#     \sigma_{RCS} \propto (P_rx+power_err)/(G+gain_err)^2
#   - make sure that meteor is close enough to the gain pattern peak. note that only measurements too close to the
#     edge of the antenna gain pattern need to be removed
#     see line 639 of msis_tracjectory.py
#   - Exclude head echoes that are too low  velocity (< 10 km/s) as there can be some turbulent echoes (PMSE, meteor dust)
#     that are misclassified as meteor head echoes. 
#
# - Dynamic range considerations
#   - We need 10-30 dB of dynamic range in RCS measurements in order to resolve the pyrolysis bump (Bones et.al., 2022)
#   - Hence, we should focus on measurents with highest SNR
#
# maarsy_config.get_beam_pattern_full()
#                 u_f, g_f=mc.get_beam_pattern_full()
#

# 1 MHz rate data can be found only in 2023/12 and 2023/08
fl=glob.glob("/mnt/data/juha/maarsy/2023/12/2*.h5")
fl2=glob.glob("/mnt/data/juha/maarsy/2023/08/2*.h5")
fl=fl+fl2
fl.sort()

for f in fl:
    h=h5py.File(f,"r")
#    print(h.keys())
    # plot the snr keys
    if False:
        if "snr_array" in h.keys():
            plt.subplot(211)
            # range-time-match filter output
            plt.pcolormesh(n.transpose(h["snr_array"]),vmin=0,vmax=20,cmap="turbo")
            plt.colorbar()
            plt.subplot(212)
            snr=h["snr"][()]
            plt.plot(snr)
            plt.show()

    
    # if the analysis proceeded to orbit determination, then it was "high enough" measurement quality
    if "kepler" in h.keys() and "rvec" in h.keys() and "snr" in h.keys():
        snr=h["snr"][()]
        rvec=h["rvec"][()]

        if n.max(snr) < 15:
            print("too low snr. ignoring")
        
            sample_spacing = rvec[1]-rvec[0]
            # if sample_spacing == 300 meters, then the sample-rate was 500 kHz
            # if sample_spacing == 150 meters, then the sample-rate was 1 MHz
            if sample_spacing < 151:
                print("Found 1 MHz file %s"%(f))
                print(sample_spacing)
            else:
                print("too low sample rate, problematic snr -> rcs mapping. ignoring")
            

    h.close()
