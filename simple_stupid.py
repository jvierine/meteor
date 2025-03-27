#!/usr/bin/env python3

import matplotlib
matplotlib.use('Agg')
import numpy as n
import matplotlib.pyplot as plt
import glob
import scipy.interpolate as sint
import itertools
from mpi4py import MPI
import scipy.constants as c
import stuffr
import h5py
import scipy.optimize as sio

import maarsy_config as mc
import maarsy_interferometry as mi

import h5py
import sys
import os
import re

import traceback

comm = MPI.COMM_WORLD
size = comm.Get_size()
rank = comm.Get_rank()
            

def median_std(S):
    """
    estimate the standard deviation of an array using median statistics
    """
    mean_est=n.nanmedian(S)
    std_est=1.48*n.nanmedian(n.abs(S-mean_est))
    return(std_est)

def pp_doppler_phase(z, o, mfres):#max_dops, mask, idx, max_rgs, incoh_dec=8):
    """
    Use the phase of pulse-to-pulse correlations to estimate phase step due to Doppler shift
    """
    max_dops=mfres["doppler_idx"]
    mask=mfres["mask"]
    idx=mfres["idx"]
    max_rgs=mfres["range_idx"]
    incoh_dec=mfres["incoh_dec"]
    
    # z is voltage
    # mask is mf mask for matched filter
    # idx is sampling index for range-Doppler array
    # max_rgs is the range-gates where echoes are observed
    # max_dops is which doppler index of fft
    # incoh_dec is how much to incoherently average
    # max_rr is the range-rate from single pulse MF
    
    fftfactor=mc.fftfactor
    codes=mc.get_codes()
    txlen=mc.txlen
    nrg=z.shape[1]

    n_pairs = len(mc.doppler_pairs)
    zpp=n.zeros([n_pairs,z.shape[0]],dtype=n.complex64)
    
    # Estimate pulse-to-pulse Doppler phases
    for i in range(len(max_rgs)-incoh_dec-2): # pulse-to-pulse subtracts one time step
        for k in range(incoh_dec):
            for dpi in range(n_pairs):
                ch_idx0=mc.doppler_pairs[dpi][0]
                ch_idx1=mc.doppler_pairs[dpi][1]                

                # one ipp lag
                F0=n.fft.fft(mask*z[i+k,idx,ch_idx0]*n.conj(codes[(i+k)%2]),txlen*fftfactor,axis=1)
                F1=n.fft.fft(mask*z[i+k+1,idx,ch_idx1]*n.conj(codes[(i+k+1)%2]),txlen*fftfactor,axis=1)
                fxc = (F0*n.conj(F1))[:,max_dops[i]]
                zpp[dpi,i]+=fxc[max_rgs[i+k]]
            
    mfres["zpp"]=zpp
    return(mfres)

def initial_range_dop_mf(z,o,incoh_dec=8, snr_limit=10):
    """
    range-doppler matched filter
    this'll give us the doppler to use for the matched filter, and the maximum range gate for each
    time step. used later for pulse-to-pulse doppler phase and for interferometry
    """
    
    # for each range
    codes=mc.get_codes()
    
    sr=mc.sampling_rate

    
    
    
    txlen=mc.txlen
    nrg=z.shape[1]
    
    # indices
    idx=n.zeros([nrg,txlen],dtype=int)
    mask=n.zeros([nrg,txlen],dtype=n.complex64)
    mask[:,:]=1.0
    fftfactor=mc.fftfactor

    # range-Doppler matched filter output
    MF=n.zeros([nrg,txlen*fftfactor],dtype=n.float32)
    
    # code aliased range-Doppler matched filter output
    MF_aliased=n.zeros([nrg,txlen*fftfactor],dtype=n.float32)
    
    # this is what we select from the echoes
    for ri in range(z.shape[1]):
        idx[ri,:]=n.arange(txlen,dtype=int)+ri

    mask[idx>=z.shape[1]]=0.0
    idx[idx>=z.shape[1]]=z.shape[1]-1

    max_rgs=[]
    max_dops=[]
    max_ss=[]

    max_rgs_aliased=[]
    max_dops_aliased=[]
    max_ss_aliased=[]

    ts=[]    
    S=n.zeros([z.shape[0],z.shape[1]],dtype=n.float32)
    D=n.zeros([z.shape[0],z.shape[1]],dtype=n.float32)
    
    S_aliased=n.zeros([z.shape[0],z.shape[1]],dtype=n.float32)
    D_aliased=n.zeros([z.shape[0],z.shape[1]],dtype=n.float32)

    freqvec=n.fft.fftfreq(fftfactor*txlen,d=1.0/sr)
    
    # 2*fr*v/c=df
    # => df*c/fr/2 = v
    
    # range-rante (m/s)
    rrvec=c.c*n.fft.fftfreq(fftfactor*txlen,d=1.0/sr)/mc.fradar/2.0
    rvec = mc.range_gate*n.arange(z.shape[1]) + o["m_range"]
#    rvec=(mfres["range_idx"]*mc.range_gate + o["m_range"])/1e3

    # Go through all IPPs
    for i in range(int(z.shape[0]-incoh_dec+1)):
#        print("%d/%d"%(i,z.shape[0]))
        MF[:,:]=0.0
        MF_aliased[:,:]=0.0        
        for k in range(incoh_dec): # incoh integration. use very little initially!
        # integrate incoherently
            for j in range(1):
                # range-doppler matched filter
                MF+=n.abs(n.fft.fft(mask*z[i+k,idx,j]*n.conj(codes[(i+k)%2]),txlen*fftfactor,axis=1))**2.0
                MF_aliased+=n.abs(n.fft.fft(mask*z[i+k,idx,j]*n.conj(codes[(i+k+1)%2]),txlen*fftfactor,axis=1))**2.0

        # find the peak range and doppler shift
        max_rg,max_dop=n.unravel_index(n.argmax(MF),MF.shape)
        # find the peak range and doppler shift for the range aliased return        
        max_rg_aliased,max_dop_aliased=n.unravel_index(n.argmax(MF_aliased),MF_aliased.shape)
        
        S[i,:]=n.max(MF,axis=1)
        S_aliased[i,:]=n.max(MF_aliased,axis=1)        

        D[i,:]=rrvec[n.argmax(MF,axis=1)]
        D_aliased[i,:]=rrvec[n.argmax(MF_aliased,axis=1)]
        
        max_rgs.append(max_rg)
        max_dops.append(max_dop)
        max_ss.append(S[i,max_rg])

        max_rgs_aliased.append(max_rg_aliased)
        max_dops_aliased.append(max_dop_aliased)
        max_ss_aliased.append(S_aliased[i,max_rg_aliased])

        ts.append(i)
        
    noise_floor=n.median(S)
    noise_floor_aliased=n.median(S_aliased)
    
    # convert to snr
    max_ss = (n.array(max_ss)-noise_floor)/noise_floor
    max_ss_aliased = (n.array(max_ss_aliased)-noise_floor_aliased)/noise_floor_aliased
    
    max_dops=n.array(max_dops,dtype=int)
    max_dops_aliased=n.array(max_dops_aliased,dtype=int)
    
    max_rr=rrvec[max_dops]
    max_rr_aliased=rrvec[max_dops_aliased]
    
    # convert to snr
    S=(S-noise_floor)/noise_floor

    # convert to snr
    S_aliased=(S_aliased-noise_floor_aliased)/noise_floor_aliased

    aliased=False
    # if the sum of all range aliased returns is larger than non aliased, then
    # determine this to be range-aliased
    if n.sum(max_ss_aliased) > n.sum(max_ss):
        aliased=True
        S=S_aliased
        D=D_aliased
        max_rgs=max_rgs_aliased
        max_dops=max_dops_aliased
        max_ss=max_ss_aliased
        max_rr=max_rr_aliased

    max_rgs=n.array(max_rgs,dtype=int)
    max_dops=n.array(max_dops,dtype=int)

    if False:
        plt.pcolormesh(n.transpose(D)/1e3,cmap="jet",vmin=0,vmax=73)
        plt.colorbar()
        plt.show()

    ts=n.array(ts)
    return({"snr_array":S,
            "range_idx":max_rgs,
            "doppler_idx": max_dops,
            "snr": max_ss,
            "mask":mask,
            "idx":idx,
            "range_rate":max_rr,
            "is_aliased":aliased,
            "time_idx":ts,
            "rvec":rvec,
            "rrvec":rrvec,
            "incoh_dec":incoh_dec,
            "range":rvec[max_rgs],
            "snr_limit":snr_limit})


def hr_range_dop_mf(z, o, mfres, incoh_dec=4):
    """
    range-doppler matched filter
    this'll give us the doppler to use for the matched filter, and the maximum range gate for each
    time step. used later for pulse-to-pulse doppler phase and for interferometry
    """
    print("high res")
    # for each range
    # code_interp is how much we need to interpolate
    # in order to match native sample rate
    # interp is the extra interpolation on top of that
    codes=mc.get_codes(interp=mc.code_interp*mc.interp)
    #
    sr=mc.sampling_rate*mc.interp
    txlen=mc.txlen*mc.interp
    nrg=z.shape[1]
    
    # indices
    idx=n.zeros([nrg,txlen],dtype=int)
    mask=n.zeros([nrg,txlen],dtype=n.complex64)
    mask[:,:]=1.0
    fftfactor=2#mc.fftfactor

    # range-Doppler matched filter output
    MF=n.zeros([nrg,txlen*fftfactor],dtype=n.float32)
    
    # code aliased range-Doppler matched filter output
    MF_aliased=n.zeros([nrg,txlen*fftfactor],dtype=n.float32)
    
    # this is what we select from the echoes
    for ri in range(z.shape[1]):
        idx[ri,:]=n.arange(txlen,dtype=int)+ri

    mask[idx>=z.shape[1]]=0.0
    idx[idx>=z.shape[1]]=z.shape[1]-1

    max_rgs=[]
    max_dops=[]
    max_ss=[]

    ts=[]    
    S=n.zeros([z.shape[0],z.shape[1]],dtype=n.float32)
    D=n.zeros([z.shape[0],z.shape[1]],dtype=n.float32)
    
    freqvec=n.fft.fftfreq(fftfactor*txlen,d=1.0/sr)
    
    # range-rante (m/s)
    rrvec=c.c*n.fft.fftfreq(fftfactor*txlen,d=1.0/sr)/mc.fradar/2.0
    rvec = (1.0/mc.interp)*mc.range_gate*n.arange(z.shape[1]) + o["m_range"]

    # Go through all IPPs with good snr
    for i in mfres["gidx"]:
#        print(i)
        MF[:,:]=0.0
        for k in range(incoh_dec): # incoh integration. use very little initially!
            # range-doppler matched filter
            MF+=n.abs(n.fft.fft(mask*z[i+k,idx,0]*n.conj(codes[(i+k)%2]),txlen*fftfactor,axis=1))**2.0

        # find the peak range and doppler shift
        max_rg,max_dop=n.unravel_index(n.argmax(MF),MF.shape)
        
        S[i,:]=n.max(MF,axis=1)

        D[i,:]=rrvec[n.argmax(MF,axis=1)]
        
        mfres["range"][i]=rvec[max_rg]

    return(mfres)



def xc(z, o, mfres, plot_xcrd=False):#max_dops, mask, idx, max_rgs, incoh_dec=8):
    # calculate cross-correlations for max range gates
    #    xcres = xc(z, mfres["doppler_idx"], mfres["mask"], mfres["idx"], mfres["range_idx"], incoh_dec=8)
    max_dops=mfres["doppler_idx"]
    mask=mfres["mask"]
    idx=mfres["idx"]
    max_rgs=mfres["range_idx"]
    incoh_dec=mfres["incoh_dec"]
    
    # interferometry setup
    x,y=mc.antenna_pos()

    fftfactor=mc.fftfactor
    codes=mc.get_codes()
    txlen=mc.txlen
    nrg=z.shape[1]
    
    pairs=mc.pairs
    n_xspec=len(pairs)
    n_points = len(max_rgs)
    zxc=n.zeros([n_points,n_xspec],dtype=n.complex64)
    zxc_bg=n.zeros([n_points,n_xspec],dtype=n.complex64)
    zxc_std=n.zeros([n_points,n_xspec],dtype=n.float32)    

    #rrvec=c.c*n.fft.fftfreq(fftfactor*txlen,d=1.0/sr)/mc.fradar/2.0    
    
    #X=n.zeros([txlen*fftfactor,nrg],dtype=n.complex64)        
#    print("xc")
    # calculate cross-correlations
    for i in range(len(max_rgs)):
#        print("%d/%d"%(i,len(max_rgs)))
        if mfres["ok"][i] < 0.1:
            #print("too low snr or velocity, skipping")
            zxc[i,:]=n.nan
            zxc_std[i,:]=n.nan            
            continue
        
        for pi in range(len(pairs)):

            pidx=pairs[pi]
            idx0=pidx[0]
            idx1=pidx[1]
            fxc=n.zeros([nrg,txlen*fftfactor],dtype=n.complex64)
            for k in range(incoh_dec):
                F0=n.fft.fft(mask*z[i+k,idx,idx0]*n.conj(codes[(i+k)%2]),txlen*fftfactor,axis=1)
                F1=n.fft.fft(mask*z[i+k,idx,idx1]*n.conj(codes[(i+k)%2]),txlen*fftfactor,axis=1)
                fxc += F0*n.conj(F1)#)[:,max_dops[i]]

            zxc[i,pi]=fxc[max_rgs[i],max_dops[i]]
            zxc_std[i,pi]=median_std(fxc)
            zxc_bg[i,pi]=n.median(fxc)

            
            if pi == 0 and plot_xcrd:
                plt.subplot(121)
                plt.pcolormesh(n.fft.fftshift(mfres["rrvec"]/1e3),
                               mfres["rvec"]/1e3,
                               n.fft.fftshift(n.angle(fxc),axes=1),vmin=-n.pi,vmax=n.pi,cmap="hsv")
                plt.xlabel("Range-rate (km/s)")
                plt.ylabel("Range (km)")
                plt.colorbar()
                plt.subplot(122)
                plt.pcolormesh(n.fft.fftshift(mfres["rrvec"]/1e3),
                               mfres["rvec"]/1e3,
                               n.fft.fftshift(n.abs(fxc),axes=1))
                plt.xlabel("Range-rate (km/s)")
                plt.ylabel("Range (km)")
                plt.colorbar()
                plt.tight_layout()
                plt.show()
    mfres["zxc"]=zxc
    mfres["zxc_bg"]=zxc_bg
    mfres["zxc_std"]=zxc_std
    mfres["pairs"]=pairs
    mfres["x"]=x
    mfres["y"]=y    
    return(mfres)
                


    
def slots_test(f,
               snr_limit=3,
               sr=0.5e6,
               incoh_dec=4,
               debug_plot=True,
               N=200):

#    print(f)
    postfix=re.search(".*/(.*.ud3)",f).group(1)
 #   print(postfix)
    
    ofname="%s/%s.h5"%(mc.opts.output_path,postfix)
    print(os.path.exists(ofname))
    print(mc.opts.reanalyze)
    
    if os.path.exists(ofname) and mc.opts.reanalyze == False:
        print("file %s already analyzed. skipping"%(ofname))
        return
    
    # A file contains an automatically detected high SNR coherent scatter echo
    # This is not necessarily a meteor head echo, but can also be e.g., a specular trail echo
    # or an echo from the turbulent trail plasma (non-specular trail echo)

    # these are the transmit codes
    codes=mc.get_codes()
    
    # read the data file
    # It contains a 2d array of data with time as a function of IPP and an echo vector for each IPP
    print("reading")    
    z,o=mc.read_ud3(fname=f)

    if o["mode_tag"] != "meso017":
        print("wrong mode. skipping.")
        return
    
    if (int(mc.sampling_rate) == 1000000) and (o["m_resolution"] != 150):
        print("The data has wrong sampling rate. f_s=%1.2f Hz, m_resolution=%d"%(mc.sampling_rate,o["m_resolution"]))
        return
    if (int(mc.sampling_rate) == 500000) and (o["m_resolution"] != 300):
        print("The data has wrong sampling rate. f_s=%1.2f Hz, m_resolution=%d"%(mc.sampling_rate,o["m_resolution"]))
        return
    
    
    if len(z)==0:
        print("problematic file %s"%(f))
        return
    print("read")

    # Do a range-Doppler matched filtering of the data for channel 0 (the full array)
    # detect if the echo is range aliased by also analyzing the aliased echo with the
    # second of the two complementary codes. Use the code that gives the highest SNR matched
    # filter output
    #return({"snr_array":S, "range_idx":max_rgs, "doppler_idx": max_dops, "snr": max_ss, "mask":mask, "idx":idx, "range_rate":max_rr,"is_aliased":aliased,"time_idx":ts})
    mfres=initial_range_dop_mf(z,o,incoh_dec=incoh_dec, snr_limit=snr_limit)
    
    if mfres["is_aliased"]:
        print("echo is range aliased. ignoring.")
        h = h5py.File(ofname,"w")
        h["aliased"]=True
        h.close()
        return
    
    # pulse-to-pulse doppler phase. this is used for measurement selection and accurate Doppler estimation
    mfres = pp_doppler_phase(z, o, mfres)

    # simple stupid selection of okay data points
    ok=n.zeros(z.shape[0])
    ok[:]=1.0
    bidx=n.where(mfres["snr"] < snr_limit)[0]
    ok[bidx]=0.0
    # too low velocity
    bidx=n.where(n.abs(n.angle(mfres["zpp"][0,:])) < 0.25)[0]
    ok[bidx]=0.0
    ok[(len(ok)-incoh_dec-2):len(ok)]=0.0

    gidx=n.where(ok > 0.1)[0]
    mfres["ok"]=ok
    mfres["gidx"]=gidx

    print("XC")
    mfres = xc(z, o, mfres)

    # if enough measurements, do interpolated range for higher resolution
    if len(gidx) > 4:
        print("HR range refinement")
        zi,oi=mc.read_ud3(fname=f,interp=mc.interp)
        mfres=hr_range_dop_mf(zi, oi, mfres, incoh_dec=incoh_dec)

    h = h5py.File(ofname,"w")
    h["t0"]=o["t0"]
    h["gidx"]=gidx
    h["t_idx"]=mfres["time_idx"]
    
    h["r_idx"]=mfres["range_idx"]
    h["r"]=mfres["range"]
    
    h["rvec"]=mfres["rvec"]
    h["rrvec"]=mfres["rrvec"]
    h["snr"]=mfres["snr"]
    h["snr_array"]=mfres["snr_array"]
    h["zpp"]=mfres["zpp"]
    h["zxc"]=mfres["zxc"]
    h["zxc_bg"]=mfres["zxc_bg"]    
    h["zxc_std"]=mfres["zxc_std"]
    h["pairs"]=mfres["pairs"]
    h["x"]=mfres["x"]
    h["y"]=mfres["y"]
    h["incoh_int"]=incoh_dec
    h.close()
    print("saved %s"%(ofname))
    
    if debug_plot:

        xlim=[n.min(mfres["time_idx"]*mc.ipp),n.max(mfres["time_idx"]*mc.ipp)]
        fig=plt.figure(figsize=(12,4))
        plt.subplot(231)
        plt.plot(mfres["time_idx"]*mc.ipp,mfres["snr"],".")
        plt.plot(mfres["time_idx"][gidx]*mc.ipp,mfres["snr"][gidx],".",color="green")
        plt.axhline(snr_limit,color="gray")                
        plt.xlim(xlim)
        
        plt.xlabel("Time (s)")
        plt.ylabel("SNR")
        
        plt.subplot(232)
        plt.plot(mfres["time_idx"]*mc.ipp,mfres["range"]/1e3,".")
        plt.plot(mfres["time_idx"][gidx]*mc.ipp, mfres["range"][gidx]/1e3,".",color="green")
        plt.xlim(xlim)        
        plt.xlabel("Time (s)")
        plt.ylabel("Range (km)")
        
        plt.subplot(233)
        ntl=len(mfres["time_idx"])
        for dpi in range(len(mc.doppler_pairs)):
            plt.plot(mfres["time_idx"]*mc.ipp, n.angle(mfres["zpp"][dpi,0:ntl]),".",label="%d,%d"%(mc.doppler_pairs[dpi][0],mc.doppler_pairs[dpi][1]))

        plt.axhline(0.25,color="gray")
        plt.axhline(-0.25,color="gray")        
        plt.xlim(xlim)        
        plt.legend()
        plt.xlabel("Time (s)")
        plt.ylabel("Doppler phase (rad)")

        
        plt.subplot(234)
        mfres["snr_array"][ mfres["snr_array"] < 0] = 1e-3
        plt.pcolormesh(n.arange(mfres["snr_array"].shape[0])*mc.ipp, (n.arange(o["m_gates"])*mc.range_gate+o["m_range"])/1e3,  n.transpose(10.0*n.log10(mfres["snr_array"])),vmin=0,vmax=30)
        plt.xlim(xlim)        
        plt.xlabel("Time (s)")
        plt.ylabel("Range (km)")

        plt.subplot(235)
        for i in range(mfres["zxc"].shape[1]):
            plt.plot(mfres["time_idx"]*mc.ipp,n.angle(mfres["zxc"][:,i])+n.pi*i,".")
        plt.xlim(xlim)
        plt.ylabel("Baseline phase (rad)")        
        plt.subplot(236)
        for i in range(mfres["zxc"].shape[1]):
            plt.plot(mfres["time_idx"]*mc.ipp,n.abs(mfres["zxc"][:,i])/n.abs(mfres["zxc_std"][:,i]),".")
#            plt.plot(n.abs(mfres["zxc_std"][i,:]),".")
        plt.xlabel("Time (s)")
        plt.xlim(xlim)        
        plt.ylabel("XC SNR")
        if len(gidx) > 5:
            img_fname="%s/%s_l0.png"%(mc.opts.output_path,postfix)
        else:
            img_fname="%s/%s_l0_bad.png"%(mc.opts.output_path,postfix)
        plt.tight_layout()
        plt.savefig(img_fname,dpi=300)
        plt.clf()        
        plt.close()
#       fig.close()
        print("saved %s"%(img_fname))
#        plt.show()
    return()


if __name__ == "__main__":
    if False:
        # just analyze some test cases.
        fl=["/data1/geminids/maarsy/GEMINIDS/20221212_023647112_event.ud3",
            "/data1/geminids/maarsy/GEMINIDS/20221212_000027554_event.ud3",
            "/data1/geminids/maarsy/GEMINIDS/20221212_000502142_event.ud3",
            "/data1/geminids/maarsy/GEMINIDS/20221212_002707808_event.ud3",
            "/data1/geminids/maarsy/GEMINIDS/20221212_003842936_event.ud3",
            "/data1/geminids/maarsy/GEMINIDS/20221212_005801200_event.ud3",
            "/data1/geminids/maarsy/GEMINIDS/20221212_011129196_event.ud3",
            "/data1/geminids/maarsy/GEMINIDS/20221212_012915974_event.ud3",
            "/data1/geminids/maarsy/GEMINIDS/20221212_021214752_event.ud3",
            "/data1/geminids/maarsy/GEMINIDS/20221212_025010212_event.ud3",
            "/data1/geminids/maarsy/GEMINIDS/20221212_032515792_event.ud3",
            "/data1/geminids/maarsy/GEMINIDS/20221212_050541196_event.ud3",
            "/data1/geminids/maarsy/GEMINIDS/20221212_052206360_event.ud3",
            "/data1/geminids/maarsy/GEMINIDS/20221212_055125774_event.ud3"]
    else:
        if mc.opts.fname != None:
            fl=[mc.opts.fname]
        else:
            # analyze all!
            # /data1/geminids/maarsy/GEMINIDS
            fl=glob.glob("%s/2*.ud3"%(mc.data_path))
        print(len(fl))
        fl.sort()

    for fi in range(rank, len(fl), size):
        f=fl[fi]
        try:
            slots_test(f)
        except:
            print("problem with file %s"%(f))
            traceback.print_exc()
