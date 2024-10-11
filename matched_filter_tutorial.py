#!/usr/bin/env python3

import matplotlib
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
# run as follows:
#
# python3 matched_filter_tutorial.py -d /mnt/data/juha/maarsy/2020/12/
#
# All the MAARSY data is under /mnt/data/juha/maarsy/YYYY/MM
# where YYYY is year and MM is month
#
print(mc.data_path)
fl=glob.glob("%s/2*.ud3"%(mc.data_path))
print(len(fl))
fl.sort()

def plot_file(f):
    # z is complex raw voltage for 16 channels (antenna subsets)
    # o is a bunch of configuration info (range resolution, lowest range gate...)
    # 
    # number of interpulse periods = z.shape[0]
    # 
    # number of range gates = z.shape[1]
    #
    # number of channels = z.shape[2]
    # See antenna channels in figure:
    # ./cal/maarsy_rxalloc_meso017.png
    # 
    z,o=mc.read_ud3(fname=f)
    #
    # show the data format
    print(z.shape)
    print(z.dtype)

    # 1 ms ipp
    t_ipp = n.arange(z.shape[0])*1e-3
    # 300 meter range gate
    ranges = n.arange(z.shape[1])*2e-6*c.c/2.0/1e3 + o["m_range"]/1e3

    codes=mc.get_codes()
    code_length=len(codes[0])
    n_codes=len(codes)
    print(codes)

    # Doppler shifts evaluated by FFT
    f_k = n.fft.fftfreq(512,d=1/500e3)

    # range-Doppler matched filter output
    # maximum Doppler for each IPP and range
    mf = n.zeros([z.shape[0],z.shape[1]-16])

    # best doppler shift for each IPP and range
    peak_doppler = n.zeros([z.shape[0],z.shape[1]-16])
    
    # How does gmf become DFT (FFT)?
    # to analyze the data, we for loop
    # for all interpulse periods:
    chi=0
    for i in range(z.shape[0]):
        print("%d/%d"%(i,z.shape[0]))
        if False:
            # look channel 0 raw comple echo
            plt.plot(z[i,:,chi].real)
            plt.plot(z[i,:,chi].imag)
            plt.show()

        # what code was transmitter for this IPP
        # assume no range aliasing
        this_code = codes[i%2]
        # aliased_code = codes[(i-1)%(2)]
        
        # for each range gate, calculate
        # maximum range-Doppler matched filter output
        for ri in range(z.shape[1]-16):
            # sr = 0.5 MHz
            # bit length = 2 \mu s
            # code length = 16 bits = 32 \mu s
            echo = z[i,(ri):(ri+code_length),chi]

            # remove the code phase for range ri
            # what we have left is V_0 e^{i\omega_0 t} if length 16 samples (code length)
            decoded = echo*n.conj(this_code)

            # evaluate \sum_{t=0}^{16-1} V_0 e^{i \omega_0 t} e^{-i \omega_k t}
            # for \omega_k = 2\pi k/N
            # N = 512
            # doppler shifts in Hz:
            F = n.fft.fft(decoded,512)
            # power 
            P=F*n.conj(F)
            # peak power (best matching Doppler shift for this range gate)
            di=n.argmax(P)
            mf[i,ri] = P[di]
            peak_doppler[i,ri]=f_k[di]

    # time of each interpulse period
    # 1e-3 is IPP
    t_slow = n.arange(z.shape[0])*1e-3
    # m_range is the first range gate in km
    # round-trip time
    range_vector = n.arange(z.shape[1]-16)*2e-6*3e8/2/1e3 + o["m_range"]/1e3
    plt.pcolormesh(t_slow,range_vector,10.0*n.log10(mf.T))
    plt.xlabel("Time (s)")
    plt.ylabel("Range (km)")
    plt.colorbar()
    plt.show()
            
            
            
        
    

    if False:
        # plot the phase difference between channels 2 and 3 of the raw undecoded echoes
        plt.pcolormesh(t_ipp,ranges,n.angle(z[:,:,1].T*n.conj(z[:,:,2].T)),cmap="hsv")
        plt.xlabel("Time (s)")
        plt.ylabel("Range (km)")
        plt.colorbar()
        plt.show()

    

for fi in range(len(fl)):
    f=fl[fi]
    print(f)
    plot_file(f)

