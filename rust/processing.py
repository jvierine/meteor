"""Streaming native matched-filter/correlation pipeline; original selection retained.

Decoded voltage I/O remains outside this module. FFTs and cross-correlations run
in Rust, including the exact selected range/Doppler and pulse-lag conventions.
"""
from collections import deque
import numpy as np
from .native import matched_filter,correlations


def measure_echo(z,codes,pairs,sampling_rate,minimum_range,radar_frequency=53.5e6,
                 incoh=4,fftfactor=32,snr_limit=3):
    z=np.asarray(z);codes=np.asarray(codes)
    if z.ndim!=3 or len(z)<incoh+5:raise ValueError("too few pulses")
    nf=codes.shape[1]*fftfactor;npulse,nr,_=z.shape;n=npulse-incoh+1
    # Only incoh FFT power frames are retained, not a whole-event FFT cube.
    maxima=np.zeros((2,npulse,nr));frequency=np.zeros((2,npulse,nr),int)
    rg=np.zeros((2,n),int);fd=np.zeros((2,n),int);peaks=np.zeros((2,n))
    for variant in range(2):
        queue=deque();total=np.zeros((nr,nf))
        for p in range(npulse):
            c=codes if (p+variant)%2==0 else codes[::-1]
            frame=matched_filter(z[p:p+1,:,:1],c,nf)[0,:,0,:]
            power=np.abs(frame)**2
            total+=power;queue.append(power)
            if len(queue)>incoh:total-=queue.popleft()
            if len(queue)==incoh:
                i=p-incoh+1
                # Roundoff can create negligible negative rolling sums.
                current=np.maximum(total,0.)
                maxima[variant,i]=current.max(axis=1)
                frequency[variant,i]=current.argmax(axis=1)
                r,d=np.unravel_index(np.argmax(current),current.shape)
                rg[variant,i]=r;fd[variant,i]=d;peaks[variant,i]=current[r,d]
    noise=np.median(maxima,axis=(1,2))
    if np.any(noise<=0):raise ValueError("nonpositive reference matched-filter noise floor")
    snr=(peaks-noise[:,None])/noise[:,None]
    variant=int(snr[1].sum()>snr[0].sum())
    rr=299792458.*np.fft.fftfreq(nf,d=1/sampling_rate)/radar_frequency/2
    rvec=minimum_range+299792458./sampling_rate/2*np.arange(nr)
    used_codes=codes if variant==0 else codes[::-1]
    xc,pp=correlations(z,used_codes,rg[variant],fd[variant],pairs,nf,incoh)
    keep=(snr[variant]>=snr_limit)&(np.abs(np.angle(pp[:n]))>=.25)
    keep[np.arange(n)>=npulse-incoh-2]=False
    xc[~keep]=np.nan
    return dict(snr_array=(maxima[variant]-noise[variant])/noise[variant],r_idx=rg[variant],
        r=rvec[rg[variant]],rrvec=rr,rvec=rvec,snr=snr[variant],t_idx=np.arange(n),
        zxc=xc.astype(np.complex64),zpp=pp[None].astype(np.complex64),pairs=np.asarray(pairs),
        gidx=np.flatnonzero(keep),is_aliased=bool(variant),incoh_int=incoh)
