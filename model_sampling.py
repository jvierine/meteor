import numpy as n
import matplotlib.pyplot as plt


import maarsy_config as mc
import scipy.signal.windows as sw


# 50 MHz sample-rate -> 0.5 MHz sample-rate
# use +/- 0.2 MHz cutoff for lpf of MAARSY
# I don't know what it actually is, but it most be close to this
upsample=200
up_sr=0.5*upsample
downsample=200
down_sr=up_sr/downsample
print(down_sr)
nsamps=int(n.round(2e-6*(1e6*down_sr)))
print(nsamps)

fc=1.5*0.5*down_sr*1e6
om_cutoff = 2*n.pi*fc/(up_sr*1e6)
m=n.arange(-1000,1000)+1e-6

lpf=sw.hann(len(m))*n.sin(om_cutoff*m)/(n.pi*m)

plt.figure(figsize=(16,6.4))
plt.subplot(121)
plt.plot(lpf)
plt.xlabel("Samples (%1.2f MHz)"%(up_sr))
plt.ylabel("Low-pass filter")
plt.subplot(122)
plt.plot(n.fft.fftshift(n.fft.fftfreq(len(lpf),d=1/(up_sr*1e6)))/1e6,10.0*n.log10(n.abs(n.fft.fftshift(n.fft.fft(lpf)))**2.0))
plt.axvline(-0.25,color="red")
plt.axvline(0.25,color="red")
plt.xlim([-0.6,0.6])
plt.ylim([-100,6])
plt.xlabel("Frequency (MHz)")
plt.ylabel("Magnitude response (dB)")
plt.tight_layout()
plt.savefig("memos/010-lpf.png")
plt.show()


codes=mc.get_codes()

c0=n.concatenate((n.zeros(len(codes[0])*upsample),n.repeat(codes[0],upsample),n.zeros(len(codes[0])*upsample))).real
c1=n.concatenate((n.zeros(len(codes[0])*upsample),n.repeat(codes[1],upsample),n.zeros(len(codes[0])*upsample))).real

c00=n.copy(c0)
c00=n.roll(c00,upsample)
nidx=int(len(c0)/downsample)
sample_idx=n.arange(nidx)*downsample
# go through all fractional delays
max_cc=n.zeros(2*upsample)
max_rg=n.zeros(2*upsample)
true_rg=n.arange(2*upsample)
S=n.zeros([nidx,2*upsample])
S2=n.zeros([nidx,2*upsample])
for i in range(2*upsample):
    c0r=n.roll(c0,i)
    c0rf=n.convolve(c0r,lpf,mode="same")
    samples=c0rf[sample_idx]

    cc=n.convolve(samples,n.repeat(codes[0][::-1],nsamps),mode="same")**2.0
    S[:,i]=cc
    max_cc[i]=n.max(cc)
    max_rg[i]=n.argmax(cc)    
    if False:
        plt.subplot(121)
        plt.plot(c0rf)
        plt.plot(c00)
        plt.subplot(122)
        plt.plot(samples)
        plt.show()

plt.pcolormesh(S)
plt.show()

dB=10.0*n.log10(max_cc)
dB=dB-n.max(dB)
plt.subplot(131)
#plt.plot(dB)
plt.plot(max_cc/n.max(max_cc))
plt.ylabel("MF power (dB)")
plt.subplot(132)

plt.plot(max_rg)
plt.plot(true_rg/upsample+25-0.5)
plt.ylabel("Range gate")

plt.subplot(133)

#plt.plot( 10.0*n.log10((1-n.abs(max_rg - (true_rg/upsample+25-0.5)))**2.0))
rg_distance=((1-n.abs(max_rg - (true_rg/upsample+25-0.5))))
a=0.35
plt.plot( (n.sin(0.5*n.pi*(rg_distance - 0.5)*2)**1.5+a)/(1+a))
plt.plot(max_cc/n.max(max_cc))
plt.ylabel("Model")
plt.show()

    





