import numpy as n
import matplotlib.pyplot as plt

import maarsy_config as mc

def uv_coverage(x,y,pairs,N=1000):
        
    u=n.zeros(len(pairs))
    v=n.zeros(len(pairs))
    for pi in range(len(pairs)):
        u[pi]=x[pairs[pi][1]]-x[pairs[pi][0]]
        v[pi]=y[pairs[pi][1]]-y[pairs[pi][0]]

    urange=2*n.max([n.abs(n.max(u)),n.abs(n.min(u))])
    vrange=2*n.max([n.abs(n.max(v)),n.abs(n.min(v))])    
    uvrange=n.max([urange,vrange])
    du=uvrange/N
    uidx=n.array(n.round(u/du),dtype=int)
    vidx=n.array(n.round(v/du),dtype=int)
    uidx[uidx<0]=N+uidx[uidx<0]
    vidx[vidx<0]=N+vidx[vidx<0]    
 #   plt.plot(uidx,vidx,"x")
  #  plt.show()

    return(u,v,uidx,vidx)

# these are all the possible k-vectors that we allow
# mask provides allowed values. This is to avoid searching for
# aliased directions.
# If we have a priori information that indicate the meteor  is somehwere else,
# then center_l,center_m can be used to shift the search window elsewhere.
# you might need to increase maxdcos and N to allow for far off center measurement
def kvecs(N=400,maxdcos=0.3,k=2.0*n.pi/mc.lam,center_l=0.0,center_m=0.0):
    l=n.linspace(-maxdcos,maxdcos,num=N,dtype=n.float32)+center_l
    m=n.linspace(-maxdcos,maxdcos,num=N,dtype=n.float32)+center_m
    ll,mm=n.meshgrid(l,m)
    nn=n.real(n.sqrt(1-ll**2.0-mm**2.0))
    kvec_x = k*ll
    kvec_y = k*mm
    kvec_z = k*nn
    mask = n.sqrt((ll-center_l)**2.0+(mm-center_m)**2.0) <= maxdcos

#    plt.pcolormesh(ll,mm,mask*ll)
 #   plt.plot(center_l,center_m,"x",color="black")
  #  plt.show()
    
    # l,m are used to lookup the position
    return(kvec_x,kvec_y,l,m,mask)

def find_angle(u,v,S,kvec_x,kvec_y,l,m,mask=1.0):
#    if len(weights)==0:
 #       weights=n.repeat(1.0,len(u))

    meas = n.exp(1j*n.angle(S))

    MF = n.zeros(kvec_x.shape,dtype=n.complex64)
    for i in range(len(meas)):
        MF+=meas[i]*n.exp(-1j*(kvec_x*u[i] + kvec_y*v[i]))
    MF=MF*mask
    # Plotting MF can be very educational! pcolormesh(n.log10(MF))
        
    i,j=n.unravel_index(n.argmax(n.abs(MF)),kvec_x.shape)
    if False:
        plt.pcolormesh(n.abs(MF))
        plt.colorbar()
        plt.show()
    # meshgrid(l, m) produces arrays indexed as [m_index, l_index].
    return({"l":l[j],"m":m[i],"MF":n.abs(MF[i,j])/len(meas)})

if __name__ == "__main__":
    x,y=mc.antenna_pos()
    u,v,ui,vi=uv_coverage(x,y,mc.pairs,N=100)
    plt.plot(x,y,".")
    plt.show()
    
    plt.plot(u,v,".")
    plt.show()
