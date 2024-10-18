import level2_keps as l2k
import numpy as n
import matplotlib.pyplot as plt
import h5py
import plot_keps_art as ka
import kep2cart as k2c
import scipy.constants as c
import showers_list as sl

from scipy.sparse import coo_matrix
import scipy.sparse.linalg as sll
import scipy.io as sio
import scipy.optimize as so

def fit_model(h):
    if n.max(h) == 0:
        return([0,0,0])
    hue = n.argmax(h)/len(h)
    phase=2.0*n.pi*n.arange(len(h))/len(h)
    peak_loc=n.argmax(h)
    phase_dist=n.angle(n.exp(1j*2.0*n.pi*peak_loc/len(h))*n.exp(-1j*phase))

    wgt=h

#    idx=n.where( (n.abs(phase_dist) > 0) & (n.abs(phase_dist) < n.pi/4))[0]
#    peak_
    
    sigma=n.sqrt(n.sum((wgt)*((phase_dist+2.0*n.pi*0.5/len(h))**2.0))/n.sum(wgt))
    sat=1-sigma/2.0/n.pi
    if sat<0:
        sat=0
    if sat>1:
        sat=1

    sat=1.0
    
    value = n.max(h)
    if False:
        plt.plot(value*n.exp(-0.5*phase_dist**2.0/sigma**2.0))
        plt.plot(h,".")
        plt.show()
    print(hue,sat,value)
    return(hue,sat,value)

    

def rgb_image2(MFm,
              ax0=[0,1],
              ax0label="",
              ax1=[0,1],
              ax1label="",              
              cax=[0,1],
              cblabel="par 3"):
    # x,y 0,1
    # color 2
#    MFm=n.max(MF,axis=marginalize)
#    print(MFm.shape)
    import matplotlib.colors as mc
    I=n.zeros([MFm.shape[0],MFm.shape[1],3],dtype=n.float32)
    for i in range(MFm.shape[0]):
        for j in range(MFm.shape[1]):
            dist=MFm[i,j,:]
            hv,sv,vv=fit_model(dist)
            I[i,j,:]=mc.hsv_to_rgb([hv,sv,vv])

    I[:,:,2]=n.log10(I[:,:,2]+1)
    I[:,:,2]=I[:,:,2]/n.max(I[:,:,2])
    
    Irgb=mc.hsv_to_rgb(I)
    plt.imshow(Irgb[::-1,:],aspect="auto",extent=[ax0[0],ax0[1],ax1[0],ax1[1]])
    plt.xlabel(ax0label)
    plt.ylabel(ax1label)    
    plt.scatter([-1,-1],[-1,-1],c=[cax[0],cax[1]],cmap="hsv")
    cb=plt.colorbar()
    cb.set_label(cblabel)
    plt.xlim(ax0)
    plt.ylim(ax1)
#    plt.tight_layout()
 #   plt.show()
#            plt.plot(dist)
 #           plt.show()
import matplotlib
def rgb_image(MFm,
               ax0=[0,1],
               ax0label="",
               ax1=[0,1],
               ax1label="",              
               cax=[0,1],
<<<<<<< HEAD
               peak_fraction=0.2,  # 1 = all 0 = only maximum
               cblabel="par 3",
               cmap=matplotlib.colormaps["hsv"],
               gain=10,
               maxv=None,
               autogain=True,
               ):
=======
               cblabel="par 3"):
>>>>>>> e25e6d6e3142bd2590d3f219d117b9bb061c1b97
    # x,y 0,1
    # color 2
#    MFm=n.max(MF,axis=marginalize)
#    print(MFm.shape)
    import matplotlib.colors as mc
    I=n.zeros([MFm.shape[0],MFm.shape[1],3],dtype=n.float32)
    if maxv == None:
        maxv=n.max(MFm)

    for i in range(MFm.shape[0]):
        for j in range(MFm.shape[1]):
            dist=MFm[i,j,:]
            hv=n.arange(len(dist))/len(dist)
  #          sv=n.repeat(1,len(dist))
            vv=dist/maxv
<<<<<<< HEAD
 #           B=n.array([hv,sv,vv])
            sort_idx=n.argsort(vv)[::-1]
            i1=n.min([int(len(vv)*peak_fraction),len(vv)])
            if i1==0:
                i1=1
            sort_idx=sort_idx[0:i1]
#            B=B[:,sort_idx]

            B=cmap(hv[sort_idx])[:,0:3]*vv[sort_idx][:,None]
            print(B.shape)
            I[i,j,:]=n.sum(B,axis=0)

    if autogain:
        I=gain*I/n.max(I)
    else:
        I=gain*I
=======
            B=n.array([hv,sv,vv])
            print(B.shape)
            
#            mc.hsv_to_rgb([hv,sv,vv])
            I[i,j,:]=n.sum(mc.hsv_to_rgb(B.T),axis=0)
            #I[i,j,:]=mc.hsv_to_rgb([hv,sv,vv])

    I=3*I/n.max(I)
>>>>>>> e25e6d6e3142bd2590d3f219d117b9bb061c1b97
    I[I>1]=1

    plt.imshow(I[::-1,:],aspect="auto",extent=[ax0[0],ax0[1],ax1[0],ax1[1]])
    plt.xlabel(ax0label)
    plt.ylabel(ax1label)    
    plt.scatter([-1,-1],[-1,-1],c=[cax[0],cax[1]],cmap=cmap)
    cb=plt.colorbar()
    cb.set_label(cblabel)
    plt.xlim(ax0)
    plt.ylim(ax1)
#    plt.tight_layout()
 #   plt.show()
#            plt.plot(dist)
 #           plt.show()

# theory matrix with individual weights for each pixel
def create_theory_matrix(I,sigma,alpha_x=0.1,alpha_y=0.1):
    n_x=I.shape[0]
    n_y=I.shape[1]
    n_pa=n_x*n_y
    row_idx=0

    rows = []
    cols = []
    data = []
    d = []
    
    # measurements
    for i in range(n_x):
        for j in range(n_x):
            rows.append(row_idx)
            cols.append(i*n_y + j)
            data.append(1.0/sigma[i,j])
            d.append(I[i,j]/sigma[i,j])
            row_idx+=1
            
    # laplacian regularization
    for i in range(1,n_x-1):
        for j in range(1,n_y-1):
            rows.append(row_idx)
            cols.append(i*n_y + j-1)
            data.append(alpha_x)
            
            rows.append(row_idx)
            cols.append(i*n_y + j)
            data.append(-2.0*alpha_x)
            
            rows.append(row_idx)
            cols.append(i*n_y + j+1)
            data.append(alpha_x)
            d.append(0.0)
            row_idx += 1

            rows.append(row_idx)
            cols.append((i-1)*n_y + j)
            data.append(alpha_y)
            
            rows.append(row_idx)
            cols.append(i*n_y + j)
            data.append(-2.0*alpha_y)
            
            rows.append(row_idx)
            cols.append((i+1)*n_y + j)
            data.append(alpha_y)
            d.append(0.0)
            row_idx += 1

    n_row=row_idx
    n_col=n_x*n_y
    # create a sparse theory matrix
    G=coo_matrix((data, (rows, cols)), shape=(n_row, n_col), dtype=n.float32)
    # return matrix and measurement
    return(G,d)

def lpf_img(I):

    n_x=I.shape[0]
    n_y=I.shape[1]
    sigma=n.zeros([n_x,n_y])

    # iterative renormalized least-squares
    sigma[:,:]=1.0
    for i in range(10):
        G,d=create_theory_matrix(I,sigma,alpha_x=100.0,alpha_y=100.0)
        i0=sll.lsqr(G,d)[0]
        i0.shape=(n_x,n_y)
        plt.subplot(121)
        plt.pcolormesh(n.log10(n.abs(i0)+1),vmin=0,vmax=3)
        plt.subplot(122)
        plt.pcolormesh(n.log10(n.abs(I)+1),vmin=0,vmax=3)
        plt.show()
        # iteratively increase sigma for outliers
        sigma=(n.abs(I-i0)+1.0)*0.05

    # star-field is the residuals
    stars=(I-i0)
    stars[stars<0]=0
    bg=i0
    
    # estimate background (smooth in x and y)
#    sigma=n.zeros([n_x,n_y])
 #   sigma[:,:]=1.0
  #  G,d=create_theory_matrix(i0,sigma,alpha_x=40.0,alpha_y=40.0)
   # i0bg=sll.lsqr(G,d)[0]
    #i0bg.shape=(n_x,n_y)
    return(i0,stars)


s=sl.iau_showers()

ho=h5py.File("meteor_search_mf.h5","r")
MF=ho["MF"][()]
pars=[]
for i in range(5):
    pars.append(ho["pars_%d"%(i)][()])
ho.close()

def saturated_colorimage():
    MFm=n.max(MF,axis=(0,1))
    print(MFm.shape)
    MFm2=n.moveaxis(MFm,[0,1,2],[2,1,0])
    MFm2=n.moveaxis(MFm2,[0,1],[1,0])
    rgb_image2(MFm2,
            ax0=[n.min(pars[4]),n.max(pars[4])],
            ax0label="Longitude of the ascending node (deg)",
            ax1=[n.min(pars[3]),n.max(pars[3])],
            ax1label="Argument of periapsis (deg)",          
            cax=[n.min(pars[2]),n.max(pars[2])],
            cblabel="Inclination (deg)")
    plt.show()


def animate_loan():
    for i in range(len(pars[4])-1):       
        maxv=n.max(MF)

        MFm=MF[:,:,:,:,i]
        MFm=n.max(MFm,axis=0)
        print(MFm.shape)
        MFm2=n.moveaxis(MFm,[0,1,2],[2,1,0])
        MFm2=n.moveaxis(MFm2,[0,1],[1,0])
        plt.figure(figsize=(16,9))
        rgb_image(MFm2,
                ax0=[n.min(pars[3]),n.max(pars[3])],
                ax0label="Angle of periapsis (deg)",
                ax1=[n.min(pars[2]),n.max(pars[2])],
                ax1label="Inclination (deg)",          
                cax=[n.min(pars[1]),n.max(pars[1])],
                cblabel="Eccentricity",
                cmap=matplotlib.colormaps["gist_rainbow"],
                gain=20,peak_fraction=1.0,maxv=maxv,autogain=False)
        plt.title(r"Longitude of the ascending node=%1.0f$^{\circ}$"%(pars[4][i]))
        plt.tight_layout()
        plt.savefig("mask-%06d.png"%(i))
        plt.close()
#        plt.show()

animate_loan()

plt.figure(figsize=(21,13))
plt.subplot(235)

MFm=n.max(MF,axis=(0,1))
print(MFm.shape)
MFm2=n.moveaxis(MFm,[0,1,2],[2,1,0])
MFm2=n.moveaxis(MFm2,[0,1],[1,0])

rgb_image(MFm2,
          ax0=[n.min(pars[4]),n.max(pars[4])],
          ax0label="Longitude of the ascending node (deg)",
          ax1=[n.min(pars[3]),n.max(pars[3])],
          ax1label="Argument of periapsis (deg)",          
          cax=[n.min(pars[2]),n.max(pars[2])],
          cblabel="Inclination (deg)")

plt.subplot(236)
MFm=n.max(MF,axis=(2,3))
print(MFm.shape)
MFm2=n.moveaxis(MFm,[0,1,2],[1,2,0])
MFm2=n.moveaxis(MFm2,[0,1],[1,0])

rgb_image(MFm2,
          ax0=[n.min(pars[4]),n.max(pars[4])],
          ax0label="Longitude of the ascending node (deg)",
          ax1=[n.min(pars[0]),n.max(pars[0])],
          ax1label="q (AU)",          
          cax=[n.min(pars[1]),n.max(pars[1])],
          cblabel="Eccentricity")
if False:
    MFm=n.max(MF,axis=(1,2))
    print(MFm.shape)
    MFm2=n.moveaxis(MFm,[0,1,2],[0,2,1])

    rgb_image(MFm2,
              ax0=[n.min(pars[4]),n.max(pars[4])],
              ax0label="Longitude of the ascending node (deg)",
              ax1=[n.min(pars[0]),n.max(pars[0])],
              ax1label="q (AU)",          
              cax=[n.min(pars[3]),n.max(pars[3])],
              cblabel="Argument of periapsis (deg)")

plt.subplot(234)
MFm=n.max(MF,axis=(0,1))
print(MFm.shape)
MFm2=n.moveaxis(MFm,[0,1,2],[0,1,2])

rgb_image(MFm2,
          ax0=[n.min(pars[3]),n.max(pars[3])],
          ax0label="Angle of periapsis (deg)",
          ax1=[n.min(pars[2]),n.max(pars[2])],
          ax1label="Inclination (deg)",          
          cax=[n.min(pars[4]),n.max(pars[4])],
          cblabel="Longitude of the ascending node (deg)")


plt.subplot(233)
MFm=n.max(MF,axis=(1,3))
print(MFm.shape)
MFm2=n.moveaxis(MFm,[0,1,2],[0,1,2])

rgb_image(MFm2,
          ax0=[n.min(pars[2]),n.max(pars[2])],
          ax0label="Inclination (deg)",
          ax1=[n.min(pars[0]),n.max(pars[0])],
          ax1label="Perihelion distance (AU)",          
          cax=[n.min(pars[4]),n.max(pars[4])],
          cblabel="Longitude of the ascending node (deg)")

plt.subplot(232)
MFm=n.max(MF,axis=(0,3))
print(MFm.shape)
MFm2=n.moveaxis(MFm,[0,1,2],[0,1,2])

rgb_image(MFm2,
          ax0=[n.min(pars[2]),n.max(pars[2])],
          ax0label="Inclination (deg)",
          ax1=[n.min(pars[1]),n.max(pars[1])],
          ax1label="Eccentricity",          
          cax=[n.min(pars[4]),n.max(pars[4])],
          cblabel="Longitude of the ascending node (deg)")

plt.subplot(231)
MFm=n.max(MF,axis=(0,1))
print(MFm.shape)
MFm2=n.moveaxis(MFm,[0,1,2],[0,2,1])

rgb_image(MFm2,
          ax0=[n.min(pars[4]),n.max(pars[4])],
          ax0label="Longitude of the ascending node (deg)",
          ax1=[n.min(pars[2]),n.max(pars[2])],
          ax1label="Inclination (deg)",          
          cax=[n.min(pars[3]),n.max(pars[3])],
          cblabel="Argument of periapsis (deg)")

plt.tight_layout()
plt.show()




#bg,peaks=lpf_img(MFm)

plt.figure(figsize=(21,13))
plt.subplot(231)
MFm=n.max(MF,axis=(0,1,3))
plt.pcolormesh(pars[4],pars[2],n.log10(MFm+1))

plt.xlabel(r"$\Omega$ (deg)")
plt.ylabel(r"$i$ (deg)")
cb=plt.colorbar()
cb.set_label(r"\log_{10}(\mathrm{count})")
plt.subplot(236)
MFm=n.max(MF,axis=(1,2,3))
plt.pcolormesh(pars[4],pars[0],n.log10(MFm+1))
plt.xlabel(r"$\Omega$ (deg)")
plt.ylabel(r"$q$ (AU)")
cb=plt.colorbar()
cb.set_label(r"\log_{10}(\mathrm{count})")
plt.subplot(232)
MFm=n.max(MF,axis=(0,3,4))
plt.pcolormesh(pars[2],pars[1],n.log10(MFm+1))
plt.xlabel(r"$i$ (deg)")
plt.ylabel(r"$e$")
#plt.colorbar()
cb=plt.colorbar()
cb.set_label(r"\log_{10}(\mathrm{count})")

plt.subplot(234)
MFm=n.max(MF,axis=(0,1,4))
plt.pcolormesh(pars[3],pars[2],n.log10(MFm+1))
plt.xlabel(r"$\omega$ (deg)")
plt.ylabel(r"$i$ (deg)")
#plt.colorbar()
cb=plt.colorbar()
cb.set_label(r"\log_{10}(\mathrm{count})")

plt.subplot(235)
MFm=n.max(MF,axis=(0,1,2))
plt.pcolormesh(pars[4],pars[3],n.log10(MFm+1))
plt.xlabel(r"$\Omega$ (deg)")
plt.ylabel(r"$\omega$ (deg)")
#plt.ylabel("aop")
cb=plt.colorbar()
cb.set_label(r"\log_{10}(\mathrm{count})")

plt.subplot(233)
MFm=n.max(MF,axis=(1,3,4))
plt.pcolormesh(pars[2],pars[0],n.log10(MFm+1))
plt.xlabel(r"$i$ (deg)")
plt.ylabel(r"$q$ (AU)")
cb=plt.colorbar()
cb.set_label(r"\log_{10}(\mathrm{count})")

#plt.xlabel("i")
#plt.ylabel("q")

#plt.colorbar()
plt.tight_layout()
plt.show()
exit(0)
#MFm=n.max(MF,axis=(0,1,3))

print(MF.shape)
shower_peaks=[]
for i in range(len(pars[0])-1):
    for j in range(len(pars[1])-1):
        for k in range(len(pars[3])-1):
            #            MFm=n.max(MF,axis=(0,1,3))
            peak_mf=n.max(MF[i,j,:,k,:])
            mfi=n.argmax(MF[i,j,:,k,:])
            ii,Omi=n.unravel_index(mfi,(MF.shape[2],MF.shape[4]))
            peak_inc=0.5*(pars[2][ii]+pars[2][ii+1])
            peak_Om=0.5*(pars[4][Omi]+pars[4][Omi+1])

            print(peak_mf)
            if peak_mf > 20:
                this_q=0.5*(pars[0][i]+pars[0][i+1])
                this_e=0.5*(pars[1][j]+pars[1][j+1])
                this_om=0.5*(pars[3][k]+pars[3][k+1])

                shower_peaks.append([this_q,this_e,peak_inc,this_om,peak_Om])
                if False:

                    idx=n.where( (n.abs(n.angle(n.exp(1j*n.pi*this_om/180)*n.exp(-1j*n.pi*s.om/180)))<n.pi*20/180) &
                                 (n.abs(this_q - s.q)<0.2) &
                                 (n.abs(this_e - s.e)<0.2))[0]

                    plt.pcolormesh(pars[4],pars[2],n.log10(MF[i,j,:,k,:]+1),cmap="plasma")
                    plt.title("q=%1.2f e=%1.2f om=%1.2f"%( this_q, this_e, this_om))
                    plt.plot(peak_Om,peak_inc,".",color="red")
                    for si in idx:
                        plt.plot(s.Om[si],s.inc[si],".")
                        plt.text(s.Om[si],s.inc[si],s.code[si],alpha=0.2)

                    plt.xlabel("Node")
                    plt.ylabel("i")
                    plt.colorbar()
                    plt.show()
shower_peaks=n.array(shower_peaks)
plt.scatter(shower_peaks[:,4],shower_peaks[:,2],c=shower_peaks[:,3],cmap="turbo")
plt.colorbar()
plt.show()

#MF2=n.copy(MF)



