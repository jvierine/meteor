import glob
import numpy as n
import matplotlib.pyplot as plt 
import h5py
import maarsy_config as mc

import matplotlib.font_manager
matplotlib.font_manager.findSystemFonts(fontpaths=None, fontext='ttf')
fpaths = matplotlib.font_manager.findSystemFonts()

#for i in fpaths:
 #   f = matplotlib.font_manager.get_font(i)
  #  print(f.family_name)

  #
  #
  # 

# in points - start with the body text size and play around
SMALL_SIZE = 9
MEDIUM_SIZE = 9
BIGGER_SIZE = 9

plt.rc('font', family="Nimbus Roman")
plt.rc('font', size=SMALL_SIZE)          # controls default text sizes
plt.rc('axes', titlesize=SMALL_SIZE)     # fontsize of the axes title
plt.rc('axes', labelsize=MEDIUM_SIZE)    # fontsize of the x and y labels
plt.rc('xtick', labelsize=SMALL_SIZE)    # fontsize of the tick labels
plt.rc('ytick', labelsize=SMALL_SIZE)    # fontsize of the tick labels
plt.rc('legend', fontsize=SMALL_SIZE)    # legend fontsize
plt.rc('figure', titlesize=BIGGER_SIZE)    


fl=glob.glob("%s/202312*.h5"%(mc.data_path))
fl.sort()

e_resid=n.array([])
n_resid=n.array([])
u_resid=n.array([])
a_resid=n.array([])
resid_snr=n.array([])

e_resid2=n.array([])
n_resid2=n.array([])
u_resid2=n.array([])
a_resid2=n.array([])
resid_snr2=n.array([])

for f in fl:
    h=h5py.File(f,"r")
    print(f)
    if "e_resid" in h.keys():
        if h["reso"][()] > 280:
            e_resid=n.concatenate( (e_resid, h["e_resid"][()]))
            n_resid=n.concatenate( (n_resid, h["n_resid"][()]))
            u_resid=n.concatenate( (u_resid, h["u_resid"][()]))
            a_resid=n.concatenate( (a_resid, h["a_resid"][()]))
            resid_snr=n.concatenate( (resid_snr, h["resid_snr"][()]))
        else:
            # high res
            e_resid2=n.concatenate( (e_resid2, h["e_resid"][()]))
            n_resid2=n.concatenate( (n_resid2, h["n_resid"][()]))
            u_resid2=n.concatenate( (u_resid2, h["u_resid"][()]))
            a_resid2=n.concatenate( (a_resid2, h["a_resid"][()]))
            resid_snr2=n.concatenate( (resid_snr2, h["resid_snr"][()]))

    h.close()


def plot_all(e_resid,n_resid,u_resid,a_resid,resid_snr,u_resid2,resid_snr2,fname="figs/resid_model.png",uplim=300):
    max_snr=40
    fig = plt.figure(figsize=(2*244/72, 1.5*244/72))
    
    plt.subplot(221)
    snr_dB=10.0*n.log10(n.concatenate((resid_snr,resid_snr)))
    eeres=n.concatenate((e_resid,n_resid))

    eh,ex,ey=n.histogram2d(10.0*n.log10(n.concatenate((resid_snr,resid_snr))),n.abs(eeres),bins=(n.linspace(5,max_snr,num=25),n.linspace(0,800,num=100)))
    e_model=[]
    e_snr=[]

    for si in range(eh.shape[0]):
        eh[si,:]=eh[si,:]/n.max(eh[si,:])
        idx=n.where( (snr_dB > ex[si]) & (snr_dB < ex[si+1]))[0]
        low,med,high=n.percentile(eeres[idx],[16,50,84])
        #e_model.append(n.std(e_resid[idx]))
        e_model.append(0.5*n.abs(low-med)+0.5*n.abs(high-med))
        #n.std(e_resid[idx]))
        e_snr.append(0.5*(ex[si]+ex[si+1]))

    plt.pcolormesh(ex,ey,eh.T)
    plt.plot(e_snr,e_model,color="red",linewidth=3,label="Error model")
    plt.legend()

    #plt.colorbar()

    #plt.hist2d(10.0*n.log10(resid_snr),e_resid,bins=(n.linspace(0,40,num=25),n.linspace(10,1000,num=100)))
    plt.xlabel("SNR (dB)")
    plt.ylabel("EW & NW residual (m)")
    plt.colorbar()
    #plt.title("East-West fit residuals")

    plt.subplot(222)

    snr_dB=10.0*n.log10(resid_snr)

    uh,ux,uy=n.histogram2d(10.0*n.log10(resid_snr),n.abs(u_resid),bins=(n.linspace(5,max_snr,num=25),n.linspace(0,300,num=100)))
    u_model=[]
    u_snr=[]

    for si in range(uh.shape[0]):
        uh[si,:]=uh[si,:]/n.max(uh[si,:])
        idx=n.where( (snr_dB > ux[si]) & (snr_dB < ux[si+1]))[0]
        low,med,high=n.percentile(u_resid[idx],[16,50,84])
        #e_model.append(n.std(e_resid[idx]))
        u_model.append(0.5*n.abs(low-med)+0.5*n.abs(high-med))

    # u_model.append(n.std(u_resid[idx]))
        u_snr.append(0.5*(ux[si]+ux[si+1]))

    plt.pcolormesh(ux,uy,uh.T)
    #plt.colorbar()
    plt.plot(u_snr,u_model,color="red",linewidth=3)

    plt.xlabel("SNR (dB)")
    plt.ylabel("0.5 MHz Up residual (m)")
    plt.colorbar()

    if False:
        nh,nx,ny=n.histogram2d(10.0*n.log10(resid_snr),n.abs(n_resid),bins=(n.linspace(5,max_snr,num=25),n.linspace(0,800,num=100)))
        n_model=[]
        n_snr=[]

        for si in range(nh.shape[0]):
            nh[si,:]=nh[si,:]/n.max(nh[si,:])
            idx=n.where( (snr_dB > nx[si]) & (snr_dB < nx[si+1]))[0]
            low,med,high=n.percentile(n_resid[idx],[16,50,84])
            #e_model.append(n.std(e_resid[idx]))
            n_model.append(0.5*n.abs(low-med)+0.5*n.abs(high-med))

            #n_model.append(n.std(n_resid[idx]))
            n_snr.append(0.5*(nx[si]+nx[si+1]))

        plt.pcolormesh(nx,ny,nh.T)
        plt.plot(e_snr,e_model,color="red",linewidth=3)

        plt.colorbar()
        ##print(nh.shape)
        #plt.pcolormesh()
        plt.xlabel("SNR (dB)")
        plt.ylabel("North-South residual (m)")
    #plt.colorbar()
    #plt.title("East-West fit residuals")
    plt.subplot(223)
    snr_dB2=10.0*n.log10(resid_snr2)

    #plt.hist2d(10.0*n.log10(resid_snr),u_resid,bins=(n.linspace(5,40,num=25),n.linspace(10,500,num=100)))
    uh,ux,uy=n.histogram2d(10.0*n.log10(resid_snr2),n.abs(u_resid2),bins=(n.linspace(5,max_snr,num=25),n.linspace(0,60,num=100)))
    u_model2=[]
    u_snr=[]

    for si in range(uh.shape[0]):
        uh[si,:]=uh[si,:]/n.max(uh[si,:])
        idx=n.where( (snr_dB2 > ux[si]) & (snr_dB2< ux[si+1]))[0]
        low,med,high=n.percentile(u_resid2[idx],[16,50,84])
        #e_model.append(n.std(e_resid[idx]))
        u_model2.append(0.5*n.abs(low-med)+0.5*n.abs(high-med))

    # u_model.append(n.std(u_resid[idx]))
        u_snr.append(0.5*(ux[si]+ux[si+1]))

    plt.pcolormesh(ux,uy,uh.T)
    #plt.colorbar()
    plt.plot(u_snr,u_model2,color="red",linewidth=3)

    plt.xlabel("SNR (dB)")
    plt.ylabel("1 MHz Up residual  (m)")
    plt.colorbar()

    plt.subplot(224)
    # 2*n.pi*2*f*v/3e8 = 2*n.pi*df (rad/s)
    # 1e-3*2*n.pi*2*f*v/3e8 = 2*n.pi*df*1e-3 (rad/ipp)
    # 1e-3*2*n.pi*2*f*v/3e8 = dph (rad/ipp)
    # 3e8*dph/1e-3/2/2/n.pi/53.5e6 = dv
    #
    #plt.hist2d(10.0*n.log10(resid_snr),a_resid,bins=(n.linspace(5,40,num=25),n.linspace(0,0.5,num=100)))

    ph2vel=3e8/1e-3/2/2/n.pi/53.5e6

    ah,ax,ay=n.histogram2d(10.0*n.log10(resid_snr),n.abs(ph2vel*a_resid),bins=(n.linspace(5,max_snr,num=25),n.linspace(0,150,num=100)))
    a_model=[]
    a_snr=[]

    for si in range(ah.shape[0]):
        ah[si,:]=ah[si,:]/n.max(ah[si,:])
        idx=n.where( (snr_dB > ax[si]) & (snr_dB < ax[si+1]))[0]
        low,med,high=n.percentile(a_resid[idx],[16,50,84])
        #e_model.append(n.std(e_resid[idx]))
        a_model.append(0.5*n.abs(low-med)+0.5*n.abs(high-med))
        #a_model.append(n.std(a_resid[idx]))
        a_snr.append(0.5*(ax[si]+ax[si+1]))

    plt.pcolormesh(ax,ay,ah.T)
    plt.ylim([0,150])
    plt.plot(a_snr,ph2vel*n.array(a_model),color="red",linewidth=3)

    plt.colorbar()
    plt.xlabel("SNR (dB)")
    plt.ylabel("Doppler residual (m/s)")
    plt.tight_layout()
    plt.savefig(fname,dpi=300,bbox_inches='tight')
    plt.show()
    ho=h5py.File("data/std_model.h5","w")
    ho["snr_dB"]=0.5*(ax[1:]+ax[:-1])
    ho["doppler_phase_std"]=a_model
    ho["horizontal_std"]=e_model
    ho["up_std_0.5MHz"]=u_model
    ho["up_std_1MHz"]=u_model2
    ho.close()


plot_all(e_resid,n_resid,u_resid,a_resid,resid_snr,u_resid2,resid_snr2,fname="figs/resid_model.png")


#plot_all(e_resid2,n_resid2,u_resid2,a_resid2,resid_snr2,fname="figs/resid_model_1mhz.png",uplim=60)
