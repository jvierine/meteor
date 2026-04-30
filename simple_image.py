#!/usr/bin/env python3
import maarsy_config as mc
import matplotlib
if not mc.opts.interactive:
    matplotlib.use('Agg')
else:
    print("interactive")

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

import maarsy_interferometry as mi
import traceback

import h5py
import os
import sys

comm = MPI.COMM_WORLD
size = comm.Get_size()
rank = comm.Get_rank()


def image_file(f):
    try:
        print(f)        
        h=h5py.File(f,"a")
    except:
        print("couldn't open %s"%(f))
        return
    if "pairs" not in h.keys():
        print("no xc data in file.")
        return
    if (mc.opts.reanalyze == False) and ("anemone_mf" in h.keys()):
        print("alreadying analyzed. skipping.")
        return

    # interferometry setup
    x,y=mc.antenna_pos()
        
    pairs=n.copy(h["pairs"][()])
    zxcs=n.copy(h["zxc"][()])
    snr=n.copy(h["snr"][()])        
    rvec=n.copy(h["rvec"][()])
    z_pp=n.copy(h["zpp"][()])        
    range_idx=n.copy(h["r_idx"][()])

    range_m=n.copy(h["r"][()])
    
    t_idx=n.copy(h["t_idx"][()])                
    rrvec=n.copy(h["rrvec"][()])                
    zxcs_bg=n.copy(h["zxc_bg"][()])        
    gidx=n.copy(h["gidx"][()])

    if len(gidx) < 5:
        print("not enough measurements. ignoring")
        return


    confs=[]

    # this indicates how many grid points we allocate in direction cosine space
    # for the angle of arrivals. less is fast, but gives worse resolution
    N=400
    # 0.305 is the maximum unambiguous angle for hexagons
    kvec_x,kvec_y,lv,mv,direction_mask=mi.kvecs(k=2.0*n.pi/mc.lam,N=N,maxdcos=0.305)
    img_grid_w={"kx":kvec_x,"ky":kvec_y,"lv":lv,"mv":mv,"direction_mask":direction_mask}


    
    
    # 0.105 is the maximum unambiguous angle for anomones
    # TBD: add optional user defined search center specification. 
    kvec_x_a,kvec_y_a,lv_a,mv_a,direction_mask_a=mi.kvecs(k=2.0*n.pi/mc.lam,N=N,maxdcos=0.105)
    img_grid_n={"kx":kvec_x_a,"ky":kvec_y_a,"lv":lv_a,"mv":mv_a,"direction_mask":direction_mask_a}        
    
    
    # hexagon
    confs.append({"name":"hexagon","pair_idx":[0,1,2],"grid":img_grid_w})
    # anemone triangle 1
    #        confs.append({"name":"a1","pair_idx":[3,7,12],"grid":img_grid_n})
    # anemone triangle 2
    #       confs.append({"name":"a2","pair_idx":[7,6,11],"grid":img_grid_n})
    # anemone triangle 3
    #      confs.append({"name":"a3","pair_idx":[11,10,4],"grid":img_grid_n})
    # anemone triangle 4
    #     confs.append({"name":"a4","pair_idx":[9,4,14],"grid":img_grid_n})
    # anemone triangle 5
    #    confs.append({"name":"a5","pair_idx":[8,3,13],"grid":img_grid_n})
    # all baselines
    confs.append({"name":"all","pair_idx":n.arange(3,24,dtype=n.int64),"grid":img_grid_n})


    for ci in range(len(confs)):
        confs[ci]["pairs"]=pairs[confs[ci]["pair_idx"],:]
        u,v,ui,vi=mi.uv_coverage(x,y,confs[ci]["pairs"],N=N)
        confs[ci]["u"]=u
        confs[ci]["v"]=v
        confs[ci]["l"]=[]
        confs[ci]["m"]=[]
        confs[ci]["n"]=[]
        confs[ci]["r"]=[]
        confs[ci]["MF"]=[]            

        
    # apply calibration here, so that I can play with calibration after the fact...
    for i in range(zxcs.shape[1]):
        # background subtraction (seems to not play any role, so not enabling it)
        # zxcs[:,i]=zxcs[:,i] - zxcs_bg[:,i]
        # apply phase cal
        zxcs[:,i]=zxcs[:,i]*n.exp(-1j*mc.phases_rad[mc.pairs[i][0]])*n.exp(1j*mc.phases_rad[mc.pairs[i][1]])

    # use hexagons to get a alias free, but noisy, position
    ci=0
    hex_l=[]
    hex_m=[]
    hex_mf=[]    
    for i in range(len(gidx)):
        g=confs[ci]["grid"]
        ires=mi.find_angle(confs[ci]["u"],
                           confs[ci]["v"],
                           zxcs[gidx[i],confs[ci]["pair_idx"]],
                           g["kx"],
                           g["ky"],
                           g["lv"],
                           g["mv"],
                           mask=g["direction_mask"])
        l=ires["l"]
        m=ires["m"]
        hex_l.append(l)
        hex_m.append(m)
        hex_mf.append(ires["MF"])
        
    hex_l=n.array(hex_l)
    hex_m=n.array(hex_m)
    hex_mf=n.array(hex_mf)
    
    center_l=n.real(n.sum(hex_mf*hex_l)/n.sum(hex_mf))
    center_m=n.real(n.sum(hex_mf*hex_m)/n.sum(hex_mf))

    
    kvec_x_a2,kvec_y_a2,lv_a2,mv_a2,direction_mask_a2=mi.kvecs(k=2.0*n.pi/mc.lam,N=N,maxdcos=0.105,center_l=center_l,center_m=center_m)

    a_l=[]
    a_m=[]
    a_mf=[]    
    for i in range(len(gidx)):
        ires=mi.find_angle(confs[1]["u"],
                           confs[1]["v"],
                           zxcs[gidx[i],confs[1]["pair_idx"]],
                           kvec_x_a2,
                           kvec_y_a2,
                           lv_a2,
                           mv_a2,
                           mask=direction_mask_a2)
        l=ires["l"]
        m=ires["m"]            
        a_l.append(l)
        a_m.append(m)
        a_mf.append(ires["MF"])
        
    a_l=n.array(a_l)
    a_m=n.array(a_m)
    a_mf=n.array(a_mf)


    # 
    kvec_x_a0,kvec_y_a0,lv_a0,mv_a0,direction_mask_a0=mi.kvecs(k=2.0*n.pi/mc.lam,N=N,maxdcos=0.105,center_l=0.0,center_m=0.0)

    a_l0=[]
    a_m0=[]
    a_mf0=[]    
    for i in range(len(gidx)):
        ires=mi.find_angle(confs[1]["u"],
                           confs[1]["v"],
                           zxcs[gidx[i],confs[1]["pair_idx"]],
                           kvec_x_a0,
                           kvec_y_a0,
                           lv_a0,
                           mv_a0,
                           mask=direction_mask_a0)
        l=ires["l"]
        m=ires["m"]            
        a_l0.append(l)
        a_m0.append(m)
        a_mf0.append(ires["MF"])
        
    a_l0=n.array(a_l0)
    a_m0=n.array(a_m0)
    a_mf0=n.array(a_mf0)

    
    plt.plot(hex_l,hex_m,"o",color="green",zorder=-99)
    plt.scatter(a_l,a_m,c=a_mf,vmin=0.7,vmax=1.0,cmap="plasma")
    plt.plot(a_l0,a_m0,".",color="black",zorder=99)    
    cb=plt.colorbar()
    cb.set_label("Match function")
    plt.plot([center_l],[center_m],"x",color="red")
    om=n.linspace(0,2*n.pi,num=100)
    plt.plot(0.105*n.cos(om)+center_l,0.105*n.sin(om)+center_m)
    plt.plot(0.105*n.cos(om),0.105*n.sin(om))
    plt.plot(0.305*n.cos(om),0.305*n.sin(om))
    plt.grid()
    plt.xlim([-0.4,0.4])
    plt.ylim([-0.4,0.4])    
    plt.show()
        
        
    for i in range(len(gidx)):
        #            print("%d/%d"%(i,len(gidx)))
        # for each baseline configuration, perform imaging
        for ci in range(len(confs)):
            g=confs[ci]["grid"]
            ires=mi.find_angle(confs[ci]["u"],
                              confs[ci]["v"],
                              zxcs[gidx[i],confs[ci]["pair_idx"]],
                              g["kx"],
                              g["ky"],
                              g["lv"],
                              g["mv"],
                              mask=g["direction_mask"])
            l=ires["l"]
            m=ires["m"]            

            confs[ci]["l"].append(l)
            confs[ci]["m"].append(m)
            confs[ci]["n"].append(n.sqrt(1.0-l**2.0-m**2.0))
            confs[ci]["r"].append(range_m[gidx[i]])
            confs[ci]["MF"].append(ires["MF"])

    fig,((ax,ax1,ax1r),(ax2,ax3,ax2r))=plt.subplots(2,3,figsize=(12,6))
    #for ci in range(len(confs)):
    ax.plot(confs[0]["l"],confs[0]["m"],".",label="hex",color="orange",zorder=1)
    
    ax.scatter(confs[1]["l"],confs[1]["m"],c=10.0*n.log10(snr[gidx]),zorder=2,s=4)
        


    om=n.linspace(0,2*n.pi,num=200)
    ax.plot(n.cos(om),n.sin(om),color="gray")
    # anemone aliasing
    ax.plot(0.11*n.cos(om),0.105*n.sin(om),color="gray",label="anomony unambiguous")
    # hexagon aliasing
    ax.plot(0.3*n.cos(om),0.31*n.sin(om),color="gray",label="hexagon unambiguous")
    # tx main lobe
    ax.plot(0.082*n.cos(om),0.082*n.sin(om),color="red",label="transmit main lobe")                
    ax.set_xlim([-0.35,0.35])
    ax.set_ylim([-0.35,0.35])
    ax.set_aspect("equal")
    
    #ax1r.scatter(confs[1]["l"],confs[1]["m"],c=10.0*n.log10(snr[gidx]),zorder=2,s=4)
    ax1r.scatter(confs[1]["l"],confs[1]["m"],c=confs[1]["MF"],zorder=2,s=4)

    confs[1]["MF"]=n.array(confs[1]["MF"])
    bidx = n.where(confs[1]["MF"] < 0.9)[0]
    gidx_this = n.where(confs[1]["MF"] >= 0.9)[0]    

    # removing measurements with low mf 
    gidx2=n.setdiff1d(gidx,gidx[bidx])
    del(h["gidx"])
    h["gidx"]=gidx2

    
    ax1r.set_title("MF_a %1.2f(%1.2f) MF_h %1.2f"%(n.mean(n.real(confs[1]["MF"])),n.min(n.real(confs[1]["MF"])),n.mean(n.real(confs[0]["MF"]))))
    ax1r.set_aspect("equal")
    ax1r.plot(0.11*n.cos(om),0.105*n.sin(om),color="gray",label="anomony unambiguous")        
    ax1r.plot(0.082*n.cos(om),0.082*n.sin(om),color="red",label="transmit main lobe")                 
    ax1r.set_xlim([-0.11,0.11])
    ax1r.set_ylim([-0.11,0.11])
    
    
    lv=n.array(confs[1]["l"])
    mv=n.array(confs[1]["m"])
    nv=n.array(confs[1]["n"])
    rv=n.array(confs[1]["r"])
    ax2.plot(lv*rv/1e3,nv*rv/1e3,".")
    ax2.plot(lv[bidx]*rv[bidx]/1e3,nv[bidx]*rv[bidx]/1e3,".",color="red")
    ax2.set_xlabel("East-West (km)")
    ax2.set_ylabel("Up (km)")
    
    ax1.plot(mv*rv/1e3,nv*rv/1e3,".")
    ax1.plot(mv[bidx]*rv[bidx]/1e3,nv[bidx]*rv[bidx]/1e3,".",color="red")    
    ax1.set_xlabel("North-South (km)")
    ax1.set_ylabel("Up (km)")
    
    ax3.plot(t_idx[gidx]*mc.ipp,nv*rv/1e3,".")
    ax3.set_xlabel("Time (s)")
    ax3.set_ylabel("Up (km)")

    ax3.plot(t_idx[gidx][bidx]*mc.ipp,nv[bidx]*rv[bidx]/1e3,".",color="red")
#    ax3.set_xlabel("Time (s)")
 #   ax3.set_ylabel("Up (km)")

    for dpi in range(len(mc.doppler_pairs)):
        ax2r.plot(t_idx[gidx]*mc.ipp,n.angle(z_pp[dpi,gidx]),".",label="%d,%d"%(mc.doppler_pairs[dpi][0],mc.doppler_pairs[dpi][1]))
    ax2r.set_xlabel("Time (s)")
    ax2r.set_ylabel("Doppler phase")
    
    plt.tight_layout()

    if mc.opts.interactive:
        plt.show()
    else:
        plt.savefig("%s_img.png"%(f))
        plt.close()
        plt.clf()

    # store result
    try:
        if "pos_e" in h.keys():
            del h["pos_e"]
        if "pos_n" in h.keys():
            del h["pos_n"]
        if "pos_u" in h.keys():
            del h["pos_u"]
            
        h["pos_e"]=lv[gidx_this]*rv[gidx_this]
        h["pos_n"]=mv[gidx_this]*rv[gidx_this]
        h["pos_u"]=nv[gidx_this]*rv[gidx_this]
    except:
        traceback.print_exc()
        print("couldn't set positions")            
        pass
    try:
        if "rv" in h.keys():
            del h["rv"]
        h["rv"]=rv[gidx_this]
    except:
        traceback.print_exc()        
        print("couldn't set positions")
        pass

    try:
        if "hex_l" in h.keys():
            del h["hex_l"]
        if "hex_m" in h.keys():
            del h["hex_m"]
        if "hex_n" in h.keys():
            del h["hex_n"]
        h["hex_l"]=n.array(confs[0]["l"])[gidx_this]
        h["hex_m"]=n.array(confs[0]["m"])[gidx_this]
        h["hex_n"]=n.array(confs[0]["n"])[gidx_this]
    except:
        traceback.print_exc()        
        print("couldn't set hex")
        
    try:
        if "anemone_l" in h.keys():
            del h["anemone_l"]
        if "anemone_m" in h.keys():
            del h["anemone_m"]
        if "anemone_n" in h.keys():
            del h["anemone_n"]

        if "anemone_mf" in h.keys():
            del h["anemone_mf"]
            
        h["anemone_mf"]=n.array(confs[1]["MF"])[gidx_this]       
        h["anemone_l"]=n.array(confs[1]["l"])[gidx_this]
        h["anemone_m"]=n.array(confs[1]["m"])[gidx_this]
        h["anemone_n"]=n.array(confs[1]["n"])[gidx_this]
    except:
        traceback.print_exc()        
        print("couldn't set anemone")
        pass
        
        
    h.close()                
        


        
        
if __name__ == "__main__":

    #    if len(sys.argv) == 2:
 #       print(sys.argv[1])
  #      fl=[sys.argv[1]]
   # else:
    #    fl=glob.glob("/data1/geminids/maarsy/GEMINIDS/2*.h5")
        
#    for f in fl:
 #       image_file(f)
    if mc.opts.fname != None:
        fl=[mc.opts.fname]
    else:
        # analyze all!
        # /data1/geminids/maarsy/GEMINIDS
        fl=glob.glob("%s/2*.h5"%(mc.data_path))
        print(len(fl))
        fl.sort()

    for fi in range(rank, len(fl), size):
        f=fl[fi]
        print(f)
        image_file(f)

