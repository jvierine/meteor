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
import os


comm = MPI.COMM_WORLD
size = comm.Get_size()
rank = comm.Get_rank()



if __name__ == "__main__":
    fl=glob.glob("/data1/geminids/maarsy/GEMINIDS/2*.h5")
    for f in fl:
        h=h5py.File(f,"r")
        if "pairs" not in h.keys():
            print("wrong type of file")
            continue
        print(f)
        print(h.keys())


        # interferometry setup
        x,y=mc.antenna_pos()
        
        pairs=h["pairs"][()]
        pairs_lr = pairs[0:3,:]
        pairs_hr = pairs[4:pairs.shape[0],:]     
        print(pairs_lr)

        N=1000
        u_lr,v_lr,ui,vi=mi.uv_coverage(x,y,pairs_lr,N=N)

        u,v,ui,vi=mi.uv_coverage(x,y,pairs_hr,N=N)
        
        # 0.305 is the maximum unambiguous angle for hexagons
        kvec_x,kvec_y,lv,mv,direction_mask=mi.kvecs(k=2.0*n.pi/mc.lam,N=N,maxdcos=0.305)
        print(kvec_x.shape)
        print(kvec_y.shape)

        zxcs=n.copy(h["zxc"][()])
        # apply calibration
        for i in range(zxcs.shape[1]):
            zxcs[:,i]=zxcs[:,i]*n.exp(-1j*(mc.phases_rad[mc.pairs[i][0]]-mc.phases_rad[mc.pairs[i][1]]))
        
        gidx=h["gidx"][()]
        print(gidx)
        ls=[]
        ms=[]
        l_lrs=[]
        m_lrs=[]
        for i in range(len(gidx)):
            print(zxcs.shape)
            print(zxcs[gidx[i],:])
            l_lr,m_lr=mi.find_angle(u_lr,v_lr,zxcs[gidx[i],0:3],kvec_x,kvec_y,lv,mv,mask=direction_mask)
            l,m=mi.find_angle(u,v,zxcs[gidx[i],4:zxcs.shape[1]],kvec_x,kvec_y,lv,mv,mask=direction_mask)            
            ls.append(l)
            ms.append(m)
            l_lrs.append(l_lr)
            m_lrs.append(m_lr)

        fig,ax=plt.subplots(1,1)
        ax.plot(ls,ms,".",label="anemony")
        ax.plot(l_lrs,m_lrs,".",label="hexagon")        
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
        plt.legend()
        plt.show()
        
        h.close()


        
        
