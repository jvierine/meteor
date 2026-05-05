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
from mpi4py import MPI
import h5py

import maarsy_interferometry as mi
from select_user_defined_region import load_polygon, user_region_mask_for_gidx
import traceback

comm = MPI.COMM_WORLD
size = comm.Get_size()
rank = comm.Get_rank()


def image_grid(N, maxdcos, center_l=0.0, center_m=0.0):
    kvec_x,kvec_y,lv,mv,direction_mask=mi.kvecs(k=2.0*n.pi/mc.lam,
                                                 N=N,
                                                 maxdcos=maxdcos,
                                                 center_l=center_l,
                                                 center_m=center_m)
    return {"kx":kvec_x,
            "ky":kvec_y,
            "lv":lv,
            "mv":mv,
            "direction_mask":direction_mask}


def run_imaging(conf, zxcs, gidx, range_m):
    for i in range(len(gidx)):
        g=conf["grid"]
        ires=mi.find_angle(conf["u"],
                           conf["v"],
                           zxcs[gidx[i],conf["pair_idx"]],
                           g["kx"],
                           g["ky"],
                           g["lv"],
                           g["mv"],
                           mask=g["direction_mask"])
        l=ires["l"]
        m=ires["m"]

        conf["l"].append(l)
        conf["m"].append(m)
        conf["n"].append(n.sqrt(1.0-l**2.0-m**2.0))
        conf["r"].append(range_m[gidx[i]])
        conf["MF"].append(ires["MF"])


def weighted_center(lv, mv, mf):
    mf=n.real(n.array(mf))
    lv=n.real(n.array(lv))
    mv=n.real(n.array(mv))
    weight_sum=n.sum(mf)
    if weight_sum == 0:
        return 0.0,0.0
    return n.sum(mf*lv)/weight_sum,n.sum(mf*mv)/weight_sum


def plot_user_region_points(ax, x, y, user_region_good, markersize=4, zorder=3):
    good = user_region_good
    bad = n.logical_not(user_region_good)
    ax.plot(x[good], y[good], ".", color="green", markersize=markersize,
            label="user selected", zorder=zorder)
    ax.plot(x[bad], y[bad], ".", color="red", markersize=markersize,
            label="user rejected", zorder=zorder)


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
    z_pp=n.copy(h["zpp"][()])

    range_m=n.copy(h["r"][()])

    t_idx=n.copy(h["t_idx"][()])
    gidx=n.copy(h["gidx"][()])

    if len(gidx) < 5:
        print("not enough measurements. ignoring")
        return

    user_region_good = None
    user_region_polygon = load_polygon(h)
    if user_region_polygon is not None and len(user_region_polygon) >= 3:
        user_region_good = user_region_mask_for_gidx(h, gidx=gidx, ipp=mc.ipp)
        print("user defined range-time region keeps %d/%d measurements" %
              (n.count_nonzero(user_region_good), len(user_region_good)))


    # this indicates how many grid points we allocate in direction cosine space
    # for the angle of arrivals. less is fast, but gives worse resolution
    N=400
    hex_maxdcos=0.305
    anemone_maxdcos=0.105
    confs=[{"name":"hexagon","pair_idx":[0,1,2],"grid":image_grid(N,hex_maxdcos)},
           {"name":"all","pair_idx":n.arange(3,24,dtype=n.int64),"grid":image_grid(N,anemone_maxdcos)}]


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
        # apply phase cal
        zxcs[:,i]=zxcs[:,i]*n.exp(-1j*mc.phases_rad[mc.pairs[i][0]])*n.exp(1j*mc.phases_rad[mc.pairs[i][1]])

    run_imaging(confs[0], zxcs, gidx, range_m)

    center_l=0.0
    center_m=0.0
    if mc.opts.hex_center_anemone:
        center_l,center_m=weighted_center(confs[0]["l"],confs[0]["m"],confs[0]["MF"])
        print("hexagon-centered anemone search: l=%1.4f m=%1.4f"%(center_l,center_m))
        confs[1]["grid"]=image_grid(N,anemone_maxdcos,center_l=center_l,center_m=center_m)

    run_imaging(confs[1], zxcs, gidx, range_m)

    confs[1]["MF"]=n.array(confs[1]["MF"])
    bidx = n.where(confs[1]["MF"] < 0.9)[0]
    gidx_this = n.where(confs[1]["MF"] >= 0.9)[0]

    # removing measurements with low mf
    gidx2=n.setdiff1d(gidx,gidx[bidx])
    del(h["gidx"])
    h["gidx"]=gidx2

    lv=n.array(confs[1]["l"])
    mv=n.array(confs[1]["m"])
    nv=n.array(confs[1]["n"])
    rv=n.array(confs[1]["r"])
    # further stages of the processing chain rely  on
    # l and m being flipped. retain this flip. we needed to
    # use the correct convention to allow interferometry re-centering to work correctly.
    legacy_lv=mv
    legacy_mv=lv

    hex_legacy_l=n.array(confs[0]["m"])
    hex_legacy_m=n.array(confs[0]["l"])

    if mc.opts.verbose:
        fig,((ax,ax1,ax1r),(ax2,ax3,ax2r))=plt.subplots(2,3,figsize=(12,6))
        ax.plot(hex_legacy_l,hex_legacy_m,".",label="hex",color="orange",zorder=1)
        if user_region_good is None:
            ax.scatter(legacy_lv,legacy_mv,c=10.0*n.log10(snr[gidx]),zorder=2,s=4)
        else:
            plot_user_region_points(ax, legacy_lv, legacy_mv, user_region_good)

        om=n.linspace(0,2*n.pi,num=200)
        ax.plot(n.cos(om),n.sin(om),color="gray")
        ax.plot(anemone_maxdcos*n.cos(om)+center_m,
                anemone_maxdcos*n.sin(om)+center_l,
                color="gray",
                label="anemone unambiguous")
        ax.plot(hex_maxdcos*n.cos(om),hex_maxdcos*n.sin(om),color="gray",label="hexagon unambiguous")
        ax.plot(0.082*n.cos(om),0.082*n.sin(om),color="red",label="transmit main lobe")
        ax.set_xlim([-0.35,0.35])
        ax.set_ylim([-0.35,0.35])
        ax.set_aspect("equal")

        if user_region_good is None:
            ax1r.scatter(legacy_lv,legacy_mv,c=confs[1]["MF"],zorder=2,s=4)
        else:
            plot_user_region_points(ax1r, legacy_lv, legacy_mv, user_region_good)
        ax1r.set_title("MF_a %1.2f(%1.2f) MF_h %1.2f"%(n.mean(n.real(confs[1]["MF"])),n.min(n.real(confs[1]["MF"])),n.mean(n.real(confs[0]["MF"]))))
        ax1r.set_aspect("equal")
        ax1r.plot(anemone_maxdcos*n.cos(om)+center_m,
                  anemone_maxdcos*n.sin(om)+center_l,
                  color="gray",
                  label="anemone unambiguous")
        ax1r.plot(0.082*n.cos(om),0.082*n.sin(om),color="red",label="transmit main lobe")
        ax1r.set_xlim([center_m-anemone_maxdcos,center_m+anemone_maxdcos])
        ax1r.set_ylim([center_l-anemone_maxdcos,center_l+anemone_maxdcos])

        if user_region_good is None:
            ax2.plot(legacy_lv*rv/1e3,nv*rv/1e3,".")
            ax2.plot(legacy_lv[bidx]*rv[bidx]/1e3,nv[bidx]*rv[bidx]/1e3,".",color="red")
        else:
            plot_user_region_points(ax2, legacy_lv*rv/1e3, nv*rv/1e3, user_region_good)
        ax2.set_xlabel("East-West (km)")
        ax2.set_ylabel("Up (km)")

        if user_region_good is None:
            ax1.plot(legacy_mv*rv/1e3,nv*rv/1e3,".")
            ax1.plot(legacy_mv[bidx]*rv[bidx]/1e3,nv[bidx]*rv[bidx]/1e3,".",color="red")
        else:
            plot_user_region_points(ax1, legacy_mv*rv/1e3, nv*rv/1e3, user_region_good)
        ax1.set_xlabel("North-South (km)")
        ax1.set_ylabel("Up (km)")

        if user_region_good is None:
            ax3.plot(t_idx[gidx]*mc.ipp,nv*rv/1e3,".")
        else:
            plot_user_region_points(ax3, t_idx[gidx]*mc.ipp, nv*rv/1e3, user_region_good)
        ax3.set_xlabel("Time (s)")
        ax3.set_ylabel("Up (km)")
        if user_region_good is None:
            ax3.plot(t_idx[gidx][bidx]*mc.ipp,nv[bidx]*rv[bidx]/1e3,".",color="red")

        for dpi in range(len(mc.doppler_pairs)):
            if user_region_good is None:
                ax2r.plot(t_idx[gidx]*mc.ipp,n.angle(z_pp[dpi,gidx]),".",label="%d,%d"%(mc.doppler_pairs[dpi][0],mc.doppler_pairs[dpi][1]))
            else:
                plot_user_region_points(ax2r,
                                        t_idx[gidx]*mc.ipp,
                                        n.angle(z_pp[dpi,gidx]),
                                        user_region_good,
                                        markersize=3,
                                        zorder=2+dpi)
        ax2r.set_xlabel("Time (s)")
        ax2r.set_ylabel("Doppler phase")
        if user_region_good is not None:
            ax.legend(loc="best")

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

        h["pos_e"]=legacy_lv[gidx_this]*rv[gidx_this]
        h["pos_n"]=legacy_mv[gidx_this]*rv[gidx_this]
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
        h["hex_l"]=hex_legacy_l[gidx_this]
        h["hex_m"]=hex_legacy_m[gidx_this]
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
        h["anemone_l"]=legacy_lv[gidx_this]
        h["anemone_m"]=legacy_mv[gidx_this]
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
