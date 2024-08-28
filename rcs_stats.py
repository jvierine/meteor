import glob
import matplotlib.pyplot as plt
import h5py
import numpy as n
#import radiant_calc as rc
import maarsy_config as mc
import sys

def get_results(dirname):
    fl=glob.glob("%s/2*.h5"%(dirname))
    fl.sort()

    vels=[]
    hgts=[]
    rcs_drop=[]

    for fi in range(len(fl)):
        f=fl[fi]
        h=h5py.File(f,"r")
        if "diffab_det" in h.keys():
            print("already analyzed %s"%(f))
            h.close()
            continue
        if ("msis_rcs" not in h.keys()) or ("msis_pos_u" not in h.keys()):
            h.close()
            print("no rcs %s"%(f))
            # default value is no detection
            h=h5py.File(f,"a")
            if "diffab_det" in h.keys():
                del h["diffab_det"]
            h["diffab_det"]=-1
            h.close()            
            continue
        if ("msis_rcs" in h.keys()) and ("msis_pos_u" in h.keys()):
            pos_e=h["msis_pos_e"][()]
            pos_n=h["msis_pos_n"][()]
            pos_u=h["msis_pos_u"][()]
            path_length=n.sqrt((pos_e[-1]-pos_e[0])**2.0+(pos_n[-1]-pos_n[0])**2.0+(pos_u[-1]-pos_u[0])**2.0)
            rcs=h["msis_rcs"][()]
            vel=n.linalg.norm(h["msis_xhat"][3:6])/1e3
            h.close()

            # default value is no detection
            h=h5py.File(f,"a")
            if "diffab_det" in h.keys():
                del h["diffab_det"]
            h["diffab_det"]=-1
            h.close()
            if path_length > 5e3:
#                print(f)
                # best fit model

                

                mi=n.argmax(rcs)
                # high snr, and sudden drop
                if mi < (len(rcs)-5):
                    rcsd=10.0*n.log10((rcs[mi]/n.median(rcs[(mi+1):(len(rcs))])))
                    if (10.0*n.log10(rcs[mi]) > -20) and rcsd > 10:
                        drop_hgt=pos_u[mi]/1e3
                        #hgts.append(drop_hgt)
                        
                        #vels.append(vel)
                        #rcs_drop.append(rcsd)
                        print("%1.2f km %1.2f km/s %1.2f dB"%(drop_hgt,vel,rcsd))
                        if True:
                            
                            def on_press(event):
                                print('press', event.key)
                                sys.stdout.flush()
                                if event.key == '1':
                                    print("adding")
                                    hgts.append(drop_hgt)
                                    vels.append(vel)
                                    rcs_drop.append(rcsd)
                                    ho=h5py.File("%s/rcs_collect.h5"%(dirname),"w")
                                    ho["vels"]=vels
                                    ho["hgts"]=hgts
                                    ho["rcs_drop"]=rcs_drop
                                    ho.close()
                            #        h.close()
                                    h=h5py.File(f,"a")
                                    if "diffab_det" in h.keys():
                                        del h["diffab_det"]
                                    h["diffab_det"]=drop_hgt
                                    h.close()
#                                    h=h5py.File(f,"r")
                            plt.plot(10.0*n.log10(rcs),pos_u/1e3,"x")
                            plt.axhline(drop_hgt)
                            plt.axvline(10.0*n.log10(rcs[mi]))
                            plt.axvline(10.0*n.log10(rcs[mi])-rcsd)
                            plt.connect('key_press_event',on_press)
                            plt.show()

#        else:
 #           h.close()
  #          pass
 #           print("no rcs")
        
        

    
if __name__ == "__main__":
    get_results(mc.data_path)
