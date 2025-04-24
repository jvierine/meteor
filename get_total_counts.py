import numpy as n
import matplotlib.pyplot as plt
import h5py
import glob
import maarsy_config as mc
import re
import stuffr

fl1=glob.glob("%s/*.ud3"%(mc.data_path))
fl2=glob.glob("%s/*.ud3.gz"%(mc.data_path))
fl3=glob.glob("%s/*.ud3.bz2"%(mc.data_path))
fl=fl1+fl2+fl3
t0=[]
for f in fl:
    print(f)
    ro=re.search(".*/(....)(..)(..)_(..)(..)(..)..._event.ud3.*",f)
    year=int(ro.group(1))
    month=int(ro.group(2))
    day=int(ro.group(3))
    hour=int(ro.group(4))
    mins=int(ro.group(5))
    sec=int(ro.group(6))
    #print(year,month,day,hour,mins,sec)
    t0.append(stuffr.date2unix(year,month,day,hour,mins,sec))
    #print(t0)
    
print("%s %d detections"%(mc.data_path,len(t0)))
ho=h5py.File("%s/det_stats.h5"%(mc.data_path),"w")
ho["t0"]=t0
ho.close()
