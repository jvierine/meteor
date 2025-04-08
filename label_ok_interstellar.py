import re
import h5py
import level2_keps as l2k
import cv2
import os
import numpy as n
r=l2k.merge_keps()
keps=r["keps"]
fn=r["fn"]
isidx=n.where( (keps[:,1] > 1))[0]

for fi in range(len(isidx)):
    fname=fn[isidx[fi]].decode("utf-8")
    h=h5py.File(fname,"r")
    if "bad" in h.keys():
        print("%s is labeled already"%(fname))
        h.close()
        continue
    h.close()
    im=cv2.imread("%sbest_fit.png"%(fname))
    img = cv2.resize(im, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
#    cv2.namedWindow("image", cv2.WND_PROP_FULLSCREEN)
 #   cv2.setWindowProperty("image", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    cv2.imshow("image",im)    
    key=cv2.waitKey(0)
    if key == ord('o'):
        print("ok")
        h=h5py.File(fname,"a")
        if "bad" not in h.keys():
            h["bad"]=False
        h.close()
        
    elif key == ord('b'):
        print("bad")
        h=h5py.File(fname,"a")
        if "bad" not in h.keys():
            h["bad"]=True
        h.close()
    cv2.destroyAllWindows()
        
