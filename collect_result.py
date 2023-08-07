import numpy as n
import glob
import matplotlib.pyplot as plt
import h5py
import maarsy_config as mc

import jcoord
from astropy import units as u
from astropy.coordinates import AltAz
from astropy.coordinates import SkyCoord
from astropy.coordinates import EarthLocation
from astropy.time import Time

def get_radiant(p0,t0,u0):
    """
    initial position (enu)
    time (unix)
    u0 unit vector indication velocity vector of meteor (enu)
    """
    p0=jcoord.enu2ecef(mc.coords["lat"],mc.coords["lon"],0,-p0[1],-p0[0],p0[2])
    u0=jcoord.enu2ecef(mc.coords["lat"],mc.coords["lon"],0,-u0[1],-u0[0],u0[2])
    
    # tbd: convert to astropy
    llh=jcoord.ecef2geodetic(p0[0], p0[1], p0[2])
    llh2=jcoord.ecef2geodetic(p0[0]-1e3*u0[0], p0[1]-1e3*u0[1], p0[2]-1e3*u0[2])
    aar=jcoord.geodetic_to_az_el_r(llh[0],llh[1],llh[2], llh2[0], llh2[1], llh2[2])
#    print(llh[2]/1e3)
    
    loc = EarthLocation(lat=llh[0]*u.deg, lon=llh[1]*u.deg, height=llh[2]*u.m)
    obs_time=Time(t0,format="unix")
    aa = AltAz(location=loc, obstime=obs_time)
    sky = SkyCoord(alt = aar[1]*u.deg, az = aar[0]*u.deg, obstime = obs_time, frame = 'altaz', location = loc)
    return(sky)


fl=glob.glob("/data1/geminids/maarsy/GEMINIDS/2*.h5")
fl.sort()

hgts=[]
vels=[]
rcss=[]
accs=[]
ras=[]
decs=[]
import os

fo=open("/tmp/events.txt","w")
fo.write("Time (unix seconds), East, North, Up, Vel East, Vel North, Vel up\n")

for f in fl:
    try:
        if not os.path.exists("%s_fimg.png"%(f)):
#            print("manually bad")
            continue
        h=h5py.File(f,"r")
        if "expfit_xhat" in h.keys():
            xhat=h["expfit_xhat"][()]
            rcs=h["expfit_rcs"][()]
            l=h["anemone_l"][()]
            m=h["anemone_m"][()]
            t0=h["t0"][()]                        
            tv=h["expfit_t"][()]
            std=h["expfit_err_std"][()]

            abs_vel=h["expfit_vel"][()]*1e3
            abs_acc=h["expfit_acc"][()]*1e3            
            abs_vel_std=h["expfit_vel_std"][()]*1e3
#            print("%1.2f +/- %1.2f"%(abs_vel,abs_vel_std))

            pos=xhat[0:3]
            vel=xhat[3:6]

            
            
            height=pos[2]
#            abs_vel=n.linalg.norm(vel) - 10**(xhat[6])
 #           abs_vel_err=n.linalg.norm(std[3:6])
            abs_pos_err=n.linalg.norm(std[0:3])            
            dt=n.max(tv)-n.min(tv)
            max_dist=n.max(n.sqrt(l**2.0 + m**2.0))
            if (abs_vel_std < 20e3) and (dt > 0.01) and (abs_pos_err < 10e3) and (max_dist < 0.08) and ( (abs_vel-abs_vel_std) > 0.0):
                print("cp %s /tmp/daniel/"%(f))
                fo.write("%1.2f, %1.2f, %1.2f, %1.2f, %1.2f, %1.2f, %1.2f\n"%(t0,-pos[1],-pos[0],pos[2],-vel[1],-vel[0],vel[2]))
                hgts.append(height)
                vels.append(abs_vel)
                rcss.append(rcs)
                accs.append(abs_acc)

                r=get_radiant(pos,t0,vel/abs_vel)
                ras.append(r.icrs.ra.deg)
                decs.append(r.icrs.dec.deg)

#                print(r.icrs.ra.deg)
 #               print(r.icrs.dec.deg)                
                
  #              if abs_vel > 70e3:
#                    print("%1.2f %1.2f"%(height/1e3,abs_vel/1e3))                    
   #                 print("%s_fimg.png"%(f))
                
        h.close()
    except:
        print("# exception")
        pass
fo.close()
#print(len(vels))
plt.subplot(331)
#plt.hist2d(n.array(vels)/1e3,n.array(hgts)/1e3,bins=50)
plt.scatter(n.array(vels)/1e3,n.array(hgts)/1e3,s=3,c=n.array(ras),cmap="hsv")
plt.colorbar()
#plt.axvline(35,color="red")
plt.xlabel("Entry velocity (km/s)")
plt.ylabel("Start height (km)")
plt.subplot(332)
plt.plot(n.array(vels)/1e3,10.0*n.log10(n.array(rcss)),".")
#plt.hist2d(n.array(vels)/1e3,10.0*n.log10(n.array(rcss)),bins=50)#".")
#plt.axvline(35,color="red")
plt.xlabel("Entry velocity (km/s)")
plt.ylabel("Peak RCS (dBsm)")
plt.subplot(333)
plt.scatter(n.array(accs)/1e3,10.0*n.log10(n.array(rcss)),c=n.array(vels)/1e3,s=3,cmap="jet",vmin=10,vmax=72)
plt.colorbar()
plt.ylabel("RCS (dBsm)")
plt.xlabel("Acceleration (km/s2)")

plt.subplot(334)
plt.plot(n.array(accs)/1e3,n.array(hgts)/1e3,".")
plt.ylabel("Height (km)")
plt.xlabel("Acceleration (km/s2)")

plt.subplot(335)
plt.hist(n.array(hgts)/1e3,bins=30)
plt.xlabel("Height (km)")
#plt.xlabel("Acceleration (km/s2)")

plt.subplot(336)
plt.scatter(10.0*n.log10(n.array(rcss)),n.array(hgts)/1e3,c=n.array(vels)/1e3,s=3,cmap="jet",vmin=10,vmax=72)
plt.colorbar()
plt.ylabel("Height (km)")
plt.xlabel("RCS (dBsm)")

plt.subplot(337)
plt.scatter(ras,decs,c=n.array(vels)/1e3,s=3,cmap="jet",vmin=10,vmax=72)
plt.colorbar()
plt.xlabel("RA")
plt.ylabel("Dec")

plt.subplot(338)
plt.hist2d(ras,decs,bins=50)
#plt.colorbar()
plt.xlabel("RA")
plt.ylabel("Dec")

plt.show()
