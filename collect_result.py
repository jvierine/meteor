import maarsy_config as mc
import matplotlib
#if not mc.opts.interactive:
#    matplotlib.use('Agg')
#else:
#    print("interactive plots")

import numpy as n
import glob
import matplotlib.pyplot as plt
import h5py
import maarsy_config as mc
import stuffr
import matplotlib.dates as mdates
import traceback

import jcoord
from astropy import units as u
from astropy.coordinates import AltAz
from astropy.coordinates import SkyCoord
from astropy.coordinates import EarthLocation
import astropy.coordinates as ac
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
    llh2=jcoord.ecef2geodetic(p0[0]-0.1*u0[0], p0[1]-0.1*u0[1], p0[2]-0.1*u0[2])
    aar=jcoord.geodetic_to_az_el_r(llh[0],llh[1],llh[2], llh2[0], llh2[1], llh2[2])
#    print(llh[2]/1e3)
    
    loc = EarthLocation(lat=llh[0]*u.deg, lon=llh[1]*u.deg, height=llh[2]*u.m)
    obs_time=Time(t0,format="unix")
    aa = AltAz(location=loc, obstime=obs_time)
    sky = SkyCoord(alt = aar[1]*u.deg, az = aar[0]*u.deg, obstime = obs_time, frame = 'altaz', location = loc)

    c_ecl=sky.transform_to('geocentricmeanecliptic')

    sp=ac.get_sun(obs_time)
    sun_pos=sp.transform_to('geocentricmeanecliptic')

    sc_gc_lon = 180.0*n.angle(n.exp(-1j*n.pi*sun_pos.lon.deg/180.0)*n.exp(1j*n.pi*c_ecl.lon.deg/180.0))/n.pi
    sc_gc_lat = c_ecl.lat.deg

    return(sky,sc_gc_lat,sc_gc_lon)


fl=glob.glob("%s/2*.h5"%(mc.data_path))
fl.sort()

hgts=[]
t0s=[]
vels=[]
rcss=[]
accs=[]
ras=[]
decs=[]
dts=[]
pos_e=[]
pos_n=[]
pos_u=[]
vel_e=[]
vel_n=[]
vel_u=[]
expfit_xhat=[]
expfit_t=[]
sclats=[]
sclons=[]
import os

fo=open("/tmp/events.txt","w")
fo.write("Time (unix seconds), East, North, Up, Vel East, Vel North, Vel up\n")

for f in fl:
#    print(f)
    try:
        if not os.path.exists("%s_fimg.png"%(f)):
#            print("no fit yet")
            continue
#        print(f)
        h=h5py.File(f,"r")
 #       print(h.keys())
        if "expfit_xhat" in h.keys():
#            print(f)
            xhat=h["expfit_xhat"][()]
            rcs=h["expfit_rcs"][()]
            l=h["anemone_l"][()]
            m=h["anemone_m"][()]
            t0=h["t0"][()]                        
            tv=n.copy(h["expfit_t"][()])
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
            
            #            print(abs_vel_std)
            
            if (abs_vel_std < 10e3) and (dt > 0.01) and (abs_pos_err < 10e3) and (max_dist < 0.08) and ( (abs_vel-abs_vel_std) > 0.0):
                #print("cp %s /tmp/daniel/"%(f))
                #fo.write("%1.2f, %1.2f, %1.2f, %1.2f, %1.2f, %1.2f, %1.2f\n"%(t0,-pos[1],-pos[0],pos[2],-vel[1],-vel[0],vel[2]))
                r,sc_lat,sc_lon=get_radiant(pos,t0,vel/abs_vel)            
                hgts.append(height)
                vels.append(abs_vel)
                rcss.append(rcs)
                accs.append(abs_acc)
                t0s.append(t0)
                dts.append(stuffr.unix2date(t0))
                ras.append(r.gcrs.ra.deg)
                decs.append(r.gcrs.dec.deg)
                
                sclats.append(sc_lat)
                sclons.append(sc_lon)                


                
                expfit_xhat.append(xhat)
                expfit_t.append(tv)                
                pos_e.append(-pos[1])
                pos_n.append(-pos[0])
                pos_u.append(pos[2])                
                vel_e.append(-vel[1])
                vel_n.append(-vel[0])
                vel_u.append(vel[2])                
                
                gd = n.sqrt( n.angle(n.exp(1j*n.pi*112/180.0)*n.exp(-1j*n.pi*r.icrs.ra.deg/180.0))**2.0 + n.angle(n.exp(1j*n.pi*35/180.0)*n.exp(-1j*n.pi*r.icrs.dec.deg/180.0))**2.0)

                if (gd < n.pi*3.0/180.0) and n.abs(abs_vel-35e3) < 5e3:
                    print("ra %1.2f dec %1.2f vel %1.2f +/- %1.2f"%(r.icrs.ra.deg,r.icrs.dec.deg,abs_vel/1e3,abs_vel_std/1e3))
                    print(f)

#                print(r.icrs.ra.deg)
 #               print(r.icrs.dec.deg)                
                
#                if (abs_vel > 73e3) or (abs_vel < 15e3):
 #                   print("%s_fimg.png"%(f))                    
#                    print("%1.2f %1.2f"%(height/1e3,abs_vel/1e3))                    

                
        h.close()
    except:
        traceback.print_exc()
        print("# exception")
        pass
fo.close()

sclats=n.array(sclats)
sclons=n.array(sclons)



ras=n.array(ras)
decs=n.array(decs)
vels=n.array(vels)
hgts=n.array(hgts)
rcss=n.array(rcss)
pos_e=n.array(pos_e)
pos_n=n.array(pos_n)
pos_u=n.array(pos_u)
vel_e=n.array(vel_e)
vel_n=n.array(vel_n)
vel_u=n.array(vel_u)
expfit_xhat=n.array(expfit_xhat)
#expfit_t=n.array(expfit_t)
t0s=n.array(t0s)
gem_dist = n.sqrt( n.angle(n.exp(1j*n.pi*112/180.0)*n.exp(-1j*n.pi*ras/180.0))**2.0 + n.angle(n.exp(1j*n.pi*35/180.0)*n.exp(-1j*n.pi*decs/180.0))**2.0)
print("writing file")

plt.scatter(sclons,sclats,s=1,c=vels/1e3)
plt.show()

ho=h5py.File("/tmp/combined.h5","w")
ho["t0"]=t0s
ho["vels"]=vels
ho["pos_e"]=pos_e
ho["pos_n"]=pos_n
ho["pos_u"]=pos_u
ho["vel_e"]=vel_e
ho["vel_n"]=vel_n
ho["vel_u"]=vel_u
ho["rcs"]=rcss
ho["expfit_xhat"]=expfit_xhat
#ho["expfit_t"]=expfit_t
ho["hgts"]=hgts
ho["ra"]=ras
ho["dec"]=decs
ho["sc_lat"]=sclats
ho["sc_lon"]=sclons
ho["geminid_distance"]=gem_dist
ho.close()
print("done")


# angular distance to geminids

#print(len(vels))

fig, axs = plt.subplots(3, 3, figsize=(6.4, 7), layout='constrained')

#plt.subplot(331)
#plt.hist2d(n.array(vels)/1e3,n.array(hgts)/1e3,bins=50)
#sp=axs[0,0].scatter(n.array(vels)/1e3,n.array(hgts)/1e3,s=1,c=n.array(gem_dist))
axs[0,0].scatter(n.array(vels)/1e3,n.array(hgts)/1e3,s=1,c="black")
gidx=n.where( (n.abs(vels - 35e3)<3e3) & (gem_dist < n.pi*3.0/180.0) )[0]
axs[0,0].scatter(n.array(vels[gidx])/1e3,n.array(hgts[gidx])/1e3,s=1,c="red")
#fig.colorbar(sp,ax=axs[0,0])
#cb=plt.colorbar()
#cb.set_label("Distance to Geminids (rad)")
#plt.axvline(35,color="red")
axs[0,0].set_xlabel("Entry velocity (km/s)")
axs[0,0].set_ylabel("Start height (km)")

#plt.subplot(332)
rcss=n.array(rcss)
sp=axs[0,1].scatter(vels/1e3,10.0*n.log10(rcss),s=1,c=gem_dist)
fig.colorbar(sp,ax=axs[0,1])
#cb=plt.colorbar()
#cb.set_label("Distance to Geminids (rad)")

#plt.hist2d(n.array(vels)/1e3,10.0*n.log10(n.array(rcss)),bins=50)#".")
#plt.axvline(35,color="red")
axs[0,1].set_xlabel("Entry velocity (km/s)")
axs[0,1].set_ylabel("Peak RCS (dBsm)")

#plt.subplot(333)
sp=axs[0,2].scatter(n.array(accs)/1e3,10.0*n.log10(n.array(rcss)),c=n.array(vels)/1e3,s=3,cmap="jet",vmin=10,vmax=72)
fig.colorbar(sp,ax=axs[0,2])
#plt.colorbar()
axs[0,2].set_ylabel("RCS (dBsm)")
axs[0,2].set_xlabel("Acceleration (km/s2)")

#plt.subplot(334)
axs[1,0].plot(n.array(accs)/1e3,n.array(hgts)/1e3,".")
axs[1,0].set_ylabel("Height (km)")
axs[1,0].set_xlabel("Acceleration (km/s2)")

#plt.subplot(335)
axs[1,1].hist(n.array(hgts)/1e3,bins=30)
axs[1,1].set_xlabel("Height (km)")
#plt.xlabel("Acceleration (km/s2)")

#plt.subplot(336)
sp=axs[1,2].scatter(10.0*n.log10(n.array(rcss)),n.array(hgts)/1e3,c=n.array(vels)/1e3,s=3,cmap="jet",vmin=10,vmax=72)
fig.colorbar(sp,ax=axs[1,2])
#plt.colorbar()
axs[1,2].set_ylabel("Height (km)")
axs[1,2].set_xlabel("RCS (dBsm)")

#plt.subplot(337)
sp=axs[2,0].scatter(ras,decs,c=n.array(vels)/1e3,s=3,cmap="jet",vmin=10,vmax=72)
fig.colorbar(sp,ax=axs[2,0])
#plt.colorbar()
axs[2,0].set_xlabel("RA")
axs[2,0].set_ylabel("Dec")

#plt.subplot(338)
axs[2,1].hist2d(ras,decs,bins=200)
#plt.colorbar()
axs[2,1].set_xlabel("RA")
axs[2,1].set_ylabel("Dec")



#plt.subplot(339)
sp=axs[2,2].scatter(dts,ras,s=1,c=vels/1e3,cmap="nipy_spectral",vmin=10,vmax=70)
cb=fig.colorbar(sp,ax=axs[2,2])
#cb=plt.colorbar()
#ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%b'))
cb.set_label("Velocity (km/s)")
axs[2,2].set_xlabel("Time (unix)")
axs[2,2].set_ylabel("RA (deg)")

plt.show()
