import jcoord
from astropy import units as u
from astropy.coordinates import AltAz
from astropy.coordinates import SkyCoord
from astropy.coordinates import EarthLocation
import astropy.coordinates as ac
from astropy.time import Time
import numpy as n
import maarsy_config as mc

def get_radiant_enu(p0,t0,u0):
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

    return(sky,sc_gc_lat,sc_gc_lon, sun_pos.lon.deg)


def get_radiant(p0,t0,u0):
    """
    initial position p0 (ecef, itrs) meters
    time (unix seconds)
    u0 unit vector indication velocity vector of meteor (m/s)
    """
    # tbd: convert to astropy
    llh=jcoord.ecef2geodetic(p0[0], p0[1], p0[2])
    llh2=jcoord.ecef2geodetic(p0[0]-1e3*u0[0], p0[1]-1e3*u0[1], p0[2]-1e3*u0[2])
    aar=jcoord.geodetic_to_az_el_r(llh[0],llh[1],llh[2], llh2[0], llh2[1], llh2[2])
    print(llh[2]/1e3)
    
    loc = EarthLocation(lat=llh[0]*u.deg, lon=llh[1]*u.deg, height=llh[2]*u.m)
    print("location")
    print(loc)
    obs_time=Time(t0,format="unix")

    sun=ac.get_sun(obs_time)

    sun_lon=sun.geocentrictrueecliptic.lon.deg
    sun_lat=sun.geocentrictrueecliptic.lat.deg    
    print("sun ecliptic lon %1.2f lat %1.2f"%(sun_lon,sun_lat))
    
    aa = AltAz(location=loc, obstime=obs_time)
    sky = SkyCoord(alt = aar[1]*u.deg, az = aar[0]*u.deg, obstime = obs_time, frame = 'altaz', location = loc)

    sun_angle=sky.geocentrictrueecliptic.lon.deg#-sun.geocentrictrueecliptic.lon.deg)/180.0))/n.pi
    lat_angle=sky.geocentrictrueecliptic.lat.deg
    
    return(sky,sun_angle,lat_angle)

def get_radiant2(p0,t0,obs,u0):
    """
    initial position (ecef, itrs)
    time (unix)
    obs position of observer in itrs
    u0 unit vector indication velocity vector of meteor
    """
    # tbd: convert to astropy
    llh=jcoord.ecef2geodetic(p0[0], p0[1], p0[2])
    #
    dt=100000000.0
    print(u0)
    llh2=jcoord.ecef2geodetic(p0[0]-dt*1e3*u0[0], p0[1]-dt*1e3*u0[1], p0[2]-dt*1e3*u0[2])
    aar=jcoord.geodetic_to_az_el_r(obs[0],obs[1],obs[2], llh2[0], llh2[1], llh2[2])
    print(aar)
    print(llh[2]/1e3)
    
    loc = EarthLocation(lat=obs[0]*u.deg, lon=obs[1]*u.deg, height=obs[2]*u.m)
    obs_time=Time(t0,format="unix")
    aa = AltAz(location=loc, obstime=obs_time)
    sky = SkyCoord(alt = aar[1]*u.deg,
                   az = aar[0]*u.deg,
                   obstime = obs_time,
                   frame = 'altaz',
                   location = loc)
    return(sky)


if __name__ == "__main__":
    p0=n.array([2136665.79696413,1006114.85447708,6013794.45627783])
    t0=1607088637.4973311
    u0=n.array([ 0.8145839,  -0.29389749, -0.50007734])
    r=get_radiant(p0,t0,u0)
    print(r.icrs)
    import station_coords as sc
    r=get_radiant2(p0,t0,sc.ski_coords,u0)
    print(r.icrs)
