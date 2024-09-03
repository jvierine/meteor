import matplotlib.pyplot as plt
#plt.style.use('dark_background')
import pyorb
import numpy as n
from matplotlib.patches import Rectangle
from matplotlib.collections import PatchCollection

import matplotlib.animation as animation
import showers_list as sl
import stuffr
sh=sl.iau_showers()

orb=pyorb.Orbit(M0=pyorb.M_sol, degrees=True)
orb.allocate(200)
nu=n.linspace(0,360,num=200)

def kep2cart(kep,randomize=True):
#    if randomize:
 #       nu0=n.random.rand(1)[0]*360
  #      nu=n.mod(n.linspace(nu0,nu0+45,num=200),360)
    orb.update(a=kep[0],
               e=kep[1],
               i=kep[2],
               omega=kep[3],
               Omega=kep[4],
               anom=nu)
    return(orb.cartesian)
def hill(m1,m2,a):
    return(a*(m2/(3*(m1+m2)))**(1/3))

def planet_distance(keps,planet="Jupiter"):
    """
    Calculate the shortest distance along an orbit with another planet
    """
    # JPL Approximate positions of planets
    planets={
        "Mercury":[0.387*pyorb.AU, 0.21, 7.01, 77.46, 48.33, 0],
        "Venus":[0.72*pyorb.AU, 0.007, 3.4, 131.6, 76.68, 0],
        "Earth":[1.0*pyorb.AU, 0.0167, 0, 102.94, 0, 0],
        "Mars":[1.52*pyorb.AU, 0.0934, 1.85, -23.94, 49.56, 0],
        "Jupiter":[5.2*pyorb.AU, 0.048, 1.3, 14.73, 100.47, 0]
    }

    # JPL Approximate positions of planets
    masses={
        "Mercury":3.285e23,
        "Venus":4.867e24,
        "Earth":5.972e24,
        "Mars":6.39e23,
        "Jupiter":1.898e27,
        "Sun":2e30
    }

    r_hill=hill(masses["Sun"],masses[planet],planets[planet][0]/pyorb.AU)

    
    orb0=pyorb.Orbit(M0=pyorb.M_sol, degrees=True)
    N=500
    orb0.allocate(N)
    nu=n.linspace(0,360,num=N)

    pkeps=planets[planet]
    orb0.update(a=pkeps[0],
                e=pkeps[1],
                i=pkeps[2],
                omega=pkeps[3],
                Omega=pkeps[4],
                anom=nu)
    
    orb1=pyorb.Orbit(M0=pyorb.M_sol, degrees=True)
    orb1.allocate(N)

    planet_dists=n.zeros(keps.shape[0],dtype=n.float32)
    for i in range(keps.shape[0]):
        orb1.update(a=keps[i,0],
                    e=keps[i,1],
                    i=keps[i,2],
                    omega=keps[i,3],
                    Omega=keps[i,4],
                    anom=nu)
        x0,x1=n.meshgrid(orb0.cartesian[0,:],orb1.cartesian[0,:])
        y0,y1=n.meshgrid(orb0.cartesian[1,:],orb1.cartesian[1,:])
        z0,z1=n.meshgrid(orb0.cartesian[2,:],orb1.cartesian[2,:])
        dist=n.sqrt((x0-x1)**2.0+(y0-y1)**2.0+(z0-z1)**2.0)
        di0,di1=n.unravel_index(n.argmin(dist),x0.shape)

        #        print(dist[di0,di1]/pyorb.AU)
        if False:
            plt.plot(orb0.cartesian[0,:]/pyorb.AU,orb0.cartesian[1,:]/pyorb.AU)
            plt.plot(orb1.cartesian[0,:]/pyorb.AU,orb1.cartesian[1,:]/pyorb.AU)
            plt.plot(orb1.cartesian[0,di0]/pyorb.AU,orb1.cartesian[1,di0]/pyorb.AU,"x")
            plt.show()
        planet_dists[i]=dist[di0,di1]/pyorb.AU/r_hill
        print("rh %1.2f d %1.2f"%(r_hill,planet_dists[i]))
    return(planet_dists)
        
    
def plot_orbits(keps,bcs=None,use_bcs=False,use_inc=False,use_rcs=False,rcs=None,alpha=0.1, savefig=False, fname="tmp.png"):
    # JPL Approximate positions of planets
    planets=[
        {"name":"Mercury","kep":[0.387*pyorb.AU, 0.21, 7.01, 77.46, 48.33, 0]},
        {"name":"Venus","kep":[0.72*pyorb.AU, 0.007, 3.4, 131.6, 76.68, 0]},
        {"name":"Earth","kep":[1.0*pyorb.AU, 0.0167, 0, 102.94, 0, 0]},
        {"name":"Mars","kep":[1.52*pyorb.AU, 0.0934, 1.85, -23.94, 49.56, 0]},
        {"name":"Jupiter","kep":[5.2*pyorb.AU, 0.048, 1.3, 14.73, 100.47, 0]},
        ]

    
    
    fig,(ax11,ax12)=plt.subplots(1,2,figsize=(12,6))
    ax11.set_xlim([-6,6])
    ax11.set_ylim([-6,6])
    ax12.set_xlim([-6,6])
    ax12.set_ylim([-6,6])

    if use_bcs:
        cm=plt.colormaps["turbo"]
        sp=ax11.scatter([0,0,0],[0,0,0],c=[-2,0,-0.5],cmap="turbo")
        sp=ax12.scatter([0,0,0],[0,0,0],c=[-2,0,-0.5],cmap="turbo")
        cb=plt.colorbar(sp,ax=ax12)
        cb.set_label("Ballistic coefficient (log10)")
    elif use_rcs:
        cm=plt.colormaps["turbo"]
        sp=ax11.scatter([0,0,0],[0,0,0],c=[-30,0,10],cmap="turbo")
        sp=ax12.scatter([0,0,0],[0,0,0],c=[-30,0,10],cmap="turbo")
        cb=plt.colorbar(sp,ax=ax12)
        cb.set_label("Radar cross-section (dBsm)")
    elif use_inc:
        cm=plt.colormaps["turbo"]
        sp=ax11.scatter([0,0,0],[0,0,0],c=[0,100,180],cmap="turbo")
        sp=ax12.scatter([0,0,0],[0,0,0],c=[0,100,180],cmap="turbo")
        cb=plt.colorbar(sp,ax=ax12)
        cb.set_label("Inclination (deg)")
    else:
        cm=plt.colormaps["hsv"]
        sp=ax11.scatter([0,0,0],[0,0,0],c=[0,360,220],cmap="hsv")
        sp=ax12.scatter([0,0,0],[0,0,0],c=[0,360,220],cmap="hsv")
        cb=plt.colorbar(sp,ax=ax12)
        cb.set_label("Longitude of Ascending Node (deg)")        
    
    # random order for better plotting
    ridx=n.random.permutation(n.arange(keps.shape[0]))
    for ti in range(keps.shape[0]):
        i=ridx[ti]
        cartesian=kep2cart(keps[i,:])
        if use_bcs:
            bcs_this=bcs[i]
            if bcs_this < -2:
                bcs_this=-2
            if bcs_this > 0:
                bcs_this=0
            bcs_this=(bcs_this+2)/2
            color=cm(bcs_this)
        elif use_rcs:
            rcs_this=rcs[i]
            if rcs_this < -30:
                rcs_this=-30
            if rcs_this > 10:
                rcs_this=10
            rcs_this=(rcs_this+30)/40
            color=cm(rcs_this)
        elif use_inc:
            color=cm(keps[i,2]/180.0)
        else:
            color=cm(keps[i,4]/360.0)
        ax11.plot(cartesian[0,:]/pyorb.AU,cartesian[1,:]/pyorb.AU,color=color,alpha=alpha)
        ax12.plot(cartesian[0,:]/pyorb.AU,cartesian[2,:]/pyorb.AU,color=color,alpha=alpha)

    for i in range(len(planets)):
        pkeps=planets[i]["kep"]
        orb.update(a=pkeps[0],
                   e=pkeps[1],
                   i=pkeps[2],
                   omega=pkeps[3],
                   Omega=pkeps[4],
                   anom=nu)
        ax11.plot(orb.cartesian[0,:]/pyorb.AU,orb.cartesian[1,:]/pyorb.AU,color="white",alpha=0.4)
        ax12.plot(orb.cartesian[0,:]/pyorb.AU,orb.cartesian[2,:]/pyorb.AU,color="white",alpha=0.4)
        

    ax11.set_aspect("equal")
    ax11.set_xlabel("x (AU)")
    ax11.set_ylabel("y (AU)")    
    ax12.set_aspect("equal")
    ax12.set_xlabel("x (AU)")
    ax12.set_ylabel("z (AU)")
    mk=n.median(keps,axis=0)
    shi,dE=sh.find2(mk[0],mk[1],mk[2],mk[3],mk[4])
    ax11.set_title(r"a=%1.1f e=%1.2f i=%1.0f$^{\circ}$ $\omega=%1.0f^{\circ}$ $\Omega=%1.0f^{\circ}$"%(mk[0]/pyorb.AU,mk[1],mk[2],mk[3],mk[4]))   
    if dE < 1.0:
        ax12.set_title(r"best match %s $\Delta E/E=%1.2f$"%(sh.code[shi],dE)) 
        cartesian=kep2cart(n.array([sh.a[shi]*pyorb.AU,sh.e[shi],sh.inc[shi],sh.om[shi],sh.Om[shi],0]))
        ax11.plot(cartesian[0,:]/pyorb.AU,cartesian[1,:]/pyorb.AU,color="red",alpha=1)
        ax12.plot(cartesian[0,:]/pyorb.AU,cartesian[2,:]/pyorb.AU,color="red",alpha=1)
        
    else:
        ax12.set_title(r"no match (%s $\Delta E/E=%1.2f$)"%(sh.code[shi],dE))   

    if savefig:
        if dE < 0.5:
            plt.savefig(fname,dpi=150)
        plt.close()
    else:
        plt.show()



def animate_orbits(keps,t0):
    tidx = n.argsort(t0)
    
    # JPL Approximate positions of planets
    planets=[
        {"name":"Mercury","kep":[0.387*pyorb.AU, 0.21, 7.01, 77.46, 48.33, 0]},
        {"name":"Venus","kep":[0.72*pyorb.AU, 0.007, 3.4, 131.6, 76.68, 0]},
        {"name":"Earth","kep":[1.0*pyorb.AU, 0.0167, 0, 102.94, 0, 0]},
        {"name":"Mars","kep":[1.52*pyorb.AU, 0.0934, 1.85, -23.94, 49.56, 0]},
        {"name":"Jupiter","kep":[5.2*pyorb.AU, 0.048, 1.3, 14.73, 100.47, 0]},
        ]

    #    cartesian=kep2cart(keps[tidx[0],:])
    plt.style.use('dark_background')
    fig,ax11=plt.subplots(1,1,figsize=(10,9))
#    fig.patch.set_visible(False)
    ax11.set_facecolor("black")
    fig.patch.set_facecolor("black")
    #    for i in range(keps.shape[0]):

    # Loop over data points; create box from errors at each point
    #bb = [Rectangle(([-10], [-10]), [20], [20])]
    #pc = PatchCollection(bb, facecolor="black",edgecolor=None)

    # Add collection to Axes
    #ax11.add_collection(pc)
    sp=ax11.scatter([0,0,0],[0,0,0],c=[0,180,110],cmap="turbo")
    cb=plt.colorbar(sp,ax=ax11)
    cb.set_label("Inclination (deg)")
#    ax11.set_title("MAARSY Meteor Head Orbits")
    ax11.set_title("MAARSY Meteor Head Orbits\n%s"%(stuffr.unix2datestr(t0[0])))
    cm = plt.colormaps["turbo"]
    n_hist = 20
    n_frames=len(tidx)-n_hist
#    n_frames=100#len(tidx)-n_hist
    alphas=n.linspace(0,1,num=n_hist)
    l0s=[]
 #   l1s=[]
    for i in range(n_hist):
        cartesian=kep2cart(keps[tidx[i],:])
        l0s.append(ax11.plot(cartesian[0,:]/pyorb.AU,cartesian[1,:]/pyorb.AU,color=cm(keps[tidx[i],2]/180.0),alpha=alphas[i])[0])
#        l1s.append(ax12.plot(cartesian[0,:]/pyorb.AU,cartesian[2,:]/pyorb.AU,color="black",alpha=alphas[i])[0])

    for i in range(len(planets)):
        pkeps=planets[i]["kep"]
        orb.update(a=pkeps[0],
                   e=pkeps[1],
                   i=pkeps[2],
                   omega=pkeps[3],
                   Omega=pkeps[4],
                   anom=nu)
        ax11.plot(orb.cartesian[0,:]/pyorb.AU,orb.cartesian[1,:]/pyorb.AU,color="white",alpha=0.4)
  #      ax12.plot(orb.cartesian[0,:]/pyorb.AU,orb.cartesian[2,:]/pyorb.AU,color="red",alpha=1.0)

    ax11.set_aspect("equal")
    ax11.set_xlabel("x (AU)")
    ax11.set_ylabel("y (AU)")
    ax11.set_xlim([-6,6])
    ax11.set_axis_off()
    ax11.set_ylim([-6,6])
    fig.tight_layout()
  #  ax12.set_aspect("equal")
   # ax12.set_xlabel("x (AU)")
  #  ax12.set_ylabel("z (AU)")
   # ax12.set_xlim([-6,6])
   # ax12.set_ylim([-6,6])        

    def update(frame):
        for i in range(n_hist):
            cartesian=kep2cart(keps[tidx[frame+i],:])
            #            l0s.append(ax11.plot(cartesian[0,:]/pyorb.AU,cartesian[1,:]/pyorb.AU,color="black",alpha=alphas[i])[0])
            #       l1s.append(ax12.plot(cartesian[0,:]/pyorb.AU,cartesian[2,:]/pyorb.AU,color="black",alpha=alphas[i])[0])
            
            #      cartesian=kep2cart(keps[tidx[frame],:])
            l0s[i].set_xdata(cartesian[0,:]/pyorb.AU)
            l0s[i].set_ydata(cartesian[1,:]/pyorb.AU)
            ax11.set_title("MAARSY Meteor Head Orbits\n%s"%(stuffr.unix2datestr(t0[frame+i])))
            #            if keps[tidx[frame+i],2] > 90:
            l0s[i].set_color(cm(keps[tidx[frame+i],2]/180.0))
 #           else:
  #              l0s[i].set_color("blue")                
    #        l1s[i].set_xdata(cartesian[0,:]/pyorb.AU)
     #       l1s[i].set_ydata(cartesian[2,:]/pyorb.AU)
        return(l0s)#,l1s)
    
#    for k in range(10):
 #       print(k)
  #      plt.show()
   #     update(i)
    
    ani=animation.FuncAnimation(fig=fig, func=update, frames=n_frames, interval=20)
    ani.save(
        "circle_anim.mov",
        codec="png",
        dpi=100,
        bitrate=-1
#        savefig_kwargs={"transparent": True, "facecolor": "black"},
    )
    plt.show()


def animate_orbits2(keps,t0):
    tidx = n.argsort(t0)
    n_hist=20
    
    # JPL Approximate positions of planets
    planets=[
        {"name":"Mercury","kep":[0.387*pyorb.AU, 0.21, 7.01, 77.46, 48.33, 0]},
        {"name":"Venus","kep":[0.72*pyorb.AU, 0.007, 3.4, 131.6, 76.68, 0]},
        {"name":"Earth","kep":[1.0*pyorb.AU, 0.0167, 0, 102.94, 0, 0]},
        {"name":"Mars","kep":[1.52*pyorb.AU, 0.0934, 1.85, -23.94, 49.56, 0]},
        {"name":"Jupiter","kep":[5.2*pyorb.AU, 0.048, 1.3, 14.73, 100.47, 0]},
        ]

    #    cartesian=kep2cart(keps[tidx[0],:])
    plt.style.use('dark_background')

    n_frames=len(tidx)-n_hist
    for frame in range(n_frames):
        
        fig,ax11=plt.subplots(1,1,figsize=(9,9))
#        fig.patch.set_visible(False)
        ax11.set_facecolor("black")
        fig.patch.set_facecolor("black")
        #    for i in range(keps.shape[0]):
        
        # Loop over data points; create box from errors at each point
        #bb = [Rectangle(([-10], [-10]), [20], [20])]
        #pc = PatchCollection(bb, facecolor="black",edgecolor=None)
        
        # Add collection to Axes
        #ax11.add_collection(pc)
        
        #    ax11.set_title("MAARSY Meteor Head Orbits")
        ax11.set_title("MAARSY Meteor Head Orbits\n%s"%(stuffr.unix2datestr(t0[frame+n_hist])))
        cm = plt.colormaps["turbo"]

        #    n_frames=100#len(tidx)-n_hist
        alphas=n.linspace(0,1,num=n_hist)
        l0s=[]
        #   l1s=[]
        for i in range(n_hist):
            cartesian=kep2cart(keps[tidx[frame+i],:])
            l0s.append(ax11.plot(cartesian[0,:]/pyorb.AU,cartesian[1,:]/pyorb.AU,color=cm(keps[tidx[frame+i],2]/180.0),alpha=alphas[i])[0])

        for i in range(len(planets)):
            pkeps=planets[i]["kep"]
            orb.update(a=pkeps[0],
                       e=pkeps[1],
                       i=pkeps[2],
                       omega=pkeps[3],
                       Omega=pkeps[4],
                       anom=nu)
            ax11.plot(orb.cartesian[0,:]/pyorb.AU,orb.cartesian[1,:]/pyorb.AU,color="white",alpha=0.4)
            
        ax11.set_aspect("equal")
        ax11.set_xlabel("x (AU)")
        ax11.set_ylabel("y (AU)")
        ax11.set_xlim([-6,6])
        ax11.set_axis_off()
        ax11.set_ylim([-6,6])
        fig.tight_layout()
        plt.show()
    


if __name__ == "__main__":
    import h5py
    h=h5py.File("dynamic_clusters.h5","r")
    keps=h["keps"][()]

    idx=n.where(n.abs(keps[:,3]-180)<3)[0]
    dists=planet_distance(keps[idx,:],"Jupiter")

