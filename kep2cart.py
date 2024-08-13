import pyorb
import numpy as n
import matplotlib.pyplot as plt


orb=pyorb.Orbit(M0=pyorb.M_sol, degrees=True)
orb.allocate(200)
nu=n.linspace(0,360,num=200)

def kep2cart(kep):
    orb.update(a=keps[0],
               e=keps[1],
               i=keps[2],
               omega=keps[3],
               Omega=keps[4],
               anom=nu)
    return(orb.cartesian)
    
def plot_orbits(keps):
    # JPL Approximate positions of planets
    planets=[
        {"name":"Mercury","kep":[0.387*pyorb.AU, 0.21, 7.01, 77.46, 48.33, 0]},
        {"name":"Venus","kep":[0.72*pyorb.AU, 0.007, 3.4, 131.6, 76.68, 0]},
        {"name":"Earth","kep":[1.0*pyorb.AU, 0.0167, 0, 102.94, 0, 0]},
        {"name":"Mars","kep":[1.52*pyorb.AU, 0.0934, 1.85, -23.94, 49.56, 0]},
        {"name":"Jupiter","kep":[5.2*pyorb.AU, 0.048, 1.3, 14.73, 100.47, 0]},
        ]

    cartesian=kep2cart(keps[i,:])
    fig,(ax11,ax12)=plt.subplots(1,2,figsize=(12,6))
    for i in range(keps.shape[0]):
        ax11.plot(cartesian[0,:]/pyorb.AU,cartesian[1,:]/pyorb.AU,color="black",alpha=0.1)
        ax12.plot(cartesian[0,:]/pyorb.AU,cartesian[2,:]/pyorb.AU,color="black",alpha=0.1)

    for i in range(len(planets)):
        pkeps=planets[i]["kep"]
        orb.update(a=pkeps[0],
                   e=pkeps[1],
                   i=pkeps[2],
                   omega=pkeps[3],
                   Omega=pkeps[4],
                   anom=nu)
        ax11.plot(orb.cartesian[0,:]/pyorb.AU,orb.cartesian[1,:]/pyorb.AU,color="red",alpha=1.0)
        ax12.plot(orb.cartesian[0,:]/pyorb.AU,orb.cartesian[2,:]/pyorb.AU,color="red",alpha=1.0)
        

    ax11.set_aspect("equal")
    ax11.set_xlabel("x (AU)")
    ax11.set_ylabel("y (AU)")    
    ax12.set_aspect("equal")
    ax12.set_xlabel("x (AU)")
    ax12.set_ylabel("z (AU)")    
    
    plt.show()
