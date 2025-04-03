import numpy as n
import matplotlib.pyplot as plt

def atmospheric_filter(el,beta=0.75):
    return( ((1-n.cos(2*n.pi*el/180))/2)**beta)


if __name__ == "__main__":
    el=n.linspace(0,90,num=200)
    A=atmospheric_filter(el)
    for b in [0.25,0.5,0.625,0.75,1]:
        plt.plot(el,atmospheric_filter(el,beta=b),label=b)
    plt.xlabel("Elevation (deg)")
    plt.ylabel("Effective area")
    plt.legend()
    plt.show()
