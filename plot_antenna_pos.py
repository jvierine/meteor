import maarsy_config as mc
import matplotlib.pyplot as plt


x,y=mc.antenna_pos()

fig,ax=plt.subplots(1,1)
#        ax.plot(ls,ms,".",label="anemony")
 #       ax.plot(l_lrs,m_lrs,".",label="hexagon")        
  #      om=n.linspace(0,2*n.pi,num=200)
   #     ax.plot(n.cos(om),n.sin(om),color="gray")
    #    # anemone aliasing
     #   ax.plot(0.11*n.cos(om),0.105*n.sin(om),color="gray",label="anomony unambiguous")
      #  # hexagon aliasing
       # ax.plot(0.3*n.cos(om),0.31*n.sin(om),color="gray",label="hexagon unambiguous")
#        # tx main lobe
 #       ax.plot(0.082*n.cos(om),0.082*n.sin(om),color="red",label="transmit main lobe")                
  #      ax.set_xlim([-0.35,0.35])
   #     ax.set_ylim([-0.35,0.35])
ax.set_aspect("equal")

for i in range(len(x)):
    ax.plot(x[i],y[i],"o")
    ax.text(x[i],y[i],"%s"%(i))
plt.xlabel("East-West (m)")
plt.ylabel("North-South (m)")
#plt.legend()
plt.show()


