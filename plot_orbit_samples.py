import h5py
import matplotlib.pyplot as plt
import numpy as n
import scipy.constants as c

h=h5py.File("/mnt/data/juha/maarsy/2023/12/20231212_231518528_event.ud3.h5.orbits.h5","r")

print(h.keys())
k=h["kepler"][()]
lts=h["lt_states"][()]
mlts=h["m_lt_states"][()]
print(lts.shape)
#print(k.shape)
plt.figure(figsize=(8*1.4,4.5*1.4))
plt.subplot(221)
plt.scatter(k[0,:]/c.au,k[1,:],color="gray",label="Radar (with uncertainty))")
plt.xlim([0.5,2])
plt.ylim([0.75,1])
plt.scatter([1.36],[0.89],color="red",label="IAU (photo)")
plt.scatter([1.36],[0.8898],color="blue",label="3200 Phaeton")
plt.legend()
plt.xlabel("Semi-major axis (AU)")
plt.ylabel("Eccentricity")
plt.subplot(222)
plt.scatter(k[0,:]/c.au,k[2,:],color="gray")
plt.xlim([0.5,2])
plt.ylim([15,35])
plt.scatter([1.36],[23.7],color="red",label="IAU (photo)")
plt.scatter([1.36],[22.24],color="blue",label="IAU (photo)")
plt.xlabel("Semi-major axis (AU)")
plt.ylabel("Inclination (deg)")
plt.subplot(223)
plt.scatter(k[0,:]/c.au,k[3,:],color="gray")
plt.xlim([0.5,2])
plt.ylim([310,335])
plt.xlabel("Semi-major axis (AU)")
plt.ylabel("Argument of periapsis $\omega$ (deg)")
plt.scatter([1.36],[324.4],color="red",label="IAU (photo)")
plt.scatter([1.36],[322.14],color="blue",label="IAU (photo)")
plt.subplot(224)
plt.scatter(k[0,:]/c.au,k[4,:],color="gray")
plt.xlim([0.5,2])
plt.ylim([250,275])
plt.scatter([1.36],[261.8],color="red",label="IAU (photo)")
plt.scatter([1.36],[265.27],color="blue",label="IAU (photo)")
plt.xlabel("Semi-major axis (AU)")
plt.ylabel("Longitude of ascending node $\Omega$ (deg)")
plt.tight_layout()
plt.savefig("gemdist_gemserr.png",dpi=150)
plt.show()
#print(k)


fig_3d = plt.figure()

ax_3d = fig_3d.add_subplot(111, projection="3d")
au=1.496e+11

ax_3d.set_axis_off()
print(lts.shape)
print(mlts.shape)
print(lts)
for i in range(lts.shape[0]):
    sp=ax_3d.plot(
        lts[i,0,:]/au,
        lts[i,1,:]/au,
        lts[i,2,:]/au,
        alpha=0.2,
        color="gray"
    )
#plt.show()
#    sp=ax_3d.scatter(
 #       results["long_term_states"][0,:]/au,
  #      results["long_term_states"][1,:]/au,
   #     results["long_term_states"][2,:]/au,
    #    c=results["long_term_t"]/3600/24/365.25,cmap="turbo",s=0.01)
#    if resi==0:
 #       cb=fig_3d.colorbar(sp,ax=ax_3d)
  #      cb.set_label("Time before impact (years)")



#r=all_results[0]
#m_lt_states=r["long_term_massive_states"]
#symbols=["$☉$","$☿$","$♀︎$","$\u1F728$","$☾$","♂︎","♃","♄","U","N"]
symbols=["$☉$","$♁$","$☿$","$♀︎$","$☾$","$♂︎$","$♃$","$♄$","$♆$","$⛢$"]
for ind in range(7):#mlts.shape[2]):
    if ind != 4: # don't show moon, as it overlaps with earth
        ax_3d.plot(
            mlts[0,0, :, ind]/au,
            mlts[0,1, :, ind]/au,
            mlts[0,2, :, ind]/au,
            "--",
            color="black",
        )
        ax_3d.plot(
            mlts[0,0, 0, ind]/au,
            mlts[0,1, 0, ind]/au,
            mlts[0,2, 0, ind]/au,
            marker="o",
            markersize=20,
            color="black",
        )
        ax_3d.plot(
            mlts[0,0, 0, ind]/au,
            mlts[0,1, 0, ind]/au,
            mlts[0,2, 0, ind]/au,
            marker=symbols[ind],
            markersize=15,
            color="white",
        )
ax_3d.set_box_aspect([1,1,1])  
ax_3d.set_xlabel("x (AU)")
ax_3d.set_ylabel("y (AU)")
ax_3d.set_zlabel("z (AU)")

plt.show()


h.close()
