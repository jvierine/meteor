import numpy as n
import h5py
import matplotlib.pyplot as plt

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

#plt.style.use('dark_background')
h=h5py.File("combined_20221212.h5","r")
lat=h["sc_lat"][()]
lon=h["sc_lon"][()]
vel=h["vels"][()]/1e3



R=1
# sphere
theta=n.pi*lat/180.0
phi=n.pi*lon/180.0
x = R * np.cos(theta) * np.cos(phi)
y = R * np.cos(theta) * np.sin(phi)

z = R * np.sin(theta)

# create 3d Axes
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')


img = n.zeros([100,100,3])
img[:,:,:]=1.0

# define a grid matching the map size, subsample along with pixels
theta = np.linspace(0, np.pi, img.shape[0])
phi = np.linspace(0, 2*np.pi, img.shape[1])

count = 180 # keep 180 points along theta and phi
theta_inds = np.linspace(0, img.shape[0] - 1, count).round().astype(int)
phi_inds = np.linspace(0, img.shape[1] - 1, count).round().astype(int)
theta = theta[theta_inds]
phi = phi[phi_inds]
img = img[np.ix_(theta_inds, phi_inds)]

theta,phi = np.meshgrid(theta, phi)
R = 1

# sphere
ix = R * np.sin(theta) * np.cos(phi)
iy = R * np.sin(theta) * np.sin(phi)
iz = R * np.cos(theta)

#ax.plot_surface(ix.T, iy.T, iz.T, facecolors=img, cstride=1, rstride=1,shade=False)

ax.scatter(x, y, z, s=1, c=vel) # we've already pruned ourselves

# make the plot more spherical
ax.axis('scaled')

plt.show()
