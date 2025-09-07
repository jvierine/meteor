import numpy as n
import level2_keps as l2k
import matplotlib.pyplot as plt

#import seaborn as sns
import matplotlib.gridspec as gridspec
import matplotlib.colors as mcolors

# in points - start with the body text size and play around
SMALL_SIZE = 9
MEDIUM_SIZE = 9
BIGGER_SIZE = 9


import matplotlib.font_manager
matplotlib.font_manager.findSystemFonts(fontpaths=None, fontext='ttf')
fpaths = matplotlib.font_manager.findSystemFonts()

#for i in fpaths:
 #   f = matplotlib.font_manager.get_font(i)
  #  print(f.family_name)


plt.rc('font', family="Nimbus Roman")
plt.rc('font', size=SMALL_SIZE)          # controls default text sizes
plt.rc('axes', titlesize=SMALL_SIZE)     # fontsize of the axes title
plt.rc('axes', labelsize=MEDIUM_SIZE)    # fontsize of the x and y labels
plt.rc('xtick', labelsize=SMALL_SIZE)    # fontsize of the tick labels
plt.rc('ytick', labelsize=SMALL_SIZE)    # fontsize of the tick labels
plt.rc('legend', fontsize=SMALL_SIZE)    # legend fontsize
plt.rc('figure', titlesize=BIGGER_SIZE)    

# Generate some sample data
r=l2k.merge_keps()

v1=n.sqrt(r["a_msis_state"][:,3]**2+r["a_msis_state"][:,4]**2+r["a_msis_state"][:,5]**2)
v0=n.sqrt(r["msis_state"][:,3]**2+r["msis_state"][:,4]**2+r["msis_state"][:,5]**2)

fig = plt.figure(figsize=(244/72, 244/72))
fig.hist2d(v0/1e3,n.log10((v1-v0)/v0),bins=[n.linspace(0,80,num=100) , n.linspace(-3,0,num=100)])
#plt.colorbar()
plt.show()
