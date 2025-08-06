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

# Create the 2D histogram with marginal histograms
# kind='hist' specifies that the joint plot should be a 2D histogram
# and the marginals should be 1D histograms.
vel_bins=n.arange(0,80)
hgt_bins=n.linspace(70,135,num=70)
vg = r["vg"]
h0 = r["h0"]/1e3

fig = plt.figure(figsize=(244/72, 244/72))
gs = gridspec.GridSpec(2, 1, height_ratios=[1, 2], hspace=0.0)
ax2 = fig.add_subplot(gs[1])
# Top 1D histogram (velocity only)
ax1 = fig.add_subplot(gs[0],sharex=ax2)
counts,bins=n.histogram(vg,bins=vel_bins)
ax1.stairs(counts,bins,label=r"$w=1$")#, color='skyblue', edgecolor='black')
ax1.set_yscale("log")
ax1.set_ylim([1e3,1e6])
bin_vel=0.5*(bins[0:(len(bins)-1)]+bins[1:len(bins)])
#
# 1/(bin_vel**3)
#
ax1.stairs(counts*(60**3/(bin_vel**3)),bins,label=r"$w=v^{-3}$")
ax1.legend(frameon=False,ncol=2,loc="upper right",handlelength=0.8,borderpad=0.1,labelspacing=0.1,columnspacing=0.5)
ax1.set_ylabel("Count per km/s")
ax1.tick_params(labelbottom=False, bottom=False)
ax1.grid(True,linestyle='--', alpha=0.7)

#ax1.set_xticks([])  # Hide x-ticks to avoid redundancy
# Middle (spacer)
#ax1_spacer = fig.add_subplot(gs[1])
#ax1_spacer.axis('off')  # Empty spacer to create visual separation

# Bottom 2D histogram (velocity vs. height)

h = ax2.hist2d(vg, h0, bins=[vel_bins, hgt_bins], cmap='viridis',norm=mcolors.LogNorm())
ax2.grid(True,linestyle='--', alpha=0.7)
#fig.colorbar(h[3], ax=ax2, label="Count")
ax2.set_xlabel("Initial velocity (km/s)")
ax2.set_ylabel("Initial height (km)")

plt.tight_layout()
plt.savefig("figs/phists.png",dpi=300,bbox_inches='tight')
plt.close()
#plt.show()

