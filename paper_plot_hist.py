import numpy as n
import level2_keps as l2k
import matplotlib.pyplot as plt

#import seaborn as sns
import matplotlib.gridspec as gridspec
import matplotlib.colors as mcolors
# Generate some sample data
r=l2k.merge_keps()

# Create the 2D histogram with marginal histograms
# kind='hist' specifies that the joint plot should be a 2D histogram
# and the marginals should be 1D histograms.
vel_bins=n.arange(5,80)
hgt_bins=n.linspace(70,135,num=70)
vg = r["vg"]
h0 = r["h0"]/1e3

fig = plt.figure(figsize=(8, 6))
gs = gridspec.GridSpec(2, 1, height_ratios=[1, 2], hspace=0.0)
ax2 = fig.add_subplot(gs[1])
# Top 1D histogram (velocity only)
ax1 = fig.add_subplot(gs[0],sharex=ax2)
ax1.hist(vg, bins=vel_bins)#, color='skyblue', edgecolor='black')
ax1.set_ylabel("Count/km")
ax1.tick_params(labelbottom=False, bottom=False)
#ax1.set_xticks([])  # Hide x-ticks to avoid redundancy
# Middle (spacer)
#ax1_spacer = fig.add_subplot(gs[1])
#ax1_spacer.axis('off')  # Empty spacer to create visual separation

# Bottom 2D histogram (velocity vs. height)

h = ax2.hist2d(vg, h0, bins=[vel_bins, hgt_bins], cmap='viridis',norm=mcolors.LogNorm())
#fig.colorbar(h[3], ax=ax2, label="Count")
ax2.set_xlabel("Initial detection velocity (km/s)")
ax2.set_ylabel("Initial detection height (km)")

plt.tight_layout()
plt.savefig("figs/phists.png",dpi=300)
plt.show()

