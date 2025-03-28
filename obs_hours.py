import level2_keps as l2k
import numpy as n
import matplotlib.pyplot as plt
import stuffr
import numpy as np
from astropy.time import Time
from astropy.coordinates import get_sun
import astropy.units as u

r=l2k.merge_keps()

t0=r["t0"]
dts=t0.astype('datetime64[s]')
n_days=int((n.max(t0)-n.min(t0))/(24*3600))
n_hours=int((n.max(t0)-n.min(t0))/(3600))

h,be=n.histogram(t0,bins=n_hours)
print(len(h))
print(len(be))
idx=n.where(h>0)[0]
times=be[idx]
htimes = Time(times, format='unix')
hsun_coords = get_sun(htimes)
# Extract solar longitude in degrees
hsolar_longitudes = hsun_coords.ra.to(u.deg)  # Right Ascension (RA) in degrees

plt.subplot(311)
plt.hist(hsolar_longitudes,bins=360)
plt.ylabel("Hours of obs time")
plt.xlabel("solar longitude")

plt.subplot(312)
plt.hist(dts,bins=n_days)
plt.ylabel("Counts per day")
plt.xlabel("Time")
#plt.show()

# Convert to Astropy Time object
time = Time(t0, format='unix')

# Get the Sun's position
sun_coords = get_sun(time)

# Extract solar longitude in degrees
solar_longitudes = sun_coords.ra.to(u.deg)  # Right Ascension (RA) in degrees
plt.subplot(313)
plt.hist(solar_longitudes,bins=360)
plt.ylabel("Counts per deg")
plt.xlabel("solar longitudew")
plt.show()
