# MAARSY Meteor Head Echo Processing Chain

<img width="606" alt="Screenshot 2024-08-27 at 09 32 51" src="https://github.com/user-attachments/assets/c3d400d7-80b1-4517-82dd-9df48cce12c0">

(c) Juha Vierinen, Daniel Kastinen, and numerous colleagues at IAP Kuhlungsborn

## Programs

The programs are intended to be run in the following sequence. 

### Calculate range-Doppler matched filter bank and cross-correlations for imaging

<code>
simple_stupid.py -c config.ini
</code>

### Image position of echo

<code>
simple_image.py -c config.ini
</code>

### Fit trajectory using MSIS atmospheric drag

<code>
msis_trajectory.py -c config.ini
</code>

### Collect fits to a file data_path/collect.h5

<code>
gather_results.py -c config.ini
</code>

### Based on data_path/collect.h5, determine good events with good fits

<code>
filter_interesting.py -c config.ini
</code>

### Determine orbital elements using WMPL

```sh
conda run -n base python orbit_det.py -c config.ini \
    --wmpl-root /path/to/WesternMeteorPyLib \
    --ephemeris /path/to/de430.bsp
```

This writes separate event HDF5 results and a combined WMPL catalogue. See
[the Python WMPL pipeline](WMPL_PIPELINE.md) for parameters, uncertainties and
the optional above-atmosphere calculation. The historical REBOUND program
is retained as `orbit_det_rebound.py`.

### Legacy REBOUND orbit propagation (optional)

<code>
orbit_propagate.py -c config.ini
</code>

# Stuff to do

[https://onlinelibrary.wiley.com/doi/epdf/10.1111/j.1945-5100.2005.tb00363.x]

<img width="413" height="177" alt="Screenshot 2025-09-18 at 15 35 33" src="https://github.com/user-attachments/assets/ffb200d5-5107-4fcd-85ff-0e03c9f479d8" />

# dm/dt \propto c(v) * dn/dt = cp(v) \sigma 
# v = dx/dt
# dn/dt * (dt/dx) = dn/dx
# cp(v)\sigma / v = c(v)* dn/dt * (dt/dx) = c(v)*dn/dz

# r_M meteoroid radius
# n_0 peak electron density
# n_0 r_M^2


