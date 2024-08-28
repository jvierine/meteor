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

### Determine orbital elements using Rebound
<code>
orbit_det.py -c config.ini
</code>

### Propagate orbit and create orbit file (optional, not well though out yet!)

<code>
orbit_propagate.py -c config.ini
</code>


