# Yearly Geminid Receiver Offsets

Latest user direction: estimate the receiver-coordinate offset separately for
each year from the existing Geminid data, then apply it to all Geminids that
year. Do not redo raw processing, interferometry or trajectory fits.

Native Rust executable: `maarsy_geminid_years_fixed --optimize` (the name retains
the original fixed-correction plotting mode; the optional search only transforms
existing states). Shared inputs on Avaruus:
`/nfs/revontuli/data/juha/maarsy/YYYY/12/std_kep_collect.h5`.
Read-only; no source-event copies on either computer.

Selection: recompute geocentric radiants from archived fitted ENU states;
select a fixed 5-degree cone about the GMN time-dependent radiant and
30--40 km/s geocentric speed, within the reference table's solar-longitude
coverage. Remove duplicate event names. These year comparisons consistently
use archived catalogue states, not the newer re-imaged 980-event December-2022
sample; consequently 2022 has 957 events here, rather than 980.

Offset objective: use only events with both positive finite legacy coordinate
standard deviations below 0.5 degree. Equal-weight RMS of latitude-bin medians
about their mean, fixed 10-degree apparent-elevation bins with >=5 events.
No longitude objective. Evaluate the corrected-state geocentric radiant at
every 0.05-degree grid point. Most years use a 1-degree cone; the 2024 search
was expanded to 2 degrees because its first minimum hit the boundary.

All selected Geminids are plotted and corrected irrespective of uncertainty.
Apply the same direction-cosine map to position and its exact time derivative
to velocity; this preserves range and radial speed. Recompute Earth rotation
and the geocentric incoming asymptote. The transmit beam stays physically
unchanged. Each yearly baseline was checked through independent state-to-GCRS
and geocentric-radiant conversion implementations before searching.

Results (east/north in degrees; RMS on the calibration subset in degrees):

| Year | All Events | Calibration Events | East | North | RMS Before | RMS After |
|------|------------|--------------------|------|-------|------------|-----------|
| 2016 | 398 | 172 | +0.60 | -0.35 | 0.285 | 0.114 |
| 2017 | 580 | 225 | -0.70 | 0.00 | 0.188 | 0.110 |
| 2018 | 607 | 223 | +0.45 | 0.00 | 0.114 | 0.048 |
| 2019 | 484 | 208 | +0.05 | -0.15 | 0.118 | 0.068 |
| 2020 | 538 | 208 | -0.25 | 0.00 | 0.173 | 0.138 |
| 2022 | 957 | 438 | +0.60 | -0.20 | 0.176 | 0.039 |
| 2023 | 1130 | 526 | +0.55 | -0.30 | 0.302 | 0.181 |
| 2024 | 193 | 65 | +1.70 | -0.90 | 0.905 | 0.344 |

No selected 2021 events in the available catalogue/reference window. No
scientific uncertainty interval for the offsets is implied by grid spacing.

HDF5 numerical outputs remain on Avaruus:
`/home/juha/maarsy_phase_study/geminid_yearly_receiver_offsets_20261119/YYYY/`.
Native plot specifications and summaries were retrieved to
`results/geminid_yearly_receiver_offsets_20261119` locally. Render with
`rust/phase_figures/make_geminid_yearly_plots.py` under conda base; it only
orchestrates Rustplotlib, ImageMagick montage and Ghostscript PDF assembly.
Shared plot limits and the GMN beta reference at solar longitude 262 degrees
are used throughout. No memo changes or TeX builds were made for these plots.

## All Years Pooled

At the user's request the eight years were also pooled into one sample with
one common offset. Invoke the same native binary with `--pool --optimize`.
The yearly state transformations are inverted first, so year-specific offsets
are NOT stacked into the pooled correction. All 4887 reconstructed baseline
radiants reproduce the original beta values to a maximum of 4.09e-14 degree.
One common search using 2065 well-constrained events gives E=+0.60 degree,
N=-0.25 degree; the calibration-subset latitude-bin RMS decreases from
0.18582 to 0.10726 degree. Apply that single offset to all 4887 Geminids.

Server products remain in the run's `pooled/` directory. Local plotting inputs
and final figures are in `results/geminid_yearly_receiver_offsets_20261119/pooled/`.
Only derived plotting inputs were transferred. Raw measurements and fitted
catalogues stay on the server/shared disk. No raw processing or refits.
