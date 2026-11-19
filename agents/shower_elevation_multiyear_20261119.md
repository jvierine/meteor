# Multi-Year Shower Elevation Study

Scope: extend the December-2022 radiant-elevation diagnostic to available
Geminid years and other well-sampled showers. Keep this separate from the
full-month WMPL and trajectory-development work in the other chat.

## Verified Census

Native MPI census of 45 shower/year combinations, 2016--2024. Source files:
`/mnt/data/juha/maarsy/YYYY/MM/std_kep_collect.h5` on Revontuli.
The census only transforms legacy states to celestial radiants; it does NOT
constitute GCRS entry refits or final moving-reference shower selection.
All data products are HDF5; JSON contains run and plotting metadata.

Provisional 5-degree nominal-peak-radiant counts with both legacy coordinate
standard deviations below 0.5 degree:

- GEM: 1898 (2016:156, 2017:199, 2018:203, 2019:186, 2020:181,
  2021:0, 2022:431, 2023:476, 2024:66).
- ETA: 651; PER: 901; ORI: 575; QUA: 242.

Zero denotes no candidate in the tested dates, not proof of no observations
at any other epoch. Missing catalogues are recorded separately in inventory.json.
Nominal peak radiants and speeds follow the IMO 2026 calendar, except the
Geminid center retains the existing 2022 pilot convention. The deliberately
broad resource screen is 15 degrees and +/-10 km/s. These are not final
membership or contamination-corrected counts.

## Processing

`maarsy_shower_refit` takes the broad-screen candidates with positive finite
legacy max(sigma_longitude,sigma_latitude)<0.5 degree: 6649 source events.
Source events and their 35 monthly calibrations were initially staged in error;
the user clarified that Avaruus already sees the shared archive. All subsequent
reads must use `/nfs/revontuli/data/juha/maarsy` directly, and the staged source
directories on this Mac and Avaruus are removed. Retain derived products only.
Rust performs HDF5 I/O, peak-anchored hex/anemone alias imaging,
paired original/monthly-calibrated GCRS fits, MSIS 2.1, and celestial transforms.
The original pulse mask is fixed between phase comparisons. Native local
covariance is stored but must not be advertised as total systematic uncertainty.

Pilot: 20 evenly spaced broad candidates each from GEM 2018 and ETA 2018,
4 native Rust MPI ranks on Avaruus. All 40 events produced both fits; the
independent native audit found 0 missing, 0 nonconverged fits, and 0 nonfinite
radiants. This validates pipeline operation, not an absolute pointing solution.

Full run: `rust/ops/maarsy_shower_elevation.sh`, 128 native MPI ranks on Avaruus.
Started as `maarsy-shower-elevation-multiyear-20261119.service`, verified active
and running; log is `paired_fits.log`. Source transfer was verified with a
second explicit no-multiplexing rsync dry run: all 6684 files matched, 0 files
needed transfer, 2156961153 total source bytes. An earlier rsync SSH connection
lingered after its transfer processes exited; it was closed only after verifying
the complete manifest independently. The source archive is NFS-mounted on
Avaruus at `/nfs/revontuli/data` from `10.228.2.30:/mnt/data`.
The initial paired run finished with 6647 events completed, 2 missing/failed,
0 nonconverged saved fits, and 0 nonfinite saved radiants. Existing completed
fits are preserved. Their `source_event` metadata retains the historical staging
path; resolve that prefix to the shared archive, not to a new source copy.
Revontuli is busy with a separate 88-rank WMPL run;
do not stop it or oversubscribe it with another large fitting campaign.

Run directories:
- Revontuli: `/mnt/data/juha/maarsy_phase_study/shower_elevation_multiyear_20261119`
- Avaruus: `/home/juha/maarsy_phase_study/shower_elevation_multiyear_20261119`
- Local: `/Users/jvi019/src/meteor/results/shower_elevation_multiyear_20261119`

## Required Analysis After Paired Fits

1. Validate moving shower-reference membership using original-phase GCRS
   radiants and geocentric speed, then hold event membership fixed between
   comparisons. Do not call the nominal census cone final membership.
2. Plot actual ecliptic latitude and ground speed against apparent radiant
   elevation angle, not solar time. Keep the original-phase elevation predictor
   fixed, and show bootstrap uncertainty of bin medians.
3. Analyze years separately, plus a pooled shower comparison. Retain solar
   longitude and intrinsic shower drift so seasonal evolution is not silently
   absorbed into steering. Quantify available elevation range per shower/year.
4. Estimate steering from latitude dependence only. Longitude is not part of
   the requested steering objective or scan figure. Use nonlinear native refits
   to verify local sensitivity-grid optima, and event-bootstrap the offset.
5. Do not overwrite monthly phase_calibration.h5 with inferred steering offsets.

The multi-year latitude/steering result is NOT completed by the census or by
the paired-refit stage. There is currently no validated multi-year steering
offset or identified physical explanation for the elevation dependence.
