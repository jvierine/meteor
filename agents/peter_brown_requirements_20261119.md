# Peter Brown / Yung Kipreos catalogue requirements

Reviewed 19 November, and reread the full live subject-matched thread across
Inbox and Sent Items on 20 November 2026 (four matching messages):

- Peter's 4 November message, quoted in Daniel's 12 November reply
  (INBOX UID 246749, subject `MAARSY orbits and data format`).
- Juha's 18 November reply, quoted in Peter's reply that day.
- Peter's 18 November reply (INBOX UID 247495), recommending unmodified WMPL.
- Juha's later 18 November sent reply (Sent Items UID 57429), promising to
  trace the specific released file and to use WMPL for at least the Geminids.
  The original 4 November message is available as a quotation in Daniel's
  reply, not as a separately received message in Juha's thread.

## Requested products and their definitions

1. Distinguish measured ground speed from geocentric speed. New products:
   `wmpl_v_ground` is the magnitude of the archived Earth-fixed velocity;
   `wmpl_vg` is WMPL's gravity/rotation-corrected geocentric speed. Both are
   in m/s and have `_sigma` and `_quantiles_025_50_975` datasets. The source
   state is the archived near-detection fit-reference state, not an inferred
   above-atmosphere state. The user accepts subsecond reference offsets.
   The tracked `collect_keps.py` and `collect_keps_all.py` exporters calculate
   legacy `vels` as `norm(msis_xhat[3:6])/1e3`: fitted ground-relative reference
   speed in km/s, despite the misleading local variable name `vg`. Do not use
   a fixed 1.8 km/s subtraction to obtain geocentric speed.
   This verifies the current tracked exporters, not the exact source revision
   of the older Zenodo file used by Peter; do not conflate that historical
   verification with the unambiguous definitions of this new catalogue.
2. Remove the ambiguous solar reference. Store detection/fit-reference Unix
   UTC, actual first fitted-pulse receive UTC separately, WMPL orbit epoch,
   solar longitude, and radiant longitude minus solar longitude at that same
   reference epoch. WMPL checks `Orbit.jd_ref` against the supplied epoch.
   There is no 0.01-AU backward integration or roughly 12-hour state here.
   This supplies Peter's requested *alternative* of detection-referenced
   longitude; it does not reconstruct historical `kep_t0` for the old orbits.
3. Use WMPL, as recommended on 18 November. The resident adapter calls the
   unmodified pinned upstream `calcOrbit`, with Earth rotation applied once.
4. Preserve reproducible elements and radiant coordinates. `wmpl_kep` is
   `[a_AU,e,i_deg,argperi_deg,node_deg,M_deg]`. Its sixth component is **mean
   anomaly**, unlike the old export's true anomaly. Heliocentric elements
   and geocentric radiant RA/Dec and ecliptic latitude use WMPL's J2000
   convention. Undefined elliptic mean anomaly is NaN, not zero.
5. Add uncertainty products. Correlated Gaussian draws use the full archived
   ECEF 6x6 covariance, including position-velocity terms. Outputs include
   full transformed covariance, marginal standard deviations, quantiles,
   finite-draw counts and empirical radiant angular radii. Angular wraps are
   handled before statistics. These are propagated **conditional archived-fit
   uncertainties**, not a validation of the source covariance or total errors:
   calibration, alias, atmospheric/model and clock systematics are not added.
   Earlier bootstrap work documented limitations of the old fit covariance;
   the current explicit user decision is to propagate that existing covariance,
   not restart fits. Timestamp uncertainty is unavailable and recorded as NaN.
6. Address their reported daily radiant variations (~1.1 degrees longitude,
   ~0.9 degrees latitude). Supply epochs, radiant coordinates, apparent radiant
   elevation and covariance so this can be tested, separating solar-longitude
   evolution from elevation dependence. This conversion does **not** establish
   the cause or remove the effect. No receiver calibration or steering offset
   is applied in this run. Do not claim corrected radiants solve that issue.

## Current scope and delivery

The completed 48-rank Rust MPI run covers all **417,621** archived accepted
November/December entries across available years, including the 2016--2023
Geminids relevant to Peter's request and available 2024 entries. It is not a
new conversion of the other ten calendar months. No new shower/speed/quality
cut removes rows; invalid states/orbits remain with NaNs and quality flags.

Run root on Revontuli:
`/mnt/data/juha/maarsy_phase_study/wmpl_ecef_novdec_20261119/retry_v3`.
Unit: `maarsy-wmpl-ecef-novdec-20261119-v3`.
Final monthly products: `full/catalogues/maarsy_YYYYMM_wmpl.h5`.
Only `full/completion.json` confirms the complete population is assembled.
Do not modify the numerical results or source ECEF file for packaging.

Before delivery: verify source-row conservation, requested field aliases,
units/element order, identical state/orbit reference epochs, uncertainty versus
covariance agreement, and missing-value flags. Include a concise data dictionary
and the limitations above. These products are new WMPL results, not silently
relabelled legacy REBOUND elements. Publishing/sending to Peter still needs
the user's explicit approval; no email has been sent by this audit.

## Completed product checks

The read-only Rust `maarsy_wmpl_ecef_audit` passed all 16 completed pilot
catalogues (one sampled event per available November/December month). Checks
covered the parameter-array dimensions, requested scalar fields and spelling
aliases, state/orbit reference-epoch identity, unknown clock uncertainty as
NaN, ground speed versus the archived ECEF velocity, and marginal standard
deviations versus covariance diagonals. One pilot event retained a quality
flag; passing the structural audit does not make a flagged orbit reliable.
This is not an independent physical validation of WMPL or source covariance
coverage. On 20 November the same audit passed all 417,621 rows of all 16
completed monthly files; assembly preserved every source row, including
37,135 quality-flagged entries. Runtime was 14,945.8 seconds.
