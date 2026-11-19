# Independent hexagon/anemone audit, December 5–16, 2022

All 1,263 paired events were checked, retaining December 12 and all recorded
pulses. Sources and existing fit files were read-only. Production processing and
HDF5 I/O were native Rust on Revontuli, bounded to 16 MPI ranks. Run v2 consumed
29 CPU seconds, 10 wall seconds and 1.3 GB peak RAM.

- Code: `rust/src/bin/maarsy_hex_diagnostics.rs`; plotting:
  `rust/catalogue_figures/src/hex.rs`.
- Results root on Revontuli:
  `/mnt/data/juha/maarsy_phase_study/geminid_review_dec2022_20261118/hex_diagnostics_v2_20261119`.
- Local data: `results/geminid_review_dec2022_20261118/hex_diagnostics_v2_20261119`.
- All-event summary and 15 example event sidecars were copied locally; the full
  210 MB voltage/cross-phase bundle stayed on Revontuli.
- Independent hex solution uses three normalized calibrated cross-phases and
  maximizes their mean real residual phasor (mean cosine), not a probability.
  All aliases within 60 degrees of zenith are enumerated. The strongest-pulse
  hex alias nearest zenith anchors the diagnostic; subsequent pulses choose the
  alias nearest that fixed hex anchor. There is no anemone guide. This prior
  cannot prove the true branch for a source outside the central hex cell.
- A separate nearest-hex-alias-to-anemone statistic measures consistency but
  is explicitly dependent on the already selected anemone position.
- Phase surfaces cover ±sin(35 degrees) per coordinate at the strongest pulse.
  Position plots show original trajectory-mask pulses; stronger quartile is dark.
  Projection is measured slant range times physical ENU direction cosines.
- Hex lengths: 10.586, 10.580, 10.580 m. Anemone baselines: 28–56 m.

There are 47 recalibrated beta >=16-degree cases. Of these, 46 fail a moving
five-degree Geminid cone evaluated on the original catalogue-reference state;
the remaining one is 20221214_132215516_event.ud3.h5 (beta 27.733 degrees).
That event has 13.323-degree median nearest-hex separation in the strongest
quartile and 12.420-degree median selected anemone zenith angle. Hex residual
phase agreement at the selected anemone direction is mostly negative, whereas
the separately fitted hex phases agree well. Its correct physical branch is
NOT established; do not interpret the extreme radiant as a validated Geminid.
Sidelobe contamination or an imaging branch failure remains plausible.

High-beta cohort median strong-pulse mismatch: 1.659 degrees; beta 10–12 control
cohort: 0.689 degrees. These are empirical discrepancies, not uncertainties or
independent-event tests. No selection was tightened before computing this audit.

## Published versus legacy behavior

The committed re-imager first keeps anemone candidates within 0.02 of its best
normalized modulus-squared response, then uses hex response as the tie-breaker.
Refinement uses anemones alone. Continuity propagates from the strongest pulse.
This is not a hard short-baseline veto. The independent diagnostic uses a
different explicitly labeled phase-agreement score; it does not silently change
the published fits or replace the dirty `study/alias.rs` work from another chat.

Committed legacy `simple_image.py` estimates hex positions separately and uses
them to center anemone imaging only when `--hex-center-anemone` is enabled. The
committed option defaults false. This alone does NOT prove historical run flags.
Legacy l/m swapping is not physical ENU; diagnostic plots use physical East/North.

## Moving membership

GMN GEM reference table from unmodified WMPL is copied into HDF5. It is external
to MAARSY, not fitted to these observations. Interpolate SCE longitude/beta at
detection solar longitude, take a spherical five-degree cone and unchanged
30–40 km/s geocentric speed limits, using the original reference state once.
This yields 932 paired events, including 212 on December 12. The existing broad
selection remains a completeness boundary; absent source events were not refit.
The summary CLI now supports `--moving-reference gmn_reference.h5`; run results
are in `dec05_16_moving/`. Prior fixed-cone sensitivity figures are still labeled
with their original 867-event sample and have not been silently replaced.

Tests: independent synthetic hex direction and exact aliases; moving cone epoch
dependence and longitude wrap. Both passed. The main memo adds the checks on
pages 12–14; a separate 15-event PDF contains all selected position comparisons.

User review subsequently rejected Figures 13–14 as uninformative. They are now
removed from the main memo, including the abstract's claim that a particular
outlier is identified as unreliable. The measurements remain archived, but are
not a validated sidelobe/alias classification. The replacement is a proposed
event-level quality method using SNR, joint short/long-baseline branch support,
phase consistency and the transmit pattern, with distinct suspected-alias,
suspected-sidelobe and inconclusive flags. Threshold validation and the new
classifier are NOT implemented by this prose update. December 12 is present:
212/867 fixed-cone events, 212/932 moving-cone events, and 285/1263 broad events.
Timestamp counts and the exact memo assets were checked; daily, speed,
refraction and pointing plots match their all-date sources.
