# Native MAARSY Kernels

Build and test:

```sh
cargo test --manifest-path rust/Cargo.toml
cargo build --release --manifest-path rust/Cargo.toml
conda run -n base python rust/test_reference.py
```

The shared library implements the complementary-code FFT matched-filter bank,
phase-only interferometric imaging, and the full MSIS drag trajectory fitter.
`native.py` checks dimensions before calling the C ABI. Python handles HDF5 and
MPI task scheduling; numerical kernels execute in Rust, one thread per rank.
The original Python processing remains unchanged as the reference.

Propagation, atmosphere interpolation, the joint position/pulse-Doppler objective,
bounded multi-start optimisation and reference local covariance run natively.
The nonlinear optimiser is NLopt; it never calls Python during objective
evaluation. `test_drag_reference.py` checks recovery, objective agreement,
covariance and paired timings. `test_recorded_drag.py` additionally compares
against the actual Python model methods on recorded observations.

`refit_native.py` writes complete new event HDF5 files, retaining the source
measurements and original accepted-event/fitted-pulse selections. Use
`--full-months` for every accepted meteor in the requested months, or omit it for
the monthly/Geminid study sample. Old orbital/RCS products are removed from the
new files because they need regeneration; original files remain untouched.

`processing.py` connects the native FFT bank and selected-bin cross-correlations
into a bounded-memory range/Doppler measurement stage, preserving the reference
code-parity, range and pulse-lag conventions. Decoded voltage I/O remains outside
the module. The legacy raw-UD3 command-line driver is retained as a reference;
the native fitter reanalyses existing measurements without unnecessarily redoing
the raw-voltage matched filter.

Run the read-only study with the base environment's Python on each MPI rank:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
/home/julia/anaconda3/bin/mpiexec -n 48 /home/julia/anaconda3/bin/python phase_calibration_study.py \
  --height-model /home/j/src/meteor/fastenu2h-0.00.095.0.h5 \
  --output /mnt/data/juha/maarsy_phase_study/20261118_allpulse_native
```

One independent day is assigned per task, with one numerical thread per rank. Products
are separate HDF5 files, atomically renamed on completion. Existing event files
are opened read-only. Calibration uses a deterministic 80/20 event holdout split;
both variants use the same accepted events and pulse masks. Every detected pulse
with a finite cross-correlation is retained, including pulses outside the old
imaging coherence cut. Histograms and centering use linear per-pulse SNR weights,
not dB and not one point per meteor. Beam centering fixes
an otherwise unidentifiable phase-gradient gauge, and is an explicit physical
assumption, not proof of the absolute pointing. Geminid comparison must use the
held-out sample and control for seasonal radiant evolution.

The legacy Python atmosphere call reverses latitude/longitude arguments.
`--atmosphere-coordinates reference` reproduces that convention for parity tests;
the new default `site` uses the actual MAARSY coordinates. The choice is recorded
in HDF5. Both before/after variants use the same atmosphere convention.

The 48-rank `run_phase_study.sh` first saves every calibration day's accepted
events to `sidecars/*_cross_phases.h5`, then resumes calibration/fits, skipping
complete daily fit products, and finally generates the HDF5 summary. Each
sidecar contains raw (uncalibrated) complex cross-correlations and phases,
per-baseline validity, per-pulse linear SNR and time, source row/pulse indices,
the old imaging and trajectory masks, event offsets/IDs/epochs, geometry,
reference phase coefficients, source paths and revision. Original correlation
background and standard-deviation estimates are retained when available.
Rust extracts the phases; Python serialises HDF5. No original event is modified.
