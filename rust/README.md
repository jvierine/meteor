# Native MAARSY Kernels

Build and test:

```sh
cargo test --manifest-path rust/Cargo.toml
cargo build --release --manifest-path rust/Cargo.toml
conda run -n base python rust/test_reference.py
```

The shared library implements the complementary-code FFT matched-filter bank,
phase-only interferometric imaging, and weighted straight-line trajectory fits.
`native.py` checks dimensions before calling the C ABI. Python handles HDF5 and
MPI task scheduling; numerical kernels execute in Rust, one thread per rank.
The original Python processing remains unchanged as the reference.

The phase-drift study uses the native imaging and diagnostic straight-line
trajectory fits. The latter are explicitly not production MSIS drag fits.
Porting the full MSIS objective, atmosphere interpolation, optimiser, uncertainty,
and orbit interface remains necessary before replacing production trajectory
fitting. The FFT kernel is parity-tested but is not yet wired into the UD3 reader
and production cross-correlation extraction. Do not describe this initial kernel
port as a completed replacement of the full processing chain.

Run the read-only study with the base environment's Python on each MPI rank:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
mpirun -np 48 /home/julia/anaconda3/bin/python phase_calibration_study.py \
  --output /mnt/data/juha/maarsy_phase_study/20261118
```

One independent day is assigned per task, with one MPI rank per core. Products
are separate HDF5 files, atomically renamed on completion. Existing event files
are opened read-only. Calibration uses a deterministic 80/20 event holdout split;
both variants use the same accepted events and pulse masks. Beam centering fixes
an otherwise unidentifiable phase-gradient gauge, and is an explicit physical
assumption, not proof of the absolute pointing. Geminid comparison must use the
held-out sample and control for seasonal radiant evolution.
