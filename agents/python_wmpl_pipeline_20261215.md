# Python WMPL replacement, 15 December 2026

The user requested a Python-only replacement for the REBOUND orbit stage,
published on GitHub with links to msis_trajectory.py and wmpl_orbit_det.py.

`orbit_det.py` now delegates to `wmpl_orbit_det.py`. The former implementation
was copied to `orbit_det_rebound.py`, preserving the full pre-existing dirty
working file. Only the historical committed reference, with whitespace cleanup,
is staged for that legacy file; unrelated covariance changes remain uncommitted
in its working copy. Existing uncommitted msis_trajectory.py metadata is also
preserved. Do not accidentally stage those unrelated changes later.

The new path reads existing Python MSIS fits, calls unmodified WMPL directly
in Python, writes atomic HDF5 sidecars and a combined catalogue retaining
failed/skipped rows. It uses supplied-covariance Monte Carlo, not the November
block-bootstrap fitter. Six-dimensional marginal state draws are used for
detection-state orbits; the optional legacy reverse-MSIS step propagates all
seven fit parameters to the nominal atmospheric entry epoch shared by all draws.
Station, units, input hash, code hash, covariance limitations, valid counts,
angle conventions and separate detection/orbit epochs are stored in metadata.

Validation: nine unit/integration checks pass with upstream WMPL and DE430,
including agreement with the existing Python WMPL adapter, PSD/correlation
handling across mixed units, angle wrap, undefined hyperbolic anomaly,
common atmospheric epoch, source preservation, deterministic sampling and
combined-catalogue failure rows. The already-local fitted event
figs/20231212_013747786_event.ud3.h5 was exercised with detection and optional
above-atmosphere stages, saved samples, and combined output. Source events
were not modified. Derived smoke products are under /tmp/maarsy-wmpl-python-*.

Mac OpenMPI v5.0.8 fails during MPI_Init_thread with PML add procs error -13.
The same failure occurs for a minimal two-rank program importing mpi4py and
printing its rank, before any pipeline work. Forcing ob1/self,tcp did not fix
it. MPI execution is therefore unverified on this host; do not report it as
tested successfully. Serial execution and real WMPL conversion work. No server
job, full archive reprocessing or Zenodo publication was initiated by this change.
