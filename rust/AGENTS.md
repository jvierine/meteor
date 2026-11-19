# Native MAARSY Processing

- Production numerical processing and all HDF5 reading/writing run in Rust.
- MPI workers must be standalone Rust executables, not Python workers using FFI.
- Python is retained as a scientific reference and may orchestrate commands only.
- Use the pinned `jvierine/rmsis` dependency. Do not substitute MSISE-00 for the
  current MSIS 2.1 model without explicit agreement and a documented comparison.
- Preserve the monthly calibration and Geminid scientific scope, accepted-event
  selection, every available detected pulse, linear per-pulse SNR weights, and
  raw cross-phase/SNR sidecars. Never replace these with event-peak sampling.
- Keep source events read-only; write atomic HDF5 products into a new run folder.
- Publish code through Git push/pull; rsync is only for data products.
- On Avaruus, read MAARSY source events and monthly calibrations directly from
  `/nfs/revontuli/data/juha/maarsy` (NFS export of Revontuli `/mnt/data`).
  Do not copy or stage raw/source events on this Mac or on Avaruus. Keep only
  derived analysis products in study result directories.
