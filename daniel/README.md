# Orbit determination

## Install

```bash
pip install -r requirements.txt
```

## Running it

Orbit determation for positions and velocities in ENU. E.g.:

```bash
mpirun -np 8 python3 orbit_det_combined.py de430.bsp ./results ../geminids2022/combined_2023_12.h5
```
Get de430.bsp from Naval Observatory if needed (SPICE kernel data file). This 

Collect results into one place:
```bash
python3 orbit_det_combined_collect.py ./results/combined ./results/combined_results.h5
```
Plot them (for example):
python3 plot_orbit_det_combined.py results/{combined_results.h5,plots}
