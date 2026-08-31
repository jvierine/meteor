# Halley dust dispersion experiment

`halley_dust_model.py` tests whether planetary perturbations, particularly
Jupiter-driven nodal precession, can reproduce the present-day dispersion of
Eta Aquariid-like orbits.

The program initializes the Sun, all eight planets, the Moon, and 1P/Halley at
2025-01-01 using JPL Horizons. The outer planets are represented by their system
barycentres. It then:

1. integrates the planets and nominal Halley orbit backwards to 1, 10, 100, and
   500 kyr;
2. releases ensembles of 100, 300, and 1000 micrometre massless grains at
   Halley's position and velocity, with small isotropic ejection velocities;
3. integrates each ensemble back to 2025 under planetary gravity, radiation
   pressure, and Poynting--Robertson drag; and
4. writes present-day orbit projections, node--inclination plots, an HDF5 result
   file, and a CSV table of the dispersion.

Run the requested experiment with:

```bash
python halley_dust_model.py
```

The default calculation is large: a 3.6525-day step over the longest backward
and forward branches entails tens of millions of integration steps. Start with
a small validation run:

```bash
python halley_dust_model.py \
    --ages 10 100 \
    --particles-per-size 4 \
    --checkpoint-years 10 \
    --output-dir halley_dust_output/test
```

Useful options include `--dt-days`, `--particles-per-size`, `--ejection-speed`,
`--density`, and `--seed`. The initial Horizons state is cached in the output
directory, so subsequent runs at the same epoch do not require network access.

The principal outputs are:

- `halley_dust_orbit_comparison.pdf`: four release ages in a common orbital
  projection;
- `halley_dust_orbit_comparison_full.pdf`: adaptive full-orbit views that show
  the particle aphelia;
- `halley_dust_orbits_*yr.pdf`: single-panel, single-column versions;
- `halley_dust_node_dispersion.pdf`: present-day longitude of ascending node
  versus inclination;
- `dispersion_summary.csv`: circular standard deviation of the node and standard
  deviation of inclination by age and size; and
- `halley_dust_results.h5`: final states, effective osculating elements, particle
  sizes, beta values, and survival flags.

## Interpretation limits

This is an exploratory age--dispersion model, not a deterministic reconstruction
of ancient Halley apparitions. The nominal comet trajectory becomes chaotic
after planetary encounters, and the calculation omits cometary outgassing,
fragmentation, stellar encounters, and Galactic tides. Consequently, agreement
at 100 or 500 kyr should be interpreted as a characteristic dynamical timescale,
not a uniquely determined physical release epoch. A production study should
also repeat the calculation over clones drawn from Halley's orbital covariance
and test timestep and integrator convergence.

The Horizons comet query is pinned to `DES=1P;CAP`, and every fresh or cached
initialization must pass a Halley-orbit sanity check. This avoids the ambiguous
query `1P`, which can be resolved as an unrelated major body by current
Horizons/REBOUND versions.

## Fast secular comparison

`halley_secular_model.py` is a fast control calculation using Fitzpatrick's
Jupiter-only, test-particle Laplace--Lagrange equations plus orbit-averaged
Poynting--Robertson drag. It uses the same default ages, particle sizes,
ensemble size, density, ejection-speed scaling, and random seed:

```bash
python halley_secular_model.py
```

Its separate output directory, `halley_dust_output/secular/`, contains a common
Jupiter-scale orbit plot, an adaptive full-aphelion plot, single-age orbit
plots, a node--inclination plot, HDF5 results, and a dispersion CSV. Dust
is released at the modeled comet perihelion. By default, an unbound release
stops with an error; particles approaching the secular singularity at
Jupiter's semimajor axis are marked as lost.

This model is diagnostic only. Linear secular theory assumes small
eccentricities and inclinations and omits close encounters and mean-motion
resonances. Halley's approximately \(e=0.967\), \(i=162\) degree,
Jupiter-crossing orbit violates all of these assumptions. The result may reveal
the scale of smooth Jupiter-driven precession, but cannot determine the stream
age or replace the REBOUNDx calculation.

The default 100, 300, and 1000 micrometre sizes are bound under radiation
pressure at Halley's perihelion for the assumed density of 1000 kg m$^{-3}$.
Both programs calculate the release energy using the reduced solar gravity
$GM_\odot(1-\beta)$ and stop by default if any requested grain is unbound.

The secular coefficients follow Fitzpatrick's test-particle equations
10.85--10.95:
https://farside.ph.utexas.edu/teaching/celestial/Celestial/node92.html

## Gaussian orbit-averaged comparison

`halley_gauss_model.py` is the nonlinear secular alternative for Halley's
large eccentricity and retrograde inclination. It samples both the meteoroid
and Jupiter on eccentric-anomaly grids with the exact Keplerian time weights,
double-averages Jupiter's direct and indirect heliocentric acceleration, and
inserts the averaged radial,
transverse, and normal components into Fitzpatrick's Gauss planetary equations
(I.53--I.58). The Poynting--Robertson terms are Fitzpatrick's orbit-averaged
Equations (10.183) and (10.185):

```bash
python halley_gauss_model.py
```

The defaults run 1, 5, 10, 20, ..., 100 kyr for bound 100, 300, and 1000
micrometre grains. The calculation uses 192 eccentric-anomaly points per ring, a
200-year RK4 step, and 0.1 au Plummer softening. Use `--quadrature`,
`--step-years`, and `--softening-au` for convergence tests. The softening is an
explicit numerical regularization of the intersecting Halley and Jupiter
rings; it is not a model of individual encounters. Like any double-averaged
secular calculation, this model omits close encounters and mean-motion
resonances.

Radiation pressure is included through the reduced central gravity
$GM_\odot(1-\beta)$ when each size is released and evolved. The default grains
remain bound; PR drag then decreases their semimajor axes and eccentricities.

For the 100 kyr, 300 micrometre endpoint, 192 and 384 points agree to 0.003 au
in semimajor axis, 0.0005 in eccentricity, and about 0.6 degrees in orbital
orientation. A 96-point run follows a different long-term angular branch and
should be treated only as a quick preview.

Fitzpatrick's source chapters are:

- https://farside.ph.utexas.edu/teaching/celestial/Celestial/node164.html
- https://farside.ph.utexas.edu/teaching/celestial/Celestial/node95.html

## Controlled direct--secular comparison

`halley_release_catalog.py` reconstructs the Halley orbit and dust osculating
elements at 1, 5, 10, 20, and 100 kyr. `halley_gauss_from_catalog.py` starts the
Gaussian calculation from those exact release elements, ensuring that the
direct and averaged propagations differ only after release. Finally,
`compare_halley_models.py` produces the $Q$-versus-time, $\Delta Q$-versus-size,
and side-by-side orbit figures.

The equations, numerical choices, results, and limitations are documented in
`HALLEY_DUST_DYNAMICS_MEMO.md`.
