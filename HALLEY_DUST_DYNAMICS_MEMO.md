# Memo: direct and secular evolution of dust released from 1P/Halley

Date: 2026-08-31

## Purpose

This memo compares two ways of propagating dust released from the orbit of
1P/Halley 1, 5, 10, 20, and 100 kyr before the reference epoch
2025-01-01:

1. direct numerical integration with REBOUND and REBOUNDx; and
2. a double-orbit-averaged Gaussian-ring calculation using the Gauss planetary
   equations and orbit-averaged Poynting--Robertson (PR) drag.

The controlled comparison initializes both forward calculations from the same
release catalogue: the same back-propagated Halley state, dust sizes,
radiation-pressure coefficients, and seeded ejection vectors. Thus, differences
after release reflect the propagation models rather than different initial
orbits. The original Halley orbit at every release epoch is included in the
orbit-comparison plot.

The completed direct run predates storage of release states in its HDF5 file.
Its release catalogue was therefore reconstructed with the same epoch,
Horizons target, planetary model, integrator, timestep, particle count, and
random seed. This reproduces the configured experiment but is not a bitwise
SimulationArchive replay. That distinction is immaterial at short ages but is
another reason not to interpret the single 100 kyr branch deterministically.

The primary diagnostic is the aphelion distance

$$
Q=a(1+e),
$$

shown both as present-day $Q$ versus propagation time and as
$\Delta Q=Q_{\rm now}-Q_{\rm release}$.

## Radiation pressure and PR drag

For a spherical particle of diameter $d$, density $\rho$, and radiation
pressure efficiency $Q_{\rm pr}$, the ratio of radiation pressure to solar
gravity is

$$
\beta = \frac{3L_\odot Q_{\rm pr}}
              {8\pi cGM_\odot\rho d}.
$$

For $\rho=1000$ kg m$^{-3}$ and $Q_{\rm pr}=1$, the sizes used in the main
comparison have

| Diameter | $\beta$ |
|---:|---:|
| 100 $\mu$m | 0.011484 |
| 300 $\mu$m | 0.003828 |
| 1000 $\mu$m | 0.001148 |

Combining gravity, radiation pressure, and the first-order PR terms gives the
heliocentric solar acceleration

$$
\ddot{\boldsymbol r}_\odot =
-\frac{GM_\odot(1-\beta)}{r^2}\hat{\boldsymbol r}
-\frac{\beta GM_\odot}{cr^2}
 \left(v_r\hat{\boldsymbol r}+\boldsymbol v\right).
$$

The first term shows why dust released with Halley's position and velocity has
different osculating elements for each size: its effective central gravity is
$GM_\odot(1-\beta)$. The second term removes energy and angular momentum.

Following Fitzpatrick's orbit average, the PR contributions to semimajor axis
and eccentricity are

$$
\left\langle\dot a\right\rangle_{\rm PR} =
-\frac{\beta GM_\odot}{c}
 \frac{2+3e^2}{a(1-e^2)^{3/2}},
$$

$$
\left\langle\dot e\right\rangle_{\rm PR} =
-\frac{5\beta GM_\odot}{2c}
 \frac{e}{a^2\sqrt{1-e^2}},
$$

with
$\langle\dot i\rangle_{\rm PR}=\langle\dot\omega\rangle_{\rm PR}
=\langle\dot\Omega\rangle_{\rm PR}=0$. These are Fitzpatrick's Equations
10.183 and 10.185--10.188. PR drag alone therefore decreases both $a$ and $e$;
it cannot increase $Q$.

## Gauss planetary equations

Let the perturbing acceleration be resolved in the radial, transverse, and
normal directions as $(R,T,N)$. Define

$$
p=a(1-e^2),\qquad h=\sqrt{\mu p},\qquad u=\omega+f,
$$

where $f$ is true anomaly and $\mu=GM_\odot(1-\beta)$ for a dust grain. The
Gauss equations used in the secular calculation are

$$
\dot a = \frac{2a^2}{h}
 \left[e\sin f\,R+\frac{p}{r}T\right],
$$

$$
\dot e = \frac{1}{h}
 \left[p\sin f\,R+\left((p+r)\cos f+re\right)T\right],
$$

$$
\dot i = \frac{r\cos u}{h}N,
\qquad
\dot\Omega = \frac{r\sin u}{h\sin i}N,
$$

$$
\dot\omega =
\frac{-p\cos f\,R+(p+r)\sin f\,T}{he}
-\cos i\,\dot\Omega.
$$

These are algebraically equivalent to Fitzpatrick's Equations I.53 and
I.55--I.58.

## Orbit-averaged Jovian perturbation

The heliocentric disturbing acceleration from Jupiter is evaluated as

$$
\boldsymbol A_J = Gm_J\left[
\frac{\boldsymbol r_J-\boldsymbol r}
{\left(|\boldsymbol r_J-\boldsymbol r|^2+b^2\right)^{3/2}}
-\frac{\boldsymbol r_J}{r_J^3}
\right],
$$

where the second term is the indirect acceleration of the heliocentric frame.
The Plummer length $b=0.1$ au regularizes crossings of the Halley and Jupiter
rings. Each Gauss rate is double averaged,

$$
\left\langle\dot X\right\rangle =
\frac{1}{(2\pi)^2}\int_0^{2\pi}\!\int_0^{2\pi}
\dot X\,dM\,dM_J.
$$

The numerical quadrature uses 192 points on each eccentric-anomaly grid and
the exact time weights

$$
dM=(1-e\cos E)\,dE.
$$

The conservative double average has $\langle\dot a\rangle_J=0$ exactly; only
PR drag changes $a$ in this model. A 384-point check of the 100 kyr, 300
$\mu$m endpoint agreed with 192 points to 0.003 au in $a$, 0.0005 in $e$, and
about 0.6 degrees in orientation for the standalone secular experiment.

## Direct numerical model

The direct calculation uses:

- JPL Horizons states at 2025-01-01;
- the Sun, eight planets, Moon, and a massless 1P/Halley;
- REBOUND's hybrid MERCURIUS integrator with a 3.6525-day base step;
- REBOUNDx radiation forces for radiation pressure and PR drag;
- 16 massless particles per size;
- isotropic 10 m s$^{-1}$ ejection at 100 $\mu$m, scaled as $d^{-1/2}$; and
- removal only outside 0.03--1000 au.

The massive system and Halley are integrated backward to each release epoch.
Particles are placed at Halley's state at that exact epoch and propagated to
2025. The release epochs are exact look-back times, not adjusted to the nearest
perihelion passage.

The Horizons query is pinned to `DES=1P;CAP`. A runtime sanity check requires a
Halley-like orbit ($10<a<30$ au, $0.9<e<1$, and retrograde $i>140$ degrees),
preventing an ambiguous `1P` query from silently selecting an unrelated major
body.

## Controlled comparison and interpretation

The direct model contains close encounters, short-period terms, mean-motion
resonances, all major planets, and the time-dependent planetary configuration.
The Gaussian model retains only the smooth, softened, double-averaged Jovian
torque plus averaged PR drag. Agreement at short times tests the averaged
equations. Divergence with age measures the importance of effects that were
averaged away, as well as sensitivity to Halley's chaotic back-propagated
orbit.

For 1 kyr, the two methods give present-day median $Q$ values within about
0.6 au for all three sizes. The difference grows rapidly thereafter. At 20 kyr,
the REBOUNDx medians for 100, 300, and 1000 $\mu$m are respectively 22.02,
23.76, and 20.45 au, whereas the Gaussian medians are 30.14, 30.67, and
30.85 au. At 100 kyr, the corresponding REBOUNDx values are 18.45, 19.66, and
20.05 au, compared with 23.20, 25.49, and 26.37 au from the Gaussian model.

The ejection ensemble remains very narrow in the Gaussian calculation but
becomes broad in the direct calculation. This is expected: averaging removes
the orbital phases that determine encounters and resonant kicks. The 20 and
100 kyr direct ensembles therefore should not be represented by a single
smooth secular trajectory.

The median direct $\Delta Q$ at 20 kyr is approximately $-9.08$, $-7.34$, and
$-10.65$ au for 100, 300, and 1000 $\mu$m. At 100 kyr it is $-7.90$, $-6.65$,
and $-6.26$ au. The Gaussian changes are much smaller: at 100 kyr the medians
are $-3.14$, $-0.83$, and $+0.05$ au. The weakly positive value for the largest
grain is a smooth Jovian eccentricity effect; PR drag itself remains strictly
dissipative.

The exact-release-phase size sweep covers 80 $\mu$m to 5 mm. In the Gaussian
model:

- $\Delta Q<0$ for every sampled bound size after 1 kyr;
- at 5 kyr, $\Delta Q$ changes sign near 1.92 mm;
- at 10 kyr, it changes sign near 0.81 mm;
- at 20 kyr, $\Delta Q<0$ for every sampled size; and
- at 100 kyr, it changes sign near 0.91 mm.

Thus there is no age-independent size threshold for increasing $Q$. The
positive $\Delta Q$ branches occur only when the secular Jovian change in $e$
outweighs weak PR drag for sufficiently large grains at a particular secular
phase. The direct results do not preserve these clean crossings. For example,
the direct 5 kyr medians are already positive at 300 and 1000 $\mu$m, while at
10 kyr the direct 1000 $\mu$m median is strongly negative despite lying above
the Gaussian crossing. Encounters turn the secular threshold into a broad,
realization-dependent transition region.

Generated results:

- [Q versus propagation time](halley_dust_output/model_comparison/halley_Q_vs_time.pdf)
- [$\Delta Q$ versus particle size](halley_dust_output/model_comparison/halley_delta_Q_vs_size.pdf)
- [REBOUNDx and Gaussian orbit comparison](halley_dust_output/model_comparison/halley_reboundx_gaussian_orbits_full.pdf)
- [Numerical comparison table](halley_dust_output/model_comparison/model_comparison_summary.csv)
- [Gaussian sign crossings](halley_dust_output/model_comparison/Q_sign_crossings.csv)

## Reproducibility

The relevant programs are:

- `halley_dust_model.py`: direct REBOUND/REBOUNDx propagation;
- `halley_release_catalog.py`: reconstructs the common release catalogue;
- `halley_gauss_model.py`: Gaussian orbit-averaged equations;
- `halley_gauss_from_catalog.py`: controlled secular propagation from the
  REBOUND release elements; and
- `compare_halley_models.py`: comparison plots, tables, and sign crossings.

Primary references:

- [Fitzpatrick, Gauss planetary equations](https://farside.ph.utexas.edu/teaching/celestial/Celestial/node164.html)
- [Fitzpatrick, solar radiation and orbit-averaged PR drag](https://farside.ph.utexas.edu/teaching/celestial/Celestial/node95.html)
- [JPL Horizons lookup syntax](https://ssd-api.jpl.nasa.gov/doc/horizons_lookup.html)
- [Touma, Tremaine & Kazandjian, Gaussian rings](https://arxiv.org/abs/0811.2812)
- [Rein & Liu, REBOUND](https://arxiv.org/abs/1110.4876)
- [REBOUND documentation, MERCURIUS](https://rebound.hanno-rein.de/integrators/mercurius/)

## Limitations

The 100 kyr result is not a unique reconstruction of the real Halley stream.
Halley's nominal orbit is chaotic under planetary encounters, so a single
backward trajectory loses predictive meaning. A physical stream-age study
would require Halley covariance clones, release near modeled perihelion
passages, a distribution of ejection conditions, fragmentation, and direct
integration convergence tests. The present comparison is instead a controlled
test of what the smooth Jovian secular theory captures and what it misses.
New direct runs now store the release states and release-epoch Halley elements
inside the result HDF5 file, removing the need for reconstruction.
