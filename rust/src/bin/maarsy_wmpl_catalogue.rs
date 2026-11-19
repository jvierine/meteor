//! Preserve original monthly rows and append clearly named WMPL estimates.
#[cfg(feature = "pipeline")]
mod app {
    use anyhow::{ensure, Result};
    use clap::Parser;
    use maarsy_native::study::io;
    use std::path::PathBuf;
    #[derive(Parser)]
    struct Args {
        #[arg(long)]
        source: PathBuf,
        #[arg(long)]
        fits: PathBuf,
        #[arg(long)]
        nominal_fits: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long)]
        wmpl_root: PathBuf,
        #[arg(long)]
        allow_incomplete: bool,
    }
    pub fn run() -> Result<()> {
        let a = Args::parse();
        let source = hdf5::File::open(&a.source)?;
        let names = io::strings(&source.dataset("fn")?)?;
        let n = names.len();
        drop(source);
        let mut parameters = vec![f64::NAN; n * 16];
        let mut sigmas = parameters.clone();
        let mut cov = vec![f64::NAN; n * 256];
        let mut qs = vec![f64::NAN; n * 48];
        let mut counts = vec![0u64; n * 256];
        let mut state = vec![f64::NAN; n * 7];
        let mut state_cov = vec![f64::NAN; n * 49];
        let mut radius = vec![f64::NAN; n * 2];
        let mut epochs = vec![f64::NAN; n];
        let mut first = epochs.clone();
        let mut last = epochs.clone();
        let mut flags = vec![1u32 << 31; n];
        let mut requested = vec![0u64; n];
        let mut valid = requested.clone();
        let mut converged = requested.clone();
        let mut blocks = requested.clone();
        let mut pulse = requested.clone();
        let mut width = vec![f64::NAN; n];
        let mut effective_blocks = width.clone();
        let mut snr = vec![f64::NAN; n * 3];
        let mut loaded = 0;
        for (i, name) in names.iter().enumerate() {
            let basename = std::path::Path::new(name).file_name().unwrap();
            let path = a.fits.join(basename);
            if !path.exists() {
                continue;
            }
            let h = hdf5::File::open(path)?;
            let read = |key| -> Result<Vec<f64>> { Ok(h.dataset(key)?.read_raw::<f64>()?) };
            parameters[16 * i..16 * i + 16].copy_from_slice(&read("wmpl_parameters")?);
            sigmas[16 * i..16 * i + 16].copy_from_slice(&read("wmpl_sigma")?);
            cov[256 * i..256 * i + 256].copy_from_slice(&read("wmpl_covariance")?);
            qs[48 * i..48 * i + 48].copy_from_slice(&read("wmpl_quantiles_025_50_975")?);
            counts[256 * i..256 * i + 256]
                .copy_from_slice(&h.dataset("wmpl_covariance_draw_count")?.read_raw::<u64>()?);
            state[7 * i..7 * i + 7].copy_from_slice(&read("state_enu")?);
            state_cov[49 * i..49 * i + 49].copy_from_slice(&read("state_covariance")?);
            radius[2 * i..2 * i + 2].copy_from_slice(&read("wmpl_radiant_radius_68_95_deg")?);
            snr[3 * i..3 * i + 3].copy_from_slice(&read("snr_median_q90_effective_pulses")?);
            for (key, target) in [
                ("wmpl_detect_t0", &mut epochs),
                ("first_fit_pulse_utc", &mut first),
                ("last_fit_pulse_utc", &mut last),
                ("block_ms", &mut width),
            ] {
                target[i] = h.dataset(key)?.read_scalar::<f64>()?;
            }
            for (key, target) in [
                ("draws_requested", &mut requested),
                ("wmpl_draws_valid", &mut valid),
                ("refits_converged", &mut converged),
                ("time_blocks", &mut blocks),
                ("pulse_count", &mut pulse),
            ] {
                target[i] = h.dataset(key)?.read_scalar::<u64>()?;
            }
            flags[i] = h.dataset("uncertainty_flags")?.read_scalar::<u32>()?;
            // Recompute quality from occupied blocks, including products made by
            // the first run, which counted elapsed rather than occupied blocks.
            // Statistical draws are unchanged; this only fixes the quality flag.
            let fit = hdf5::File::open(a.nominal_fits.join(basename))?;
            let time = fit.dataset("pulse_time_s")?.read_raw::<f64>()?;
            let snr = fit.dataset("snr_linear")?.read_raw::<f64>()?;
            let keep = fit.dataset("pulse_fit_mask")?.read_raw::<bool>()?;
            let t0 = time.iter().zip(&keep).find(|(_, k)| **k).unwrap().0;
            let mut block_weights = std::collections::BTreeMap::<usize, f64>::new();
            for j in 0..time.len() {
                if keep[j] {
                    *block_weights
                        .entry(((time[j] - t0) / (width[i] / 1000.)).floor() as usize)
                        .or_default() += snr[j].min(100.);
                }
            }
            blocks[i] = block_weights.len() as u64;
            effective_blocks[i] = block_weights.values().sum::<f64>().powi(2)
                / block_weights.values().map(|v| v * v).sum::<f64>();
            flags[i] &= !2;
            if effective_blocks[i] < 8. {
                flags[i] |= 2;
            }
            loaded += 1;
        }
        ensure!(loaded > 0, "no WMPL results; refusing empty catalogue");
        ensure!(
            a.allow_incomplete || loaded == n,
            "only {loaded}/{n} rows processed; refusing to publish an incomplete catalogue"
        );
        let temp = a.output.with_extension("partial.h5");
        if let Some(parent) = temp.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::copy(&a.source, &temp)?;
        let out = hdf5::File::open_rw(&temp)?;
        let strided = |v: &[f64], lo: usize, d: usize| -> Vec<f64> {
            (0..n)
                .flat_map(|i| v[16 * i + lo..16 * i + lo + d].iter().copied())
                .collect()
        };
        let event_names: Vec<String> = names
            .iter()
            .map(|s| {
                std::path::Path::new(s)
                    .file_name()
                    .unwrap()
                    .to_string_lossy()
                    .into_owned()
            })
            .collect();
        io::text_data(&out, "wmpl_event_name", &event_names)?;
        io::data(&out, "wmpl_kep", &strided(&parameters, 0, 6), &[n, 6])?;
        io::data(&out, "wmpl_kep_sigma", &strided(&sigmas, 0, 6), &[n, 6])?;
        let kep_cov: Vec<_> = (0..n)
            .flat_map(|i| (0..6).flat_map(move |j| (0..6).map(move |k| (i, j, k))))
            .map(|(i, j, k)| cov[256 * i + 16 * j + k])
            .collect();
        io::data(&out, "wmpl_kep_cov", &kep_cov, &[n, 6, 6])?;
        for (index, key, sigma_key, unit) in [
            (6, "wmpl_vg", "wmpl_sigma_vg", "m/s"),
            (
                7,
                "wmpl_sun_long",
                "wmpl_sun_sigma_long",
                "degrees; radiant longitude minus Sun longitude, detection reference epoch",
            ),
            (
                8,
                "wmpl_beta",
                "wmpl_sigma_beta",
                "degrees; geocentric ecliptic radiant latitude J2000",
            ),
            (
                9,
                "wmpl_ra",
                "wmpl_sigma_ra",
                "degrees; geocentric right ascension J2000",
            ),
            (
                10,
                "wmpl_dec",
                "wmpl_sigma_dec",
                "degrees; geocentric declination J2000",
            ),
            (
                11,
                "wmpl_solar_longitude",
                "wmpl_sigma_solar_longitude",
                "degrees; Sun ecliptic longitude at detection reference epoch",
            ),
            (12, "wmpl_q", "wmpl_sigma_q", "AU"),
            (13, "wmpl_inv_a", "wmpl_sigma_inv_a", "AU^-1"),
            (
                14,
                "wmpl_v_ground",
                "wmpl_sigma_v_ground",
                "m/s; at radar fit reference epoch",
            ),
            (
                15,
                "wmpl_radiant_elevation",
                "wmpl_sigma_radiant_elevation",
                "degrees; apparent ground-relative radiant above geodetic horizon",
            ),
        ] {
            io::data(&out, key, &strided(&parameters, index, 1), &[n])?;
            io::data(&out, sigma_key, &strided(&sigmas, index, 1), &[n])?;
            for k in [key, sigma_key] {
                out.dataset(k)?
                    .new_attr_builder()
                    .with_data(unit)
                    .create("units_definition")?;
            }
        }
        for (key, value) in [
            ("wmpl_detect_t0", epochs),
            ("wmpl_first_fit_pulse_utc", first),
            ("wmpl_last_fit_pulse_utc", last),
            ("wmpl_bootstrap_block_ms", width),
        ] {
            io::data(&out, key, &value, &[n])?;
        }
        for (key, value) in [
            ("wmpl_bootstrap_draws", requested),
            ("wmpl_draws_valid", valid),
            ("wmpl_refits_converged", converged),
            ("wmpl_time_blocks", blocks),
            ("wmpl_pulse_count", pulse),
        ] {
            io::data(&out, key, &value, &[n])?;
        }
        io::data(&out, "wmpl_uncertainty_flags", &flags, &[n])?;
        io::data(&out, "wmpl_effective_time_blocks", &effective_blocks, &[n])?;
        io::data(&out, "wmpl_parameters", &parameters, &[n, 16])?;
        io::data(&out, "wmpl_parameter_sigma", &sigmas, &[n, 16])?;
        io::data(&out, "wmpl_parameter_cov", &cov, &[n, 16, 16])?;
        let mut tangent = Vec::with_capacity(4 * n);
        let mut ellipse = Vec::with_capacity(3 * n);
        let mut longitude = Vec::with_capacity(n);
        for i in 0..n {
            let c = parameters[16 * i + 8].to_radians().cos();
            let xx = c * c * cov[256 * i + 7 * 16 + 7];
            let xy = c * cov[256 * i + 7 * 16 + 8];
            let yy = cov[256 * i + 8 * 16 + 8];
            tangent.extend([xx, xy, xy, yy]);
            let disc = ((xx - yy).powi(2) + 4. * xy * xy).sqrt();
            let major = (xx + yy + disc) / 2.;
            let minor = (xx + yy - disc) / 2.;
            ellipse.extend([
                if major.is_finite() {
                    major.max(0.).sqrt()
                } else {
                    f64::NAN
                },
                if minor.is_finite() {
                    minor.max(0.).sqrt()
                } else {
                    f64::NAN
                },
                (0.5 * (2. * xy).atan2(xx - yy)).to_degrees(),
            ]);
            longitude.push((parameters[16 * i + 7] + parameters[16 * i + 11]).rem_euclid(360.));
        }
        io::data(&out, "wmpl_lambda", &longitude, &[n])?;
        io::data(&out, "wmpl_sigma_lambda", &strided(&sigmas, 7, 1), &[n])?;
        io::data(&out, "wmpl_radiant_tangent_cov_deg2", &tangent, &[n, 2, 2])?;
        io::data(
            &out,
            "wmpl_radiant_ellipse_major_minor_angle_deg",
            &ellipse,
            &[n, 3],
        )?;
        io::data(
            &out,
            "wmpl_parameter_quantiles_025_50_975",
            &qs,
            &[n, 16, 3],
        )?;
        io::data(&out, "wmpl_covariance_draw_count", &counts, &[n, 16, 16])?;
        io::data(&out, "wmpl_state_enu", &state, &[n, 7])?;
        io::data(&out, "wmpl_state_cov", &state_cov, &[n, 7, 7])?;
        io::data(&out, "wmpl_radiant_radius_68_95_deg", &radius, &[n, 2])?;
        io::data(&out, "wmpl_snr_median_q90_effective_pulses", &snr, &[n, 3])?;
        let g = out.create_group("wmpl_definition")?;
        io::text_attr(&g,"kep_order_units","a [AU], e, i [deg], argument of perihelion [deg], ascending node [deg], mean anomaly [deg]; heliocentric osculating elements at detection reference epoch; WMPL J2000 conventions. Undefined elliptic mean anomaly stays NaN for hyperbolic orbits.")?;
        io::text_attr(&g,"parameter_order","a,e,i,argperi,node,M,Vg,sun_long,beta,RA,Dec,solar_longitude,q,inv_a,v_ground,radiant_elevation")?;
        io::text_attr(&g,"radiant_covariance","Tangent axes are cos(beta)*delta(lambda) and delta(beta), in degrees. Ellipse semiaxes are square roots of covariance eigenvalues, not 68% or 95% 2D confidence contours; position angle is measured counterclockwise from the increasing-longitude tangent axis. Radiant_radius_68_95_deg gives empirical angular separations from the nominal radiant. Lambda is absolute J2000 ecliptic radiant longitude; sun_long is lambda minus the Sun longitude.")?;
        io::text_attr(&g,"time","wmpl_detect_t0 is Unix UTC seconds at the radar voltage/fit reference epoch, not an earlier heliocentric orbit lookback epoch. First and last used pulse UTC times are provided separately. JD UTC passed to WMPL =2440587.5+wmpl_detect_t0/86400.")?;
        io::text_attr(&g,"uncertainty","Block-wild four-component residuals, exact nonlinear radar refits, then unmodified WMPL orbit conversion. Ensemble standard deviations and empirical percentiles, conditional on calibration, selected interferometer branch, timestamps and trajectory/atmosphere models. Not validated total uncertainty; coherent aliases can have small formal errors.")?;
        io::text_attr(&g,"flags","1 fit not converged; 2 fewer than 8 SNR-weighted effective occupied time blocks; 4 <90% converged refits; 8 <90% valid unbound draws; 16 nominal Earth-bound; 32 nominal only, uncertainty pending; 2147483648 missing processing result. Every source row is retained, with NaNs/flags on failure.")?;
        io::text_attr(
            &g,
            "source_commit",
            option_env!("MAARSY_SOURCE_COMMIT").unwrap_or("unrecorded"),
        )?;
        let commit = std::process::Command::new("git")
            .arg("-C")
            .arg(&a.wmpl_root)
            .args(["rev-parse", "HEAD"])
            .output()?;
        ensure!(commit.status.success(), "WMPL git provenance");
        io::text_attr(&g, "wmpl_commit", String::from_utf8(commit.stdout)?.trim())?;
        io::scalar(&g, "source_rows", &(n as u64))?;
        io::scalar(&g, "processed_rows", &(loaded as u64))?;
        out.flush()?;
        drop(out);
        std::fs::rename(&temp, &a.output)?;
        println!(
            "{loaded}/{n} rows with WMPL results: {}",
            a.output.display()
        );
        Ok(())
    }
}
#[cfg(feature = "pipeline")]
fn main() -> anyhow::Result<()> {
    app::run()
}
#[cfg(not(feature = "pipeline"))]
fn main() {
    std::process::exit(2);
}
