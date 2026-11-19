//! Read-only structural checks of completed WMPL catalogue products.
#[cfg(feature = "pipeline")]
fn main() -> anyhow::Result<()> {
    use anyhow::ensure;
    use hdf5::File;
    let paths: Vec<_> = std::env::args().skip(1).collect();
    ensure!(!paths.is_empty(), "supply completed catalogue HDF5 paths");
    let same = |a: f64, b: f64| a == b || (a.is_nan() && b.is_nan());
    let mut total = 0;
    for path in paths {
        let h = File::open(&path)?;
        let f = |key: &str| -> anyhow::Result<Vec<f64>> { Ok(h.dataset(key)?.read_raw::<f64>()?) };
        let nominal = f("wmpl_parameters")?;
        let sigma = f("wmpl_parameter_sigma")?;
        let cov = f("wmpl_parameter_covariance")?;
        let epoch = f("wmpl_detection_time_unix")?;
        let n = epoch.len();
        ensure!(
            nominal.len() == n * 16 && sigma.len() == n * 16 && cov.len() == n * 256,
            "wrong parameter dimensions"
        );
        ensure!(h.dataset("wmpl_kep")?.shape() == vec![n, 6]);
        for key in ["wmpl_orbit_epoch_unix", "wmpl_state_epoch_unix"] {
            ensure!(
                f(key)?.iter().zip(&epoch).all(|(&a, &b)| same(a, b)),
                "state/orbit epoch mismatch: {path}"
            );
        }
        ensure!(
            f("wmpl_detection_time_unix_sigma")?
                .iter()
                .all(|v| v.is_nan()),
            "unknown clock error must not be zero"
        );
        for (j, key) in [
            (6, "wmpl_vg"),
            (7, "wmpl_sun_centered_ecliptic_long"),
            (8, "wmpl_sun_centered_ecliptic_lat"),
            (14, "wmpl_v_ground"),
        ] {
            let values = f(key)?;
            let errors = f(&format!("{key}_sigma"))?;
            ensure!(values.len() == n && errors.len() == n);
            for k in 0..n {
                ensure!(
                    same(values[k], nominal[16 * k + j]) && same(errors[k], sigma[16 * k + j]),
                    "column mismatch: {key}"
                );
            }
        }
        for (key, alias) in [
            ("wmpl_vg", "wmple_vg"),
            (
                "wmpl_sun_centered_ecliptic_long",
                "wmpl_sun_centered_eclipritc_long",
            ),
        ] {
            ensure!(f(key)?.iter().zip(f(alias)?).all(|(&a, b)| same(a, b)));
        }
        let states = f("state_ecef")?;
        if h.link_exists("position_ecef_m") {
            let input_cov = f("state_covariance_ecef")?;
            for (key, offset) in [("position_ecef_m", 0), ("velocity_ecef_m_s", 3)] {
                let v = f(key)?;
                ensure!(v.len() == n * 3);
                for k in 0..n {
                    ensure!(
                        (0..3).all(|j| same(v[3 * k + j], states[6 * k + offset + j])),
                        "ECEF split-state mismatch: {key}"
                    );
                }
            }
            for (key, r, c) in [
                ("position_covariance_ecef_m2", 0, 0),
                ("velocity_covariance_ecef_m2_s2", 3, 3),
                ("position_velocity_covariance_ecef_m2_s", 0, 3),
            ] {
                let v = f(key)?;
                ensure!(v.len() == n * 9);
                for k in 0..n {
                    ensure!(
                        (0..3).all(|i| (0..3).all(|j| same(
                            v[9 * k + 3 * i + j],
                            input_cov[36 * k + 6 * (r + i) + c + j]
                        ))),
                        "ECEF covariance block mismatch: {key}"
                    );
                }
            }
        }
        let flags = h.dataset("wmpl_quality_flags")?.read_raw::<u32>()?;
        let draws = h.dataset("wmpl_valid_orbit_draws")?.read_raw::<u32>()?;
        let requested = h
            .dataset("monte_carlo_draws_requested")?
            .read_scalar::<u64>()?;
        for k in 0..n {
            ensure!(draws[k] as u64 <= requested);
            let speed = states[6 * k + 3..6 * k + 6]
                .iter()
                .map(|v| v * v)
                .sum::<f64>()
                .sqrt();
            let ground = nominal[16 * k + 14];
            if ground.is_finite() {
                ensure!((speed - ground).abs() < 1e-8 * speed.max(1.));
            }
            for p in 0..16 {
                let variance = cov[256 * k + 16 * p + p];
                let s = sigma[16 * k + p];
                ensure!(
                    (variance.is_nan() && s.is_nan())
                        || (s.is_finite()
                            && variance >= 0.
                            && (s * s - variance).abs() <= 1e-10 * variance.max(1.)),
                    "sigma/covariance mismatch"
                );
            }
        }
        println!("PASS {path}: {n} rows, {} flagged; fields, epochs, aliases, ground speed and uncertainty diagonals verified",
            flags.iter().filter(|&&v| v != 0).count());
        total += n;
    }
    println!("PASS {total} rows in supplied products; no source files modified");
    Ok(())
}
#[cfg(not(feature = "pipeline"))]
fn main() {
    panic!("enable pipeline");
}
