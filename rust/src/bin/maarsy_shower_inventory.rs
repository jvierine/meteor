//! Read-only multi-year shower census; legacy states are not new GCRS fits.
#[cfg(feature = "pipeline")]
mod app {
    use anyhow::{ensure, Context, Result};
    use clap::Parser;
    use maarsy_native::study::{io, radiant::Frames};
    use mpi::traits::*;
    use serde_json::json;
    use std::path::PathBuf;
    #[derive(Parser)]
    struct Args {
        #[arg(long)]
        root: PathBuf,
        #[arg(long)]
        eop: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long, default_value_t = 2016)]
        first_year: u32,
        #[arg(long, default_value_t = 2024)]
        last_year: u32,
    }
    struct Shower {
        code: &'static str,
        month: u32,
        first: u32,
        last: u32,
        ra: f64,
        dec: f64,
        speed: f64,
    }
    fn definitions() -> Vec<Shower> {
        vec![
            Shower {
                code: "GEM",
                month: 12,
                first: 5,
                last: 17,
                ra: 113.2,
                dec: 32.5,
                speed: 35.,
            },
            Shower {
                code: "ETA",
                month: 5,
                first: 3,
                last: 9,
                ra: 338.,
                dec: -1.,
                speed: 66.,
            },
            Shower {
                code: "QUA",
                month: 1,
                first: 1,
                last: 6,
                ra: 230.,
                dec: 49.,
                speed: 41.,
            },
            Shower {
                code: "PER",
                month: 8,
                first: 10,
                last: 15,
                ra: 48.,
                dec: 58.,
                speed: 59.,
            },
            Shower {
                code: "ORI",
                month: 10,
                first: 18,
                last: 24,
                ra: 95.,
                dec: 16.,
                speed: 66.,
            },
        ]
    }
    fn separation(ra: f64, dec: f64, s: &Shower) -> f64 {
        (dec.to_radians().sin() * s.dec.to_radians().sin()
            + dec.to_radians().cos() * s.dec.to_radians().cos() * (ra - s.ra).to_radians().cos())
        .clamp(-1., 1.)
        .acos()
        .to_degrees()
    }
    fn census(a: &Args, s: &Shower, year: u32, frames: &Frames) -> Result<serde_json::Value> {
        let month = a.root.join(format!("{year}/{:02}", s.month));
        let path = month.join("std_kep_collect.h5");
        if !path.is_file() {
            return Ok(json!({"year":year,"shower":s.code,"status":"missing_catalogue"}));
        }
        let h = hdf5::File::open(&path)?;
        let names = io::strings(&h.dataset("fn")?)?;
        let read = |k: &str| -> Result<Vec<f64>> { Ok(h.dataset(k)?.read_raw::<f64>()?) };
        let epochs = read("t0")?;
        let states = read("msis_xhat")?;
        let slon = read("slon_std")?;
        let slat = read("slat_std")?;
        let n = names.len();
        ensure!(
            epochs.len() == n && states.len() == 7 * n && slon.len() == n && slat.len() == n,
            "catalogue shape mismatch"
        );
        let mut selected = Vec::new();
        let mut rows = Vec::new();
        let mut source_rows = Vec::new();
        let mut days = 0;
        let mut failed = 0;
        for (i, name) in names.iter().enumerate() {
            let name = std::path::Path::new(name)
                .file_name()
                .context("missing basename")?
                .to_string_lossy()
                .into_owned();
            if name.len() < 8 {
                continue;
            }
            let prefix = format!("{year}{:02}", s.month);
            if !name.starts_with(&prefix) {
                continue;
            }
            let day = name[6..8].parse::<u32>()?;
            if day < s.first || day > s.last {
                continue;
            }
            days += 1;
            let x = &states[7 * i..7 * i + 7];
            let r = match frames.radiant(x, epochs[i]) {
                Ok(r) => r,
                Err(_) => {
                    failed += 1;
                    continue;
                }
            };
            let angle = separation(r[0], r[1], s);
            if angle > 15. || (r[2] / 1000. - s.speed).abs() > 10. {
                continue;
            }
            let v = x[3..6].iter().map(|v| v * v).sum::<f64>().sqrt();
            let elevation = (-x[5] / v).clamp(-1., 1.).asin().to_degrees();
            let q = if slon[i].is_finite() && slat[i].is_finite() && slon[i] > 0. && slat[i] > 0. {
                slon[i].max(slat[i])
            } else {
                f64::NAN
            };
            selected.push(name);
            source_rows.push(i as u64);
            rows.extend([
                epochs[i],
                r[0],
                r[1],
                r[2] / 1000.,
                r[3],
                r[4],
                r[5],
                elevation,
                slon[i],
                slat[i],
                q,
                angle,
            ]);
        }
        let fine = rows
            .chunks_exact(12)
            .filter(|r| r[10] < 0.5 && r[11] < 5.)
            .count();
        let narrow = rows.chunks_exact(12).filter(|r| r[11] < 5.).count();
        let elevations: Vec<_> = rows
            .chunks_exact(12)
            .filter(|r| r[10] < 0.5 && r[11] < 5.)
            .map(|r| r[7])
            .collect();
        let bins: Vec<_> = (0..9)
            .map(|b| {
                elevations
                    .iter()
                    .filter(|e| **e >= b as f64 * 10. && **e < (b + 1) as f64 * 10.)
                    .count()
            })
            .collect();
        let calibration = month.join("phase_calibration.h5");
        let accepted = if calibration.is_file() {
            hdf5::File::open(&calibration)?
                .dataset("calibration_accepted")?
                .read_scalar::<bool>()?
        } else {
            false
        };
        let report = json!({"year":year,"shower":s.code,"status":"census_only","accepted_events_in_dates":days,"invalid_legacy_states":failed,"broad_candidates":selected.len(),"nominal_5deg_candidates":narrow,"nominal_5deg_sigma_lt05":fine,"elevation_bin_counts_lt05":bins,"populated_elevation_bins_ge5":bins.iter().filter(|n|**n>=5).count(),"monthly_calibration_accepted":accepted,"dates":[format!("{year}{:02}{:02}",s.month,s.first),format!("{year}{:02}{:02}",s.month,s.last)]});
        let dest = a.output.join(format!("{}_{year}.h5", s.code));
        let tmp = dest.with_extension("partial.h5");
        let out = hdf5::File::create(&tmp)?;
        io::text_data(&out, "event_name", &selected)?;
        io::data(&out, "source_row", &source_rows, &[selected.len()])?;
        io::data(&out, "legacy_state_screen", &rows, &[selected.len(), 12])?;
        io::text_attr(&out,"columns","epoch_unix,RA_deg,Dec_deg,Vg_km_s,SCE_longitude_deg,beta_deg,solar_longitude_deg,apparent_radiant_elevation_deg,sigma_longitude_deg,sigma_latitude_deg,max_sigma_deg,separation_deg")?;
        io::text_attr(&out,"method","PRELIMINARY inventory only: legacy ENU trajectory state transformed to celestial radiant with IERS Earth orientation. NOT GCRS entry refits, NOT recalibrated, NOT final shower membership. Broad 15-degree nominal peak-radiant cone and +/-10 km/s geocentric speed screen. 5-degree count is provisional; moving shower radiants required for final selection. No SNR weights.")?;
        io::text_attr(&out, "source_catalogue", &path.to_string_lossy())?;
        io::text_attr(&out, "summary_json", &report.to_string())?;
        io::text_attr(&out,"nominal_reference","IMO 2026 shower calendar; Geminids retain existing December-2022 pilot center. Used for resource census only.")?;
        out.flush()?;
        drop(out);
        std::fs::rename(tmp, dest)?;
        Ok(report)
    }
    pub fn run() -> Result<()> {
        let a = Args::parse();
        ensure!(a.first_year <= a.last_year, "invalid years");
        let u = mpi::initialize().context("MPI init")?;
        let w = u.world();
        std::fs::create_dir_all(&a.output)?;
        let frames = Frames::load(&a.eop)?;
        let showers = definitions();
        let jobs: Vec<_> = (a.first_year..=a.last_year)
            .flat_map(|y| (0..showers.len()).map(move |s| (y, s)))
            .collect();
        for (i, (year, s)) in jobs
            .iter()
            .enumerate()
            .skip(w.rank() as usize)
            .step_by(w.size() as usize)
        {
            let report = match census(&a, &showers[*s], *year, &frames) {
                Ok(r) => r,
                Err(e) => {
                    json!({"year":year,"shower":showers[*s].code,"status":"error","error":format!("{e:#}")})
                }
            };
            std::fs::write(
                a.output.join(format!("{}_{year}.json", showers[*s].code)),
                serde_json::to_vec_pretty(&report)?,
            )?;
            println!("job {i}: {report}");
        }
        w.barrier();
        if w.rank() == 0 {
            let reports: Vec<serde_json::Value> = jobs
                .iter()
                .map(|(year, s)| {
                    Ok(serde_json::from_slice(&std::fs::read(
                        a.output.join(format!("{}_{year}.json", showers[*s].code)),
                    )?)?)
                })
                .collect::<Result<_>>()?;
            std::fs::write(
                a.output.join("inventory.json"),
                serde_json::to_vec_pretty(&reports)?,
            )?;
            println!("{} shower/year inventory jobs finished", reports.len());
        }
        Ok(())
    }
    #[cfg(test)]
    mod tests {
        use super::*;
        #[test]
        fn cone_wraps_at_ra_zero() {
            let s = Shower {
                code: "T",
                month: 1,
                first: 1,
                last: 1,
                ra: 359.,
                dec: 0.,
                speed: 35.,
            };
            assert!((separation(1., 0., &s) - 2.).abs() < 1e-10);
        }
    }
}
#[cfg(feature = "pipeline")]
fn main() -> anyhow::Result<()> {
    app::run()
}
#[cfg(not(feature = "pipeline"))]
fn main() {
    panic!("enable pipeline")
}
