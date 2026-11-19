//! Date-selected published channel phases; never substitute another month.
use super::{data, scalar, strings, text_attr, PHASE_DEG};
use anyhow::{ensure, Context, Result};
use chrono::{Datelike, TimeZone, Utc};
use hdf5::{types::VarLenUnicode, File, Group};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

pub struct MonthlyCalibration {
    pub path: PathBuf,
    pub month: String,
    pub sha256: String,
    pub correction_rad: [f64; 16],
    pub updated_deg: [f64; 16],
}

impl MonthlyCalibration {
    pub fn load(root: &Path, event_name: &str, epoch: f64) -> Result<Self> {
        let day = event_name.get(..8).context("missing event date")?;
        let date = chrono::NaiveDate::parse_from_str(day, "%Y%m%d")?;
        ensure!(epoch.is_finite(), "invalid event epoch");
        let time = Utc
            .timestamp_opt(epoch.floor() as i64, 0)
            .single()
            .context("invalid event epoch")?;
        ensure!(
            date.year() == time.year() && date.month() == time.month(),
            "event name/UTC epoch month mismatch"
        );
        let month = day[..6].to_owned();
        let path = root
            .join(&day[..4])
            .join(&day[4..6])
            .join("phase_calibration.h5");
        ensure!(
            path.is_file(),
            "missing monthly calibration {}; no reference-table or adjacent-month fallback",
            path.display()
        );
        let h = File::open(&path)?;
        ensure!(
            h.attr("schema")?.read_scalar::<VarLenUnicode>()?.as_str()
                == "maarsy-monthly-phase-calibration-v1",
            "unsupported calibration schema"
        );
        ensure!(
            h.dataset("calibration_accepted")?.read_scalar::<bool>()?,
            "rejected calibration"
        );
        ensure!(
            h.dataset("phase_reference_channel")?.read_scalar::<i32>()? == 3,
            "monthly calibration must use common reference C"
        );
        let days = strings(&h.dataset("observation_days")?)?;
        ensure!(!days.is_empty(), "no calibration dates");
        for day in days {
            chrono::NaiveDate::parse_from_str(&day, "%Y%m%d")?;
            ensure!(
                day.get(..6) == Some(month.as_str()),
                "calibration belongs to a different month"
            );
        }
        let read = |name| -> Result<[f64; 16]> {
            let values: [f64; 16] = h
                .dataset(name)?
                .read_raw::<f64>()?
                .try_into()
                .map_err(|_| anyhow::anyhow!("invalid {name} dimensions"))?;
            ensure!(values.iter().all(|v| v.is_finite()), "nonfinite {name}");
            Ok(values)
        };
        let original = read("reference_phase_deg")?;
        let correction_rad = read("phase_correction_rad")?;
        let updated_deg = read("updated_phase_deg")?;
        ensure!(
            original
                .iter()
                .zip(PHASE_DEG)
                .all(|(a, b)| (a - b).abs() < 1e-8),
            "monthly reference table differs from the interferometer reference table"
        );
        ensure!(
            correction_rad[3].abs() < 1e-12,
            "reference C has nonzero correction"
        );
        ensure!(
            (0..16).all(
                |i| (original[i] + correction_rad[i].to_degrees() - updated_deg[i]).abs() < 1e-8
            ),
            "inconsistent calibration units/corrections"
        );
        let channels = h.dataset("channel_index")?.read_raw::<i32>()?;
        ensure!(
            channels == (0..16).collect::<Vec<_>>(),
            "invalid receiver channel order"
        );
        ensure!(
            h.dataset("active_channel_indices")?.read_raw::<i32>()?
                == [1, 2, 3, 4, 5, 6, 7, 9, 10, 15],
            "calibration does not cover the imaging channels"
        );
        ensure!(
            h.dataset("fitted_channel_indices")?.read_raw::<i32>()?
                == [1, 2, 4, 5, 6, 7, 9, 10, 15],
            "unexpected fitted channel set"
        );
        let sha256 = format!("{:x}", Sha256::digest(std::fs::read(&path)?));
        Ok(Self {
            path: path.canonicalize()?,
            month,
            sha256,
            correction_rad,
            updated_deg,
        })
    }

    pub fn write_provenance(&self, h: &Group) -> Result<()> {
        text_attr(h, "phase_calibration_file", &self.path.to_string_lossy())?;
        text_attr(h, "phase_calibration_month", &self.month)?;
        text_attr(h, "phase_calibration_sha256", &self.sha256)?;
        text_attr(h, "phase_convention", "raw arg(z_a*conj(z_b)) + updated_phase_b - updated_phase_a; reference table plus monthly correction applied exactly once during imaging")?;
        scalar(h, "phase_reference_channel", &3_i32)?;
        data(h, "phase_correction_rad", &self.correction_rad, &[16])?;
        data(h, "updated_phase_deg", &self.updated_deg, &[16])?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn published_month_is_required_and_validated() {
        let root = std::env::temp_dir().join(format!("maarsy-month-loader-{}", std::process::id()));
        let folder = root.join("2022/12");
        std::fs::create_dir_all(&folder).unwrap();
        let epoch = Utc
            .with_ymd_and_hms(2022, 12, 12, 0, 0, 0)
            .unwrap()
            .timestamp() as f64;
        let name = "20221212_000000000_event.ud3.h5";
        assert!(MonthlyCalibration::load(&root, name, epoch).is_err());
        {
            let h = File::create(folder.join("phase_calibration.h5")).unwrap();
            text_attr(&h, "schema", "maarsy-monthly-phase-calibration-v1").unwrap();
            scalar(&h, "calibration_accepted", &true).unwrap();
            scalar(&h, "phase_reference_channel", &3_i32).unwrap();
            super::super::text_data(
                &h,
                "observation_days",
                &["20221204".into(), "20221228".into()],
            )
            .unwrap();
            data(&h, "reference_phase_deg", &PHASE_DEG, &[16]).unwrap();
            let mut delta = [0_f64; 16];
            delta[9] = 0.2;
            data(&h, "phase_correction_rad", &delta, &[16]).unwrap();
            data(
                &h,
                "updated_phase_deg",
                &(0..16)
                    .map(|i| PHASE_DEG[i] + delta[i].to_degrees())
                    .collect::<Vec<_>>(),
                &[16],
            )
            .unwrap();
            data(&h, "channel_index", &(0_i32..16).collect::<Vec<_>>(), &[16]).unwrap();
            data(
                &h,
                "active_channel_indices",
                &[1_i32, 2, 3, 4, 5, 6, 7, 9, 10, 15],
                &[10],
            )
            .unwrap();
            data(
                &h,
                "fitted_channel_indices",
                &[1_i32, 2, 4, 5, 6, 7, 9, 10, 15],
                &[9],
            )
            .unwrap();
        }
        let calibration = MonthlyCalibration::load(&root, name, epoch).unwrap();
        assert_eq!(calibration.correction_rad[9], 0.2);
        assert!((calibration.updated_deg[9] - PHASE_DEG[9] - 0.2_f64.to_degrees()).abs() < 1e-10);
        assert!(MonthlyCalibration::load(&root, "20230112_event.h5", epoch).is_err());
        let next_epoch = Utc
            .with_ymd_and_hms(2023, 1, 12, 0, 0, 0)
            .unwrap()
            .timestamp() as f64;
        assert!(MonthlyCalibration::load(&root, "20230112_event.h5", next_epoch).is_err());
        {
            let h = File::open_rw(folder.join("phase_calibration.h5")).unwrap();
            let mut wrong = PHASE_DEG;
            wrong[9] += 1.;
            h.dataset("updated_phase_deg")
                .unwrap()
                .write_raw(&wrong)
                .unwrap();
        }
        assert!(MonthlyCalibration::load(&root, name, epoch).is_err());
        {
            let h = File::open_rw(folder.join("phase_calibration.h5")).unwrap();
            let mut correct = PHASE_DEG;
            correct[9] += 0.2_f64.to_degrees();
            h.dataset("updated_phase_deg")
                .unwrap()
                .write_raw(&correct)
                .unwrap();
            super::super::text_data(&h, "wrong_dates", &["20230104".into()]).unwrap();
            h.unlink("observation_days").unwrap();
            h.relink("wrong_dates", "observation_days").unwrap();
        }
        assert!(MonthlyCalibration::load(&root, name, epoch).is_err());
        {
            let h = File::open_rw(folder.join("phase_calibration.h5")).unwrap();
            h.unlink("observation_days").unwrap();
            super::super::text_data(&h, "observation_days", &["20221204".into()]).unwrap();
        }
        {
            let h = File::open_rw(folder.join("phase_calibration.h5")).unwrap();
            h.dataset("calibration_accepted")
                .unwrap()
                .write_scalar(&false)
                .unwrap();
        }
        assert!(MonthlyCalibration::load(&root, name, epoch).is_err());
        std::fs::remove_dir_all(root).unwrap();
    }
}
