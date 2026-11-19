//! Consolidate completed WMPL months without refitting or changing calibration.
#[cfg(feature = "pipeline")]
mod app {
    use anyhow::{bail, ensure, Result};
    use clap::Parser;
    use hdf5::{
        types::{FloatSize, IntSize, TypeDescriptor},
        File, Group, H5Type,
    };
    use maarsy_native::study::io;
    use serde::Deserialize;
    use std::{collections::BTreeSet, path::PathBuf, str::FromStr};

    #[derive(Parser)]
    struct Args {
        #[arg(long)]
        run: PathBuf,
        #[arg(long)]
        output: PathBuf,
    }
    #[derive(Deserialize)]
    struct Month {
        catalogue: PathBuf,
        month: String,
        rows: usize,
        flagged: usize,
    }
    #[derive(Deserialize)]
    struct Completion {
        status: String,
        rows: usize,
        flagged: usize,
        settings_sha256: String,
        months: Vec<Month>,
    }

    fn read_text(h: &Group, key: &str) -> Result<String> {
        Ok(h.attr(key)?
            .read_scalar::<hdf5::types::VarLenUnicode>()?
            .to_string())
    }
    fn concat<T: H5Type + PartialEq>(
        files: &[File],
        out: &File,
        key: &str,
        n: usize,
    ) -> Result<()> {
        let first = files[0].dataset(key)?;
        let mut shape = first.shape();
        if shape.is_empty() {
            let value = first.read_scalar::<T>()?;
            for h in files {
                ensure!(
                    h.dataset(key)?.read_scalar::<T>()? == value,
                    "scalar differs: {key}"
                );
            }
            io::scalar(out, key, &value)?;
            return Ok(());
        }
        let mut values = Vec::new();
        for h in files {
            let ds = h.dataset(key)?;
            ensure!(ds.shape()[1..] == shape[1..], "shape differs: {key}");
            values.extend(ds.read_raw::<T>()?);
        }
        shape[0] = n;
        io::data(out, key, &values, &shape)?;
        if first.attr_names()?.iter().any(|s| s == "units_definition") {
            let attr = first.attr("units_definition")?;
            let unit = match attr.dtype()?.to_descriptor()? {
                TypeDescriptor::Unsigned(IntSize::U1) => String::from_utf8(attr.read_raw::<u8>()?)?,
                _ => attr
                    .read_scalar::<hdf5::types::VarLenUnicode>()?
                    .to_string(),
            };
            text_dataset_attr(&out.dataset(key)?, "units_definition", &unit)?;
        }
        Ok(())
    }
    fn subset(source: &File, out: &File, rows: &[u64], key: &str) -> Result<()> {
        let ds = source.dataset(key)?;
        let mut shape = ds.shape();
        let width = shape[1..].iter().product::<usize>();
        let all = ds.read_raw::<f64>()?;
        let selected: Vec<_> = rows
            .iter()
            .flat_map(|&r| {
                all[r as usize * width..(r as usize + 1) * width]
                    .iter()
                    .copied()
            })
            .collect();
        shape[0] = rows.len();
        io::data(out, key, &selected, &shape)?;
        Ok(())
    }
    fn same(a: f64, b: f64) -> bool {
        a == b || (a.is_nan() && b.is_nan())
    }
    fn verify_source(source: &File, out: &File, rows: &[u64], key: &str) -> Result<()> {
        let original = source.dataset(key)?;
        let width = original.shape()[1..].iter().product::<usize>();
        let all = original.read_raw::<f64>()?;
        let v = out.dataset(key)?.read_raw::<f64>()?;
        for (i, &r) in rows.iter().enumerate() {
            ensure!(
                all[r as usize * width..(r as usize + 1) * width]
                    .iter()
                    .zip(&v[i * width..(i + 1) * width])
                    .all(|(&a, &b)| same(a, b)),
                "archived source state changed: {key}, row {r}"
            );
        }
        Ok(())
    }
    fn annotate(out: &File, key: &str, value: &str) -> Result<()> {
        text_dataset_attr(&out.dataset(key)?, "definition", value)?;
        Ok(())
    }
    fn text_dataset_attr(ds: &hdf5::Dataset, key: &str, value: &str) -> Result<()> {
        ds.new_attr::<hdf5::types::VarLenUnicode>()
            .shape(())
            .create(key)?
            .write_scalar(&hdf5::types::VarLenUnicode::from_str(value)?)?;
        Ok(())
    }
    #[cfg(test)]
    mod tests {
        use super::*;
        fn dir(name: &str) -> PathBuf {
            let p =
                std::env::temp_dir().join(format!("wmpl-package-{}-{name}", std::process::id()));
            std::fs::create_dir_all(&p).unwrap();
            p
        }
        #[test]
        fn concatenation_preserves_shapes_values_and_missingness() -> Result<()> {
            let p = dir("concat");
            let a = File::create(p.join("a.h5"))?;
            let b = File::create(p.join("b.h5"))?;
            io::data(&a, "x", &[1., f64::NAN], &[1, 2])?;
            a.dataset("x")?
                .new_attr_builder()
                .with_data("m/s")
                .create("units_definition")?;
            io::data(&b, "x", &[3., 4., 5., 6.], &[2, 2])?;
            let out = File::create(p.join("out.h5"))?;
            concat::<f64>(&[a, b], &out, "x", 3)?;
            ensure!(out.dataset("x")?.shape() == vec![3, 2]);
            let x = out.dataset("x")?.read_raw::<f64>()?;
            ensure!(x[0] == 1. && x[1].is_nan() && x[2..] == [3., 4., 5., 6.]);
            ensure!(
                out.dataset("x")?
                    .attr("units_definition")?
                    .read_scalar::<hdf5::types::VarLenUnicode>()?
                    .as_str()
                    == "m/s"
            );
            drop(out);
            std::fs::remove_dir_all(p)?;
            Ok(())
        }
        #[test]
        fn inconsistent_scalar_settings_are_rejected() -> Result<()> {
            let p = dir("settings");
            let a = File::create(p.join("a.h5"))?;
            let b = File::create(p.join("b.h5"))?;
            io::scalar(&a, "draws", &512u64)?;
            io::scalar(&b, "draws", &1024u64)?;
            let out = File::create(p.join("out.h5"))?;
            ensure!(concat::<u64>(&[a, b], &out, "draws", 2).is_err());
            drop(out);
            std::fs::remove_dir_all(p)?;
            Ok(())
        }
    }
    pub fn run() -> Result<()> {
        let a = Args::parse();
        let c: Completion = serde_json::from_slice(&std::fs::read(a.run.join("completion.json"))?)?;
        ensure!(
            c.status == "complete" && !c.months.is_empty(),
            "run is incomplete"
        );
        ensure!(!a.output.exists(), "refusing to replace existing catalogue");
        let partial = a.output.with_extension("partial.h5");
        ensure!(!partial.exists(), "partial output already exists");
        let files: Vec<_> = c
            .months
            .iter()
            .map(|m| File::open(&m.catalogue))
            .collect::<hdf5::Result<_>>()?;
        let names = files[0].member_names()?;
        for (h, m) in files.iter().zip(&c.months) {
            ensure!(read_text(h, "status")? == "complete");
            ensure!(read_text(h, "settings_sha256")? == c.settings_sha256);
            ensure!(h.member_names()? == names, "monthly schemas differ");
            ensure!(h.dataset("source_row")?.size() == m.rows);
        }
        ensure!(c.months.iter().map(|m| m.rows).sum::<usize>() == c.rows);
        let mut rows = Vec::new();
        let mut ids = Vec::new();
        for h in &files {
            rows.extend(h.dataset("source_row")?.read_raw::<u64>()?);
            ids.extend(io::strings(&h.dataset("wmpl_event_id")?)?);
        }
        ensure!(
            rows.windows(2).all(|r| r[0] < r[1]),
            "duplicate or unordered source rows"
        );
        ensure!(
            ids.iter().collect::<BTreeSet<_>>().len() == c.rows,
            "duplicate event IDs"
        );
        let source_path = read_text(&files[0], "source_ecef_catalogue")?;
        let source = File::open(&source_path)?;
        let source_ids = io::strings(&source.dataset("event_id")?)?;
        ensure!(
            rows.iter()
                .zip(&ids)
                .all(|(&r, id)| source_ids.get(r as usize) == Some(id)),
            "source event identity mismatch"
        );
        if let Some(p) = a.output.parent() {
            std::fs::create_dir_all(p)?;
        }
        let out = File::create(&partial)?;
        let aliases = [
            ("wmpl_state_epoch_unix", "wmpl_detection_time_unix"),
            ("wmpl_orbit_epoch_unix", "wmpl_detection_time_unix"),
            ("wmple_vg", "wmpl_vg"),
            ("wmple_vg_sigma", "wmpl_vg_sigma"),
            (
                "wmpl_sun_centered_eclipritc_long",
                "wmpl_sun_centered_ecliptic_long",
            ),
            (
                "wmpl_sun_centered_eclipritc_long_sigma",
                "wmpl_sun_centered_ecliptic_long_sigma",
            ),
        ];
        for key in &names {
            if aliases.iter().any(|(alias, _)| alias == key) {
                continue;
            }
            let ds = files[0].dataset(key)?;
            match ds.dtype()?.to_descriptor()? {
                TypeDescriptor::Float(FloatSize::U8) => concat::<f64>(&files, &out, key, c.rows)?,
                TypeDescriptor::Unsigned(IntSize::U8) => concat::<u64>(&files, &out, key, c.rows)?,
                TypeDescriptor::Unsigned(IntSize::U4) => concat::<u32>(&files, &out, key, c.rows)?,
                TypeDescriptor::Unsigned(IntSize::U2) => concat::<u16>(&files, &out, key, c.rows)?,
                TypeDescriptor::VarLenUnicode | TypeDescriptor::VarLenAscii => {
                    let mut text = Vec::new();
                    for h in &files {
                        text.extend(io::strings(&h.dataset(key)?)?);
                    }
                    ensure!(text.len() == c.rows);
                    io::text_data(&out, key, &text)?;
                }
                kind => bail!("unsupported monthly type {key}: {kind:?}"),
            }
            println!("merged {key}");
        }
        for (alias, target) in aliases {
            out.link_hard(target, alias)?;
        }
        out.link_hard("wmpl_event_id", "event_id")?;
        for key in ["state_ecef", "state_covariance_ecef"] {
            verify_source(&source, &out, &rows, key)?;
        }
        let epochs = source.dataset("fit_epoch_unix_s")?.read_raw::<f64>()?;
        let times = out.dataset("wmpl_detection_time_unix")?.read_raw::<f64>()?;
        ensure!(
            rows.iter()
                .zip(times)
                .all(|(&r, t)| same(epochs[r as usize], t)),
            "source epoch mismatch"
        );
        let months: Vec<_> = c
            .months
            .iter()
            .flat_map(|m| std::iter::repeat_n(m.month.parse::<u32>().unwrap(), m.rows))
            .collect();
        io::data(&out, "source_month", &months, &[c.rows])?;
        let state = out.dataset("state_ecef")?.read_raw::<f64>()?;
        for (key, offset) in [("position_ecef_m", 0), ("velocity_ecef_m_s", 3)] {
            let v: Vec<_> = state
                .chunks_exact(6)
                .flat_map(|s| s[offset..offset + 3].iter().copied())
                .collect();
            io::data(&out, key, &v, &[c.rows, 3])?;
        }
        drop(state);
        let cov = out.dataset("state_covariance_ecef")?.read_raw::<f64>()?;
        for (key, r, col) in [
            ("position_covariance_ecef_m2", 0, 0),
            ("velocity_covariance_ecef_m2_s2", 3, 3),
            ("position_velocity_covariance_ecef_m2_s", 0, 3),
        ] {
            let v: Vec<_> = cov
                .chunks_exact(36)
                .flat_map(|s| {
                    (r..r + 3).flat_map(move |i| s[6 * i + col..6 * i + col + 3].iter().copied())
                })
                .collect();
            io::data(&out, key, &v, &[c.rows, 3, 3])?;
        }
        drop(cov);
        for key in [
            "fit_reference_height_m",
            "fit_reference_zenith_angle_deg",
            "initial_detection_height_m",
            "initial_detection_zenith_angle_deg",
            "initial_detection_position_ecef_m",
            "first_fitted_sample_time_offset_s",
            "mass_to_area_kg_m2",
            "mass_to_area_std_kg_m2",
            "rho_m_radius_kg_m2",
            "joint_state_mass_to_area_covariance_ecef",
            "fit_parameters_enu",
            "fit_parameter_covariance_enu",
            "msis_drag_factor",
            "source_mtime_unix_s",
        ] {
            subset(&source, &out, &rows, key)?;
        }
        for key in [
            "source_event_file",
            "source_monthly_catalogue",
            "fit_version",
            "source_error",
        ] {
            let all = io::strings(&source.dataset(key)?)?;
            let text: Vec<_> = rows.iter().map(|&r| all[r as usize].clone()).collect();
            io::text_data(&out, key, &text)?;
        }
        for key in ["station_ecef_m", "enu_to_ecef_rotation"] {
            let ds = source.dataset(key)?;
            io::data(&out, key, &ds.read_raw::<f64>()?, &ds.shape())?;
        }
        for key in files[0].attr_names()? {
            if key != "status" {
                io::text_attr(&out, &key, &read_text(&files[0], &key)?)?;
            }
        }
        io::text_attr(&out, "status", "complete")?;
        io::text_attr(&out,"scope","All accepted November/December entries in available 2016-2024 months; no 2021 November/December source catalogue; not the other ten calendar months. No additional quality/shower filter.")?;
        io::text_attr(&out,"state_definition","state_ecef=[x,y,z,vx,vy,vz], Earth-fixed WGS84 ECEF axes, metres and m/s, at wmpl_state_epoch_unix (archived near-detection reference). No atmospheric extrapolation or subsecond adjustment. ECEF velocity excludes Earth rotation.")?;
        io::text_attr(&out,"state_covariance_definition","Full covariance ordered [x,y,z,vx,vy,vz]; blocks in m^2, m^2/s and m^2/s^2. Position-velocity cross block is Cov(position,velocity); transpose is Cov(velocity,position).")?;
        io::text_attr(&out,"ancillary_definition","Additional archived fit fields retain source ECEF dataset definitions; initial_detection_position_ecef_m is at first selected pulse, while position_ecef_m and covariance describe the archived reference epoch. mass_to_area is m/A in kg/m^2, not mass. Seventh ENU fit parameter is rho_m*r; joint 7D ECEF covariance uses m/A.")?;
        io::text_attr(&out,"original_source_quality_flag_definition","1=source unreadable;2=malformed fit;4=nonfinite;8=asymmetric covariance;16=non-PSD covariance;32=nonpositive material parameter;64=first fitted measurement unavailable;128=nonincoming velocity. Flags are diagnostic, not an automatic scientific selection.")?;
        io::text_attr(
            &out,
            "package_source_commit",
            option_env!("MAARSY_SOURCE_COMMIT").unwrap_or("unrecorded"),
        )?;
        annotate(
            &out,
            "position_ecef_m",
            "[x,y,z] in metres at wmpl_state_epoch_unix",
        )?;
        annotate(
            &out,
            "velocity_ecef_m_s",
            "[vx,vy,vz] in m/s, Earth-fixed at wmpl_state_epoch_unix",
        )?;
        annotate(
            &out,
            "mass_to_area_kg_m2",
            "m/A in kg/m^2; not a direct mass estimate",
        )?;
        let flags = out.dataset("wmpl_quality_flags")?.read_raw::<u32>()?;
        let flagged = flags.iter().filter(|&&f| f != 0).count();
        ensure!(
            flagged == c.flagged && c.months.iter().map(|m| m.flagged).sum::<usize>() == flagged
        );
        io::scalar(&out, "event_count", &(c.rows as u64))?;
        io::scalar(&out, "flagged_event_count", &(flagged as u64))?;
        let keys = out.member_names()?;
        out.flush()?;
        drop(out);
        std::fs::rename(&partial, &a.output)?;
        let check = File::open(&a.output)?;
        ensure!(check.dataset("state_ecef")?.shape() == vec![c.rows, 6]);
        let listing = keys
            .iter()
            .map(|key| Ok(format!("{key} {:?}", check.dataset(key)?.shape())))
            .collect::<Result<Vec<_>>>()?
            .join("\n");
        std::fs::write(a.output.with_extension("keys.txt"), format!("{listing}\n"))?;
        println!(
            "COMPLETE {} rows; {} flagged; {} datasets/aliases; {}",
            c.rows,
            flagged,
            keys.len(),
            a.output.display()
        );
        println!("{listing}");
        Ok(())
    }
}
#[cfg(feature = "pipeline")]
fn main() -> anyhow::Result<()> {
    app::run()
}
#[cfg(not(feature = "pipeline"))]
fn main() {
    panic!("enable pipeline");
}
