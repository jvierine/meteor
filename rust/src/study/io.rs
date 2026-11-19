//! Native HDF5 input, atomic sidecars and provenance. No Python runtime.
pub mod monthly_calibration;
use anyhow::{bail, ensure, Context, Result};
use hdf5::{
    types::{FixedAscii, TypeDescriptor, VarLenAscii, VarLenUnicode},
    File, Group, H5Type,
};
use num_complex::Complex64 as C;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
    str::FromStr,
    time::UNIX_EPOCH,
};

pub const PHASE_DEG: [f64; 16] = [
    160.706296, 17.715985, 5.499101, 0., -5.865708, -12.842389, 4.229617, -8.033325, 123.543139,
    76.720319, 100.305434, 59.669542, 48.753974, 108.650792, 60.193235, 76.198433,
];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Job {
    pub mode: String,
    pub day: String,
    pub folder: PathBuf,
    pub names: Vec<String>,
}
pub fn day_jobs(root: &Path, days: &[String], maximum: usize) -> Result<Vec<Job>> {
    ensure!(
        !days.is_empty() && days.len() <= 4,
        "calibration sample requires one to four dates"
    );
    let parsed: Vec<_> = days
        .iter()
        .map(|d| chrono::NaiveDate::parse_from_str(d, "%Y%m%d"))
        .collect::<std::result::Result<_, _>>()?;
    ensure!(
        parsed.windows(2).all(|d| d[1] > d[0]),
        "days must be distinct and increasing"
    );
    let mut jobs = Vec::new();
    for day in days {
        let folder = root.join(&day[..4]).join(&day[4..6]);
        let h = File::open(folder.join("kep_collect.h5"))?;
        let mut names: Vec<_> = strings(&h.dataset("fn")?)?
            .iter()
            .filter_map(|s| {
                Path::new(s)
                    .file_name()
                    .map(|s| s.to_string_lossy().into_owned())
            })
            .filter(|s| s.starts_with(day))
            .collect();
        names.sort();
        names.dedup();
        ensure!(!names.is_empty(), "no catalogue events for {day}");
        if maximum > 0 && names.len() > maximum {
            ensure!(maximum >= 2, "sample must contain at least two events");
            names = (0..maximum)
                .map(|i| names[i * (names.len() - 1) / (maximum - 1)].clone())
                .collect();
        }
        jobs.push(Job {
            mode: "selected-day-calibration".into(),
            day: day.clone(),
            folder,
            names,
        });
    }
    Ok(jobs)
}

pub fn strings(dataset: &hdf5::Dataset) -> Result<Vec<String>> {
    // Legacy empty catalogues use NumPy's default float dtype for fn=[].
    if dataset.size() == 0 {
        return Ok(Vec::new());
    }
    Ok(match dataset.dtype()?.to_descriptor()? {
        TypeDescriptor::VarLenUnicode => dataset
            .read_raw::<VarLenUnicode>()?
            .iter()
            .map(ToString::to_string)
            .collect(),
        TypeDescriptor::VarLenAscii => dataset
            .read_raw::<VarLenAscii>()?
            .iter()
            .map(ToString::to_string)
            .collect(),
        TypeDescriptor::FixedAscii(n) if n <= 4096 => dataset
            .read_raw::<FixedAscii<4096>>()?
            .iter()
            .map(ToString::to_string)
            .collect(),
        t => bail!("unsupported string type {t:?}"),
    })
}
pub fn inventory(root: &Path, months: &[String]) -> Result<Vec<Job>> {
    let mut paths = Vec::new();
    for year in std::fs::read_dir(root)? {
        let p = year?.path();
        let name = p.file_name().unwrap().to_string_lossy();
        if name.len() != 4 || !name.starts_with("20") || !p.is_dir() {
            continue;
        }
        for month in std::fs::read_dir(p)? {
            let p = month?.path().join("kep_collect.h5");
            if p.is_file() {
                paths.push(p);
            }
        }
    }
    paths.sort();
    let mut jobs = Vec::new();
    for path in paths {
        let folder = path.parent().unwrap();
        let month = folder.file_name().unwrap().to_str().unwrap();
        let year = folder
            .parent()
            .unwrap()
            .file_name()
            .unwrap()
            .to_str()
            .unwrap();
        let ym = format!("{year}{month}");
        if !months.is_empty() && !months.contains(&ym) {
            continue;
        }
        let f = File::open(&path)?;
        let names: Vec<String> = strings(&f.dataset("fn")?)
            .with_context(|| format!("catalogue {}", path.display()))?
            .iter()
            .map(|s| {
                Path::new(s)
                    .file_name()
                    .unwrap()
                    .to_string_lossy()
                    .into_owned()
            })
            .collect();
        let mut counts = BTreeMap::<String, usize>::new();
        for n in &names {
            if n.len() >= 8 && n[..8].bytes().all(|b| b.is_ascii_digit()) {
                *counts.entry(n[..8].into()).or_default() += 1;
            }
        }
        let eligible: Vec<_> = counts
            .iter()
            .filter(|(_, n)| **n >= 100)
            .map(|(d, _)| d.clone())
            .collect();
        let dates = if eligible.is_empty() {
            counts.keys().cloned().collect()
        } else {
            eligible
        };
        let Some(day) = dates
            .iter()
            .min_by_key(|d| ((d[6..8].parse::<i32>().unwrap() - 15).abs(), *d))
            .cloned()
        else {
            continue;
        };
        jobs.push(Job {
            mode: "monthly".into(),
            day: day.clone(),
            folder: folder.into(),
            names: names
                .iter()
                .filter(|s| s.starts_with(&day))
                .cloned()
                .collect(),
        });
        if month == "12" {
            for dd in 12..=16 {
                let day = format!("{ym}{dd:02}");
                if counts.contains_key(&day) {
                    jobs.push(Job {
                        mode: "geminids".into(),
                        day: day.clone(),
                        folder: folder.into(),
                        names: names
                            .iter()
                            .filter(|s| s.starts_with(&day))
                            .cloned()
                            .collect(),
                    });
                }
            }
        }
    }
    Ok(jobs)
}

#[derive(Clone)]
pub struct Event {
    pub name: String,
    pub path: PathBuf,
    pub mtime: i64,
    pub epoch: f64,
    pub train: bool,
    pub pairs: Vec<[usize; 2]>,
    pub xy: Vec<[f64; 2]>,
    pub raw: Vec<C>,
    pub background: Vec<C>,
    pub std: Vec<f64>,
    pub row: Vec<usize>,
    pub pulse: Vec<i64>,
    pub time: Vec<f64>,
    pub range: Vec<f64>,
    pub snr: Vec<f64>,
    pub old_keep: Vec<bool>,
    pub fit_keep: Vec<bool>,
    pub doppler: Vec<f64>,
    pub original: [f64; 7],
    pub range_gate: f64,
    pub minimum_range: f64,
}
fn read_event(path: &Path) -> Result<Option<Event>> {
    let h = File::open(path)?;
    if !h.link_exists("do_orbit") || !h.dataset("do_orbit")?.read_scalar::<bool>()? {
        return Ok(None);
    }
    let zds = h.dataset("zxc")?;
    let shape = zds.shape();
    ensure!(shape.len() == 2, "zxc must be 2D");
    let z = zds.read_raw::<C>()?;
    let snr_all = h.dataset("snr")?.read_raw::<f64>()?;
    let mut row = Vec::new();
    for i in 0..shape[0].min(snr_all.len()) {
        if snr_all[i].is_finite()
            && snr_all[i] > 0.
            && z[i * shape[1]..(i + 1) * shape[1]]
                .iter()
                .all(|v| v.re.is_finite() && v.im.is_finite())
        {
            row.push(i);
        }
    }
    if row.is_empty() {
        return Ok(None);
    }
    let pairs_data = h.dataset("pairs")?.read_raw::<i64>()?;
    let pairs: Vec<_> = pairs_data
        .chunks_exact(2)
        .map(|p| [p[0] as usize, p[1] as usize])
        .collect();
    ensure!(pairs.len() == shape[1], "pair/visibility count mismatch");
    let x = h.dataset("x")?.read_raw::<f64>()?;
    let y = h.dataset("y")?.read_raw::<f64>()?;
    ensure!(
        x.len() == y.len() && pairs.iter().flatten().all(|p| *p < x.len()),
        "invalid antenna geometry"
    );
    let xy = x.iter().zip(y).map(|(x, y)| [*x, y]).collect();
    let old_indices = h.dataset("gidx")?.read_raw::<i64>()?;
    let old: BTreeSet<_> = old_indices.iter().copied().collect();
    let times = h.dataset("t_idx")?.read_raw::<i64>()?;
    let ranges = measured_ranges(&h, shape[0], &old_indices)?;
    let fit: BTreeSet<_> = h
        .dataset("msis_timevec")?
        .read_raw::<f64>()?
        .iter()
        .map(|v| (v * 1e9).round() as i64)
        .collect();
    let pp = h.dataset("zpp")?.read_raw::<C>()?;
    ensure!(
        row.iter()
            .all(|r| *r < times.len() && *r < ranges.len() && *r < pp.len()),
        "pulse arrays not aligned"
    );
    let bg = if h.link_exists("zxc_bg") {
        h.dataset("zxc_bg")?.read_raw::<C>()?
    } else {
        vec![C::new(f64::NAN, f64::NAN); z.len()]
    };
    let std = if h.link_exists("zxc_std") {
        h.dataset("zxc_std")?.read_raw::<f64>()?
    } else {
        vec![f64::NAN; z.len()]
    };
    ensure!(
        bg.len() == z.len() && std.len() == z.len(),
        "cross-correlation uncertainty arrays not aligned"
    );
    let take_complex = |v: &[C]| {
        row.iter()
            .flat_map(|r| v[*r * shape[1]..(*r + 1) * shape[1]].iter().copied())
            .collect()
    };
    let name = path.file_name().unwrap().to_string_lossy().into_owned();
    let digest = Sha256::digest(name.as_bytes());
    let original_vec = h.dataset("msis_xhat")?.read_raw::<f64>()?;
    let original: [f64; 7] = original_vec
        .try_into()
        .map_err(|_| anyhow::anyhow!("invalid stored trajectory parameters"))?;
    let rvec = h.dataset("rvec")?.read_raw::<f64>()?;
    ensure!(rvec.len() >= 2, "no range grid");
    let event = Event {
        name,
        path: path.into(),
        mtime: std::fs::metadata(path)?
            .modified()?
            .duration_since(UNIX_EPOCH)?
            .as_nanos() as i64,
        epoch: h.dataset("t0")?.read_scalar::<f64>()?,
        train: u32::from_be_bytes(digest[..4].try_into().unwrap()) % 5 != 0,
        pairs,
        xy,
        raw: take_complex(&z),
        background: take_complex(&bg),
        std: row
            .iter()
            .flat_map(|r| std[*r * shape[1]..(*r + 1) * shape[1]].iter().copied())
            .collect(),
        old_keep: row.iter().map(|r| old.contains(&(*r as i64))).collect(),
        fit_keep: row
            .iter()
            .map(|r| fit.contains(&((times[*r] as f64 * 0.001 * 1e9).round() as i64)))
            .collect(),
        pulse: row.iter().map(|r| times[*r]).collect(),
        time: row.iter().map(|r| times[*r] as f64 * 0.001).collect(),
        range: row.iter().map(|r| ranges[*r]).collect(),
        snr: row.iter().map(|r| snr_all[*r]).collect(),
        doppler: row.iter().map(|r| pp[*r].arg()).collect(),
        row,
        original,
        range_gate: rvec[1] - rvec[0],
        minimum_range: rvec[0],
    };
    Ok(Some(event))
}

fn measured_ranges(h: &File, count: usize, retained: &[i64]) -> Result<Vec<f64>> {
    if h.link_exists("r") {
        let ranges = h.dataset("r")?.read_raw::<f64>()?;
        ensure!(ranges.len() == count, "measured range array not aligned");
        return Ok(ranges);
    }
    // Legacy rv contains measured (not trajectory-model) ranges at gidx rows.
    // Coarse gates fill other rows for calibration; rv takes precedence for fits.
    let mut ranges = vec![f64::NAN; count];
    if h.link_exists("r_idx") && h.link_exists("rvec") {
        let gates = h.dataset("r_idx")?.read_raw::<i64>()?;
        let grid = h.dataset("rvec")?.read_raw::<f64>()?;
        for (r, gate) in ranges.iter_mut().zip(gates) {
            if gate >= 0 {
                if let Some(value) = grid.get(gate as usize) {
                    *r = *value;
                }
            }
        }
    }
    if h.link_exists("rv") {
        let rv = h.dataset("rv")?.read_raw::<f64>()?;
        ensure!(rv.len() == retained.len(), "legacy rv/gidx mismatch");
        for (&index, value) in retained.iter().zip(rv) {
            ensure!(index >= 0 && (index as usize) < count, "invalid gidx");
            ranges[index as usize] = value;
        }
    }
    Ok(ranges)
}
pub fn read_events(job: &Job) -> (Vec<Event>, Vec<String>) {
    let mut events = Vec::new();
    let mut errors = Vec::new();
    for name in &job.names {
        match read_event(&job.folder.join(name)).with_context(|| name.clone()) {
            Ok(Some(e)) => events.push(e),
            Ok(None) => (),
            Err(e) => errors.push(format!("{e:#}")),
        }
    }
    (events, errors)
}

/// Phase-only replay from saved raw observables. No fitted trajectory is loaded.
pub fn calibration_sidecar(path: &Path) -> Result<Vec<Event>> {
    let h = File::open(path)?;
    let names = strings(&h.dataset("event_name")?)?;
    let accepted = h.dataset("event_accepted")?.read_raw::<bool>()?;
    ensure!(
        accepted.len() == names.len() && accepted.iter().all(|v| *v),
        "sidecar contains non-accepted events"
    );
    let pairs: Vec<_> = h
        .dataset("pairs")?
        .read_raw::<i64>()?
        .chunks_exact(2)
        .map(|p| [p[0] as usize, p[1] as usize])
        .collect();
    let xy: Vec<_> = h
        .dataset("antenna_xy_m")?
        .read_raw::<f64>()?
        .chunks_exact(2)
        .map(|p| [p[0], p[1]])
        .collect();
    let offsets = h.dataset("event_pulse_offset")?.read_raw::<u64>()?;
    let epoch = h.dataset("event_epoch_unix_s")?.read_raw::<f64>()?;
    let raw = h.dataset("raw_cross_correlation")?.read_raw::<C>()?;
    let bg = h
        .dataset("raw_cross_correlation_background")?
        .read_raw::<C>()?;
    let std = h.dataset("raw_cross_correlation_std")?.read_raw::<f64>()?;
    let time = h.dataset("relative_time_s")?.read_raw::<f64>()?;
    let ranges = h.dataset("range_m")?.read_raw::<f64>()?;
    let snr = h.dataset("snr_linear")?.read_raw::<f64>()?;
    let pulse = h.dataset("pulse_index")?.read_raw::<i64>()?;
    let rows = h.dataset("source_row_index")?.read_raw::<u64>()?;
    let old = h.dataset("old_imaging_retained")?.read_raw::<bool>()?;
    let fits = h
        .dataset("original_trajectory_retained")?
        .read_raw::<bool>()?;
    let doppler = h.dataset("doppler_phase_rad")?.read_raw::<f64>()?;
    ensure!(
        offsets.len() == names.len() + 1 && offsets.last().copied() == Some(time.len() as u64),
        "invalid sidecar offsets"
    );
    let references = h
        .dataset("reference_receiver_phase_rad")?
        .read_raw::<f64>()?;
    ensure!(
        references
            .iter()
            .zip(PHASE_DEG)
            .all(|(a, b)| (*a - b.to_radians()).abs() < 1e-9),
        "sidecar reference phases differ"
    );
    let mut result = Vec::new();
    let nb = pairs.len();
    for (i, name) in names.into_iter().enumerate() {
        let a = offsets[i] as usize;
        let b = offsets[i + 1] as usize;
        result.push(Event {
            name,
            path: path.into(),
            mtime: 0,
            epoch: epoch[i],
            train: true,
            pairs: pairs.clone(),
            xy: xy.clone(),
            raw: raw[a * nb..b * nb].to_vec(),
            background: bg[a * nb..b * nb].to_vec(),
            std: std[a * nb..b * nb].to_vec(),
            row: rows[a..b].iter().map(|v| *v as usize).collect(),
            pulse: pulse[a..b].to_vec(),
            time: time[a..b].to_vec(),
            range: ranges[a..b].to_vec(),
            snr: snr[a..b].to_vec(),
            old_keep: old[a..b].to_vec(),
            fit_keep: fits[a..b].to_vec(),
            doppler: doppler[a..b].to_vec(),
            original: [f64::NAN; 7],
            range_gate: f64::NAN,
            minimum_range: f64::NAN,
        });
    }
    Ok(result)
}
pub fn data<T: H5Type>(g: &Group, name: &str, values: &[T], shape: &[usize]) -> Result<()> {
    ensure!(
        shape.iter().product::<usize>() == values.len(),
        "{name}: shape mismatch"
    );
    let builder = g.new_dataset::<T>().shape(shape);
    let ds = if values.is_empty() {
        builder.create(name)?
    } else {
        builder.shuffle().deflate(4).create(name)?
    };
    ds.write_raw(values)?;
    Ok(())
}
pub fn scalar<T: H5Type>(g: &Group, name: &str, value: &T) -> Result<()> {
    g.new_dataset::<T>()
        .shape(())
        .create(name)?
        .write_scalar(value)?;
    Ok(())
}
pub fn attr<T: H5Type>(g: &Group, name: &str, value: &T) -> Result<()> {
    g.new_attr::<T>()
        .shape(())
        .create(name)?
        .write_scalar(value)?;
    Ok(())
}
pub fn text_attr(g: &Group, name: &str, value: &str) -> Result<()> {
    attr(g, name, &VarLenUnicode::from_str(value)?)
}
pub fn text_data(g: &Group, name: &str, values: &[String]) -> Result<()> {
    let a: Vec<_> = values
        .iter()
        .map(|v| VarLenUnicode::from_str(v))
        .collect::<std::result::Result<_, _>>()?;
    data(g, name, &a, &[a.len()])
}

/// Preserve explicitly audited experiment-mode exclusions in downstream products.
pub fn calibration_exclusions(source: &Group, destination: &Group) -> Result<()> {
    if !source.link_exists("excluded_event_name") { return Ok(()); }
    let count = source.dataset("excluded_events")?.read_scalar::<u64>()? as usize;
    for key in ["excluded_event_name", "excluded_experiment_tag", "excluded_experiment_comment", "excluded_reason", "requested_observation_days"] {
        let values = strings(&source.dataset(key)?)?;
        ensure!(key == "requested_observation_days" || values.len() == count, "inconsistent exclusion audit: {key}");
        text_data(destination, key, &values)?;
    }
    for key in ["accepted_source_events", "excluded_events"] {
        scalar(destination, key, &source.dataset(key)?.read_scalar::<u64>()?)?;
    }
    Ok(())
}
pub fn geometry(events: &[Event]) -> Result<()> {
    if let Some(first) = events.first() {
        ensure!(
            events
                .iter()
                .all(|e| e.pairs == first.pairs && e.xy == first.xy),
            "geometry changed within a calibration day"
        );
    }
    Ok(())
}
pub fn sidecar(
    job: &Job,
    events: &[Event],
    errors: &[String],
    output: &Path,
    rank: i32,
    size: i32,
    overwrite: bool,
) -> Result<PathBuf> {
    let path = output
        .join("sidecars")
        .join(format!("{}_{}_cross_phases.h5", job.mode, job.day));
    if path.exists() && !overwrite {
        return Ok(path);
    }
    geometry(events)?;
    std::fs::create_dir_all(path.parent().unwrap())?;
    let tmp = path.with_extension(format!("rank{rank}.partial.h5"));
    let h = File::create(&tmp)?;
    text_attr(&h, "schema", "maarsy-calibration-observations-v2-rust")?;
    text_attr(&h, "date", &job.day)?;
    text_attr(&h, "purpose", &job.mode)?;
    text_attr(
        &h,
        "source_catalogue",
        &job.folder.join("kep_collect.h5").to_string_lossy(),
    )?;
    text_attr(
        &h,
        "source_commit",
        option_env!("MAARSY_SOURCE_COMMIT").unwrap_or("unrecorded-build"),
    )?;
    text_attr(
        &h,
        "processing_backend",
        "standalone Rust MPI; native HDF5 reader/writer; no Python runtime",
    )?;
    text_attr(
        &h,
        "accepted_event_rule",
        "kep_collect membership AND do_orbit=True",
    )?;
    text_attr(&h,"pulse_rule","all finite cross-correlation pulses with positive linear SNR; no old coherence cut or subsampling")?;
    text_attr(
        &h,
        "phase_convention",
        "angle(z_a*conj(z_b)); raw, no receiver phase correction applied",
    )?;
    text_attr(
        &h,
        "calibration_application",
        "corrected_phase=raw_phase+phase_b-phase_a",
    )?;
    attr(&h, "mpi_rank", &rank)?;
    attr(&h, "mpi_size", &size)?;
    attr(&h, "frequency_hz", &53.5e6)?;
    attr(&h, "ipp_s", &0.001)?;
    attr(&h, "catalogue_entries", &(job.names.len() as u64))?;
    attr(&h, "accepted_events", &(events.len() as u64))?;
    text_data(&h, "read_errors", errors)?;
    text_data(
        &h,
        "event_name",
        &events.iter().map(|e| e.name.clone()).collect::<Vec<_>>(),
    )?;
    text_data(
        &h,
        "source_event_path",
        &events
            .iter()
            .map(|e| e.path.to_string_lossy().into_owned())
            .collect::<Vec<_>>(),
    )?;
    let offsets: Vec<u64> = std::iter::once(0)
        .chain(events.iter().scan(0u64, |sum, e| {
            *sum += e.time.len() as u64;
            Some(*sum)
        }))
        .collect();
    data(&h, "event_pulse_offset", &offsets, &[offsets.len()])?;
    data(
        &h,
        "event_epoch_unix_s",
        &events.iter().map(|e| e.epoch).collect::<Vec<_>>(),
        &[events.len()],
    )?;
    data(
        &h,
        "source_mtime_ns",
        &events.iter().map(|e| e.mtime).collect::<Vec<_>>(),
        &[events.len()],
    )?;
    data(
        &h,
        "event_train",
        &events.iter().map(|e| e.train).collect::<Vec<_>>(),
        &[events.len()],
    )?;
    data(
        &h,
        "event_accepted",
        &vec![true; events.len()],
        &[events.len()],
    )?;
    data(
        &h,
        "reference_receiver_phase_rad",
        &PHASE_DEG.map(f64::to_radians),
        &[16],
    )?;
    let np = *offsets.last().unwrap() as usize;
    attr(&h, "valid_pulses", &(np as u64))?;
    if let Some(first) = events.first() {
        let nb = first.pairs.len();
        let flatten_c = |f: fn(&Event) -> &Vec<C>| {
            events
                .iter()
                .flat_map(|e| {
                    f(e).iter()
                        .map(|v| num_complex::Complex32::new(v.re as f32, v.im as f32))
                })
                .collect::<Vec<_>>()
        };
        let raw = flatten_c(|e| &e.raw);
        let phase: Vec<f32> = events
            .iter()
            .flat_map(|e| {
                e.raw.iter().map(|v| {
                    if v.norm_sqr() > 0. {
                        v.arg() as f32
                    } else {
                        f32::NAN
                    }
                })
            })
            .collect();
        let valid: Vec<bool> = events
            .iter()
            .flat_map(|e| e.raw.iter().map(|v| v.norm_sqr() > 0.))
            .collect();
        data(
            &h,
            "pairs",
            &first
                .pairs
                .iter()
                .flatten()
                .map(|v| *v as i64)
                .collect::<Vec<_>>(),
            &[nb, 2],
        )?;
        data(
            &h,
            "antenna_xy_m",
            &first.xy.iter().flatten().copied().collect::<Vec<_>>(),
            &[first.xy.len(), 2],
        )?;
        data(&h, "raw_cross_correlation", &raw, &[np, nb])?;
        data(&h, "cross_phase_rad", &phase, &[np, nb])?;
        data(&h, "baseline_valid", &valid, &[np, nb])?;
        data(
            &h,
            "raw_cross_correlation_background",
            &flatten_c(|e| &e.background),
            &[np, nb],
        )?;
        data(
            &h,
            "raw_cross_correlation_std",
            &events
                .iter()
                .flat_map(|e| e.std.iter().map(|v| *v as f32))
                .collect::<Vec<_>>(),
            &[np, nb],
        )?;
        for (key, get) in [
            (
                "relative_time_s",
                (|e: &Event| &e.time) as fn(&Event) -> &Vec<f64>,
            ),
            ("snr_linear", |e| &e.snr),
            ("range_m", |e| &e.range),
            ("doppler_phase_rad", |e| &e.doppler),
        ] {
            data(
                &h,
                key,
                &events
                    .iter()
                    .flat_map(|e| get(e).iter().copied())
                    .collect::<Vec<_>>(),
                &[np],
            )?;
        }
        data(
            &h,
            "event_index",
            &events
                .iter()
                .enumerate()
                .flat_map(|(i, e)| std::iter::repeat_n(i as i64, e.time.len()))
                .collect::<Vec<_>>(),
            &[np],
        )?;
        data(
            &h,
            "pulse_index",
            &events
                .iter()
                .flat_map(|e| e.pulse.iter().copied())
                .collect::<Vec<_>>(),
            &[np],
        )?;
        data(
            &h,
            "source_row_index",
            &events
                .iter()
                .flat_map(|e| e.row.iter().map(|i| *i as i64))
                .collect::<Vec<_>>(),
            &[np],
        )?;
        data(
            &h,
            "old_imaging_retained",
            &events
                .iter()
                .flat_map(|e| e.old_keep.iter().copied())
                .collect::<Vec<_>>(),
            &[np],
        )?;
        data(
            &h,
            "original_trajectory_retained",
            &events
                .iter()
                .flat_map(|e| e.fit_keep.iter().copied())
                .collect::<Vec<_>>(),
            &[np],
        )?;
    }
    h.flush()?;
    drop(h);
    std::fs::rename(tmp, &path)?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    #[test]
    fn experiment_exclusion_audit_survives_publication_copy() {
        let root = std::env::temp_dir().join(format!("maarsy-exclusions-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        {
            let source = hdf5::File::create(root.join("source.h5")).unwrap();
            let output = hdf5::File::create(root.join("output.h5")).unwrap();
            for (key, value) in [("excluded_event_name", "20160610_event.ud3.h5"), ("excluded_experiment_tag", "meso017ann"), ("excluded_experiment_comment", "one anemone TX"), ("excluded_reason", "different transmit mode"), ("requested_observation_days", "20160610")] {
                super::text_data(&source, key, &[value.into()]).unwrap();
            }
            super::scalar(&source, "excluded_events", &1_u64).unwrap();
            super::scalar(&source, "accepted_source_events", &21_u64).unwrap();
            super::calibration_exclusions(&source, &output).unwrap();
            assert_eq!(super::strings(&output.dataset("excluded_experiment_tag").unwrap()).unwrap(), ["meso017ann"]);
            assert_eq!(output.dataset("excluded_events").unwrap().read_scalar::<u64>().unwrap(), 1);
        }
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn four_spaced_dates_preserve_all_entries_and_reject_duplicates() {
        let root = std::env::temp_dir().join(format!("maarsy-four-days-{}", std::process::id()));
        let folder = root.join("2022/12");
        std::fs::create_dir_all(&folder).unwrap();
        let days: Vec<String> = ["20221204", "20221212", "20221220", "20221228"].map(str::to_owned).into();
        {
            let h = hdf5::File::create(folder.join("kep_collect.h5")).unwrap();
            let names: Vec<_> = days.iter().flat_map(|d| (0..5).map(move |i| format!("{d}_{i:04}_event.ud3.h5"))).collect();
            super::text_data(&h, "fn", &names).unwrap();
        }
        let jobs = super::day_jobs(&root, &days, 0).unwrap();
        assert_eq!(jobs.len(), 4);
        assert!(jobs.iter().all(|j| j.names.len() == 5));
        assert!(super::day_jobs(&root, &days, 2).unwrap().iter().all(|j| j.names.len() == 2));
        assert!(super::day_jobs(&root, &[days[0].clone(), days[0].clone()], 0).is_err());
        assert!(super::day_jobs(&root, &[days[1].clone(), days[0].clone()], 0).is_err());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn legacy_ranges_preserve_measured_retained_values_and_all_rows() {
        let path =
            std::env::temp_dir().join(format!("maarsy-legacy-ranges-{}.h5", std::process::id()));
        {
            let h = hdf5::File::create(&path).unwrap();
            super::data(&h, "rvec", &[90_000_f64, 90_150., 90_300.], &[3]).unwrap();
            super::data(&h, "r_idx", &[0_i64, 1, 2, -1], &[4]).unwrap();
            super::data(&h, "rv", &[90_162_f64, 90_288.], &[2]).unwrap();
            let ranges = super::measured_ranges(&h, 4, &[1, 2]).unwrap();
            assert_eq!(&ranges[..3], &[90_000., 90_162., 90_288.]);
            assert!(ranges[3].is_nan());
        }
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn legacy_empty_float_filename_array_is_an_empty_catalogue() {
        let path =
            std::env::temp_dir().join(format!("maarsy-empty-catalogue-{}.h5", std::process::id()));
        {
            let f = hdf5::File::create(&path).unwrap();
            let ds = f.new_dataset::<f64>().shape([0]).create("fn").unwrap();
            assert!(super::strings(&ds).unwrap().is_empty());
        }
        std::fs::remove_file(path).unwrap();
    }
}
