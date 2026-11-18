//! Paired radiant histories and solar-trend/diurnal decomposition, native HDF5.
#[cfg(feature = "pipeline")]
mod pipeline {
    use anyhow::{ensure, Result};
    use clap::Parser;
    use maarsy_native::study::{io,radiant::geminid_with_limits};
    use nalgebra::{DMatrix, DVector};
    use rand::{Rng, SeedableRng, rngs::StdRng};
    use serde_json::json;
    use std::path::PathBuf;
    const CASES: [&str;3] = ["original_enu", "original_gcrs", "calibrated_gcrs"];
    #[derive(Parser)]
    struct Args {
        #[arg(long)] input: PathBuf,
        #[arg(long)] output: PathBuf,
        /// Exclude calibration dates without changing shower membership or pulse masks.
        #[arg(long)] minimum_epoch_utc: Option<f64>,
        #[arg(long)] exclude_utc_date: Vec<String>,
        #[arg(long,default_value_t=5.)] radiant_radius_deg:f64,
        #[arg(long,default_value_t=30000.)] geocentric_speed_min:f64,
        #[arg(long,default_value_t=40000.)] geocentric_speed_max:f64,
    }
    fn quantile(v: &[f64], q: f64) -> f64 {
        let mut sorted = v.to_vec(); sorted.sort_by(f64::total_cmp);
        let p = q * (sorted.len()-1) as f64; let i = p.floor() as usize;
        sorted[i] + (sorted[p.ceil() as usize] - sorted[i]) * (p-i as f64)
    }
    fn robust(a: &DMatrix<f64>, b: &DVector<f64>) -> Result<DVector<f64>> {
        let mut q = a.clone().svd(true,true).solve(b,1e-10).map_err(|e| anyhow::anyhow!(e))?;
        for _ in 0..30 {
            let residual = a * &q - b;
            let r: Vec<_> = residual.iter().copied().collect(); let median = quantile(&r,0.5);
            let scale = (1.4826 * quantile(&r.iter().map(|v|(v-median).abs()).collect::<Vec<_>>(),0.5)).max(0.05);
            let w = residual.map(|r| (1.5*scale/r.abs().max(1e-30)).min(1.).sqrt());
            let aw = DMatrix::from_fn(a.nrows(),a.ncols(),|i,j| a[(i,j)]*w[i]);
            let next = aw.svd(true,true).solve(&b.component_mul(&w),1e-10).map_err(|e| anyhow::anyhow!(e))?;
            let difference = (&q - &next).norm(); q = next;
            if difference < 1e-9 { break; }
        }
        Ok(q)
    }
    pub fn run() -> Result<()> {
        let args = Args::parse(); std::fs::create_dir_all(&args.output)?;
        let excluded_days:Vec<f64>=args.exclude_utc_date.iter().map(|d|chrono::NaiveDate::parse_from_str(d,"%Y%m%d").map(|d|d.and_hms_opt(0,0,0).unwrap().and_utc().timestamp() as f64)).collect::<std::result::Result<_,_>>()?;
        let mut paths: Vec<_> = std::fs::read_dir(&args.input)?.filter_map(|e| e.ok().map(|e|e.path())).filter(|p|p.file_name().unwrap().to_string_lossy().ends_with("_event.ud3.h5")).collect(); paths.sort();
        let mut names=Vec::new(); let mut excluded=Vec::new(); let mut epochs=Vec::new(); let mut all = vec![Vec::<[f64;6]>::new();3];
        let mut members=0;
        for path in paths {
            let h = hdf5::File::open(&path)?;
            let epoch=h.dataset("epoch_utc_unix")?.read_scalar::<f64>()?;
            if args.minimum_epoch_utc.is_some_and(|t| epoch<t) { continue; }
            if excluded_days.iter().any(|t|epoch>=*t&&epoch<*t+86400.){continue;}
            if !h.dataset("geminid_member")?.read_scalar::<bool>()? { continue; }
            let reference: [f64;6] = h.dataset("reference_radiant")?.read_raw::<f64>()?.try_into().map_err(|_|anyhow::anyhow!("reference radiant dimensions"))?;
            if !geminid_with_limits(&reference,args.radiant_radius_deg,args.geocentric_speed_min,args.geocentric_speed_max){continue;}
            members += 1;
            let row = (|| -> Result<Vec<[f64;6]>> {
                let mut row=Vec::new();
                for case in CASES {
                    let group = h.group(case)?;
                    ensure!(group.dataset("converged")?.read_scalar::<bool>()?, "{case} did not converge");
                    let r: [f64;6] = group.dataset("radiant")?.read_raw::<f64>()?.try_into().map_err(|_| anyhow::anyhow!("radiant dimensions"))?;
                    ensure!(r.iter().all(|v|v.is_finite()), "nonfinite radiant"); row.push(r);
                }
                Ok(row)
            })();
            match row {
                Ok(row) => { names.push(path.file_name().unwrap().to_string_lossy().into_owned()); epochs.push(h.dataset("epoch_utc_unix")?.read_scalar::<f64>()?); for i in 0..3 { all[i].push(row[i]); } }
                Err(e) => excluded.push(format!("{}: {e:#}",path.file_name().unwrap().to_string_lossy())),
            }
        }
        println!("Reference-selected Geminids: {members}; paired converged: {}; excluded: {}", epochs.len(), excluded.len());
        ensure!(epochs.len() >= 20, "only {} paired converged Geminids from {members} selected members",epochs.len());
        let n=epochs.len();
        let output = hdf5::File::create(args.output.join("radiant_history.h5"))?;
        if let Some(epoch)=args.minimum_epoch_utc {io::scalar(&output,"minimum_epoch_utc",&epoch)?;}
        io::data(&output,"excluded_utc_midnight_epochs",&excluded_days,&[excluded_days.len()])?;
        io::text_data(&output,"event_name",&names)?;
        io::text_data(&output,"excluded_events",&excluded)?;
        io::scalar(&output,"reference_selected_geminids",&(members as u64))?;
        io::scalar(&output,"radiant_selection_radius_deg",&args.radiant_radius_deg)?;
        io::data(&output,"geocentric_speed_selection_mps",&[args.geocentric_speed_min,args.geocentric_speed_max],&[2])?;
        io::data(&output,"epoch_utc_unix",&epochs,&[n])?;
        let hour: Vec<_> = epochs.iter().map(|t| (t/3600.+16.04139069818655/15.).rem_euclid(24.)).collect();
        io::data(&output,"local_mean_solar_hour",&hour,&[n])?;
        let frame_offsets: Vec<_> = all[0].iter().zip(&all[1]).map(|(a,b)| {
            let (ra, dec) = (a[0].to_radians(), a[1].to_radians());
            let (rb, db) = (b[0].to_radians(), b[1].to_radians());
            (dec.sin()*db.sin()+dec.cos()*db.cos()*(ra-rb).cos()).clamp(-1.,1.).acos().to_degrees()*60.
        }).collect();
        io::data(&output,"ENU_to_GCRS_radiant_separation_arcmin",&frame_offsets,&[n])?;
        println!("ENU-to-GCRS radiant change: median {:.4}, maximum {:.4} arcmin",quantile(&frame_offsets,0.5),quantile(&frame_offsets,1.));
        io::text_attr(&output,"uncertainty","hourly 95 percent event-resampling intervals; excludes systematic antenna calibration and trajectory model uncertainty")?;
        io::text_attr(&output,"comparison","same reference-selected meteors converged in all three cases; same original pulse masks; geocentric incoming asymptotes, solar longitude at detection")?;
        let longitude_center=quantile(&all[0].iter().map(|r|r[3]).collect::<Vec<_>>(),0.5);
        io::text_attr(&output,"longitude_representation","canonical angles in radiant dataset; regression and plotted angles unwrapped around the reference-case median")?;
        let mut series = Vec::new();
        for (i,case) in CASES.iter().enumerate() {
            let group = output.create_group(case)?;
            io::data(&group,"radiant",&all[i].iter().flatten().copied().collect::<Vec<_>>(),&[n,6])?;
            let solar: Vec<_> = all[i].iter().map(|r|r[5]).collect(); let center = quantile(&solar,0.5);
            let design = DMatrix::from_fn(n,4,|r,c| match c {0=>1.,1=>solar[r]-center,2=>(std::f64::consts::TAU*hour[r]/24.).cos(),_=>(std::f64::consts::TAU*hour[r]/24.).sin()});
            let mut axes=Vec::new();
            for axis in [3,4] {
                let y = DVector::from_iterator(n,all[i].iter().map(|r|if axis==3 {longitude_center+(r[axis]-longitude_center+180.).rem_euclid(360.)-180.}else{r[axis]}));
                let q=robust(&design,&y)?;
                let residual: Vec<_> = (0..n).map(|r|y[r]-q[0]-q[1]*(solar[r]-center)).collect();
                let ag=group.create_group(if axis==3{"longitude"}else{"latitude"})?;
                io::data(&ag,"intercept_solar_slope_daily_cos_sin",q.as_slice(),&[4])?;
                io::data(&ag,"solar_detrended_residual_deg",&residual,&[n])?;
                let mut rng=StdRng::seed_from_u64(20261118+axis as u64); let mut bins=Vec::new();
                for h in 0..24 {
                    let values: Vec<_>=(0..n).filter(|r|hour[*r]>=h as f64&&hour[*r]<(h+1) as f64).map(|r|residual[r]).collect();
                    if values.len()<5 {continue;}
                    let draws: Vec<_>=(0..200).map(|_|quantile(&(0..values.len()).map(|_|values[rng.gen_range(0..values.len())]).collect::<Vec<_>>(),0.5)).collect();
                    bins.push([h as f64+0.5,quantile(&values,0.5),quantile(&draws,0.025),quantile(&draws,0.975),values.len() as f64]);
                }
                io::data(&ag,"hourly_median_lower_upper_count",&bins.iter().flatten().copied().collect::<Vec<_>>(),&[bins.len(),5])?;
                let amplitude=2.*q[2].hypot(q[3]); io::scalar(&ag,"daily_peak_to_peak_deg",&amplitude)?;
                // Identical bootstrap indices across cases retain paired differences.
                let mut rng=StdRng::seed_from_u64(20261119+axis as u64);
                let mut amplitudes=Vec::new();
                for _ in 0..200 {
                    let indices:Vec<_>=(0..n).map(|_|rng.gen_range(0..n)).collect();
                    let a=DMatrix::from_fn(n,4,|r,c|design[(indices[r],c)]);
                    let b=DVector::from_iterator(n,indices.iter().map(|r|y[*r]));
                    let draw=robust(&a,&b)?; amplitudes.push(2.*draw[2].hypot(draw[3]));
                }
                let ci=[quantile(&amplitudes,0.025),quantile(&amplitudes,0.975)];
                io::data(&ag,"daily_peak_to_peak_bootstrap_deg",&amplitudes,&[amplitudes.len()])?;
                io::data(&ag,"daily_peak_to_peak_ci95_deg",&ci,&[2])?;
                axes.push(json!({"raw":y.as_slice(),"hourly":bins,"daily_peak_to_peak_deg":amplitude,"daily_peak_to_peak_ci95_deg":ci,"solar_slope":q[1]}));
            }
            println!("{case}: {n} paired meteors; daily peak-to-peak longitude {:.4}, latitude {:.4} deg",axes[0]["daily_peak_to_peak_deg"].as_f64().unwrap(),axes[1]["daily_peak_to_peak_deg"].as_f64().unwrap());
            series.push(json!({"case":case,"axes":axes}));
        }
        output.flush()?;
        let day: Vec<_> = epochs.iter().map(|t|(t-1669852800.)/86400.+1.).collect();
        std::fs::write(args.output.join("plot_spec.json"),serde_json::to_vec(&json!({"kind":"geminid_gcrs","events":n,"reference_selected":members,"excluded":excluded.len(),"minimum_epoch_utc":args.minimum_epoch_utc,"radiant_radius_deg":args.radiant_radius_deg,"geocentric_speed_bounds_mps":[args.geocentric_speed_min,args.geocentric_speed_max],"december_utc_day":day,"series":series}))?)?;
        Ok(())
    }
}
#[cfg(feature = "pipeline")]
fn main() -> anyhow::Result<()> { pipeline::run() }
#[cfg(not(feature = "pipeline"))]
fn main() { eprintln!("Build with --features pipeline"); std::process::exit(2); }
