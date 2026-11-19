//! Small scientific plot sidecar, preserving an exact frozen event list.
#[cfg(feature = "pipeline")]
mod app {
    use anyhow::{ensure, Result};
    use clap::Parser;
    use maarsy_native::study::io;
    use std::{collections::HashSet, path::PathBuf};
    #[derive(Parser)]
    struct Args {
        #[arg(long)]
        catalogue: PathBuf,
        #[arg(long)]
        members: PathBuf,
        #[arg(long)]
        output: PathBuf,
    }
    pub fn run() -> Result<()> {
        let a = Args::parse();
        let source = hdf5::File::open(&a.catalogue)?;
        let members = hdf5::File::open(&a.members)?;
        let names = io::strings(&source.dataset("wmpl_event_name")?)?;
        let required: HashSet<_> = io::strings(&members.dataset("event_name")?)?
            .into_iter()
            .collect();
        let indices: Vec<_> = names
            .iter()
            .enumerate()
            .filter_map(|(i, n)| required.contains(n).then_some(i))
            .collect();
        ensure!(
            indices.len() == required.len(),
            "frozen membership incomplete"
        );
        let temp = a.output.with_extension("partial.h5");
        let out = hdf5::File::create(&temp)?;
        let selected_names: Vec<_> = indices.iter().map(|i| names[*i].clone()).collect();
        io::text_data(&out, "wmpl_event_name", &selected_names)?;
        for (key, tail) in [
            ("wmpl_parameters", vec![16]),
            ("wmpl_parameter_sigma", vec![16]),
            ("wmpl_radiant_radius_68_95_deg", vec![2]),
            ("wmpl_detect_t0", vec![]),
            ("wmpl_effective_time_blocks", vec![]),
        ] {
            let data = source.dataset(key)?.read_raw::<f64>()?;
            let width = tail.iter().product::<usize>();
            let values: Vec<_> = indices
                .iter()
                .flat_map(|i| data[i * width..(i + 1) * width].iter().copied())
                .collect();
            let mut shape = vec![indices.len()];
            shape.extend(tail);
            io::data(&out, key, &values, &shape)?;
        }
        for key in ["wmpl_draws_valid", "wmpl_bootstrap_draws"] {
            let v = source.dataset(key)?.read_raw::<u64>()?;
            io::data(
                &out,
                key,
                &indices.iter().map(|i| v[*i]).collect::<Vec<_>>(),
                &[indices.len()],
            )?;
        }
        let flags = source
            .dataset("wmpl_uncertainty_flags")?
            .read_raw::<u32>()?;
        io::data(
            &out,
            "wmpl_uncertainty_flags",
            &indices.iter().map(|i| flags[*i]).collect::<Vec<_>>(),
            &[indices.len()],
        )?;
        io::text_attr(&out,"uncertainty","Conditional block-wild residual bootstrap and native nonlinear refits, converted by unmodified WMPL. Not a validated total uncertainty; fixed calibration/alias branch and source pulse mask.")?;
        out.flush()?;
        drop(out);
        std::fs::rename(temp, &a.output)?;
        println!(
            "{} exact selected rows: {}",
            indices.len(),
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
