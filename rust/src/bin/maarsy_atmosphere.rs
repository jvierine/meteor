//! Evaluate rmsis 2.1 and validate a retained profile, using native I/O.
use anyhow::{ensure, Result};
use clap::Parser;
use maarsy_native::study::{atmosphere::Atmosphere, io};
use std::path::PathBuf;
#[derive(Parser)]
struct Args {
    #[arg(long)]
    library: PathBuf,
    #[arg(long)]
    parameters: PathBuf,
    #[arg(long)]
    weather: PathBuf,
    #[arg(long)]
    event: PathBuf,
    #[arg(long)]
    output: PathBuf,
    #[arg(long)]
    compare_daily: bool,
    #[arg(long)]
    reference_coordinates: bool,
}
fn main() -> Result<()> {
    let args = Args::parse();
    let h = hdf5::File::open(&args.event)?;
    let ds = h.dataset("t0")?;
    let epoch = if ds.shape().is_empty() {
        ds.read_scalar::<f64>()?
    } else {
        ds.read_raw::<f64>()?[0]
    };
    let atmosphere = Atmosphere::load(
        &args.library,
        &args.parameters,
        &args.weather,
        !args.reference_coordinates,
    )?;
    let (height, density, drivers) = atmosphere.profile(epoch)?;
    let out = hdf5::File::create(&args.output)?;
    io::data(&out, "height_m", &height, &[height.len()])?;
    io::data(&out, "density_kg_m3", &density, &[density.len()])?;
    io::data(&out, "f107_f107a_ap", &drivers, &[3])?;
    io::scalar(&out, "epoch_unix_s", &epoch)?;
    io::text_attr(
        &out,
        "model",
        "jvierine/rmsis MSIS 2.1 native backend; Rust weather and HDF5 I/O; no Python runtime",
    )?;
    if args.compare_daily {
        let expected = h
            .dataset("native_drag_before/0/atmosphere_density_kg_m3")?
            .read_raw::<f64>()?;
        ensure!(expected.len() == density.len(), "profile length mismatch");
        let relative = expected
            .iter()
            .zip(&density)
            .map(|(a, b)| (b - a).abs() / a.abs())
            .fold(0f64, f64::max);
        io::attr(&out, "maximum_reference_relative_error", &relative)?;
        ensure!(relative < 5e-5, "MSIS 2.1 reference discrepancy {relative}");
        println!("MSIS 2.1 native/reference maximum relative density difference: {relative}");
    }
    out.flush()?;
    println!(
        "Native rmsis profile: {} heights, drivers={drivers:?}, output={}",
        density.len(),
        args.output.display()
    );
    Ok(())
}
