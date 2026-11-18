//! rmsis 2.1 native backend and explicit solar/geomagnetic drivers, read in Rust.
use anyhow::{ensure, Context, Result};
use chrono::{DateTime, Datelike, Duration, NaiveDate, Timelike, Utc};
use rmsis::msis21::{Input, Model};
use std::{collections::BTreeMap, path::Path};

struct Day {
    f107: f64,
    average: f64,
    ap: f64,
}
pub struct Atmosphere {
    model: Model,
    drivers: BTreeMap<NaiveDate, Day>,
    pub site: bool,
}
impl Atmosphere {
    pub fn load(library: &Path, parameters: &Path, weather: &Path, site: bool) -> Result<Self> {
        let model = unsafe { Model::load(library, parameters) }.map_err(|e| anyhow::anyhow!(e))?;
        let mut drivers = BTreeMap::new();
        let mut reader = csv::Reader::from_path(weather)?;
        for record in reader.records() {
            let record = record?;
            if record.iter().any(|v| v == "PRM") {
                continue;
            }
            let parse = || -> Result<(NaiveDate, Day)> {
                let date = NaiveDate::parse_from_str(&record[0], "%Y-%m-%d")?;
                let mut f107: f64 = record[24].parse()?;
                let average: f64 = record[27].parse()?;
                if !(0. < f107 && f107 <= 400.) {
                    f107 = average;
                }
                Ok((
                    date,
                    Day {
                        f107,
                        average,
                        ap: record[20].parse()?,
                    },
                ))
            };
            if let Ok((date, day)) = parse() {
                drivers.insert(date, day);
            }
        }
        ensure!(!drivers.is_empty(), "empty space-weather input");
        Ok(Self {
            model,
            drivers,
            site,
        })
    }
    pub fn profile(&self, epoch: f64) -> Result<(Vec<f64>, Vec<f64>, [f64; 3])> {
        let seconds = epoch.floor() as i64;
        let ns = ((epoch - seconds as f64) * 1e9)
            .round()
            .clamp(0., 999999999.) as u32;
        let time: DateTime<Utc> =
            DateTime::from_timestamp(seconds, ns).context("invalid event epoch")?;
        let date = time.date_naive();
        let day = self
            .drivers
            .get(&date)
            .context("space-weather day missing")?;
        let previous = self
            .drivers
            .get(&(date - Duration::days(1)))
            .context("previous-day F10.7 missing")?;
        let (latitude, longitude) = if self.site {
            (69.29836217360676, 16.04139069818655)
        } else {
            (16.04139069818655, 69.29836217360676)
        };
        let mut heights = Vec::with_capacity(200);
        let mut densities = Vec::with_capacity(200);
        for i in 0..200 {
            let altitude = 10. + 190. * i as f64 / 199.;
            let input = Input {
                day_of_year: time.ordinal() as f64,
                seconds_of_day: time.num_seconds_from_midnight() as f64 + ns as f64 / 1e9,
                altitude_km: altitude,
                latitude_deg: latitude,
                longitude_deg: longitude,
                f107_average: day.average,
                f107: previous.f107,
                ap: [day.ap; 7],
                storm_time: false,
            };
            let result = self
                .model
                .evaluate(&input)
                .map_err(|e| anyhow::anyhow!(e))?;
            let rho = result.densities[0].context("MSIS mass density absent")?;
            ensure!(
                rho.is_finite() && rho > 0.,
                "nonpositive atmospheric density"
            );
            heights.push(1000. * altitude);
            densities.push(rho);
        }
        Ok((heights, densities, [previous.f107, day.average, day.ap]))
    }
}
