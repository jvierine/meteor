//! Frozen-sample WMPL uncertainty checks; no fitted diurnal model.
use anyhow::{Result, ensure};
use rustplotlib::*;
use std::{collections::HashSet, path::Path};
fn raw(h: &hdf5::File, key: &str) -> Result<Vec<f64>> {
    Ok(h.dataset(key)?.read_raw::<f64>()?)
}
fn names(h: &hdf5::File, key: &str) -> Result<Vec<String>> {
    Ok(h.dataset(key)?
        .read_raw::<hdf5::types::VarLenUnicode>()?
        .iter()
        .map(ToString::to_string)
        .collect())
}
fn quantile(mut x: Vec<f64>, p: f64) -> f64 {
    x.retain(|v| v.is_finite());
    if x.is_empty() {
        return f64::NAN;
    }
    x.sort_by(f64::total_cmp);
    let at = p * (x.len() - 1) as f64;
    let lo = at.floor() as usize;
    x[lo] + (x[at.ceil() as usize] - x[lo]) * (at - lo as f64)
}
fn reference(t: &[f64], solar: f64) -> [f64; 2] {
    let n = t.len() / 5;
    let j = (0..n)
        .take_while(|i| t[5 * i] <= solar)
        .last()
        .unwrap_or(0)
        .min(n - 2);
    let w = ((solar - t[5 * j]) / (t[5 * (j + 1)] - t[5 * j])).clamp(0., 1.);
    std::array::from_fn(|k| t[5 * j + 1 + k] + w * (t[5 * (j + 1) + 1 + k] - t[5 * j + 1 + k]))
}
fn lon(v: f64) -> f64 {
    (v + 180.).rem_euclid(360.) - 180.
}
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    ensure!(
        args.len() == 5,
        "wmpl_month MONTH.h5 FROZEN_MEMBERS.h5 GMN_REFERENCE.h5 OUTPUT"
    );
    let h = hdf5::File::open(&args[1])?;
    let members = hdf5::File::open(&args[2])?;
    let member_names: HashSet<_> = names(&members, "event_name")?.into_iter().collect();
    let table = raw(
        &hdf5::File::open(&args[3])?,
        "solar_longitude_sce_longitude_beta_vg_dispersion",
    )?;
    let allnames = names(&h, "wmpl_event_name")?;
    let all = raw(&h, "wmpl_parameters")?;
    let epochs = raw(&h, "wmpl_detect_t0")?;
    let errors = raw(&h, "wmpl_parameter_sigma")?;
    let radii = raw(&h, "wmpl_radiant_radius_68_95_deg")?;
    let flags = h.dataset("wmpl_uncertainty_flags")?.read_raw::<u32>()?;
    let selected: Vec<_> = (0..allnames.len())
        .filter(|i| member_names.contains(&allnames[*i]) && all[16 * i + 6].is_finite())
        .collect();
    ensure!(
        selected.len() == member_names.len(),
        "frozen sample incomplete: {}/{}",
        selected.len(),
        member_names.len()
    );
    let n = selected.len();
    let center = reference(&table, 262.);
    let mut rows = Vec::<[f64; 11]>::new();
    for &i in &selected {
        let r = &all[16 * i..16 * i + 16];
        let reference = reference(&table, r[11]);
        let lmst = (epochs[i] / 3600. + 16.04139069818655 / 15.).rem_euclid(24.);
        rows.push([
            (epochs[i] - 1669852800.) / 86400. + 1.,
            lmst,
            lon(r[7]),
            r[8],
            lon(r[7] - reference[0] + center[0]),
            r[8] - reference[1] + center[1],
            r[15],
            radii[2 * i],
            errors[16 * i + 8],
            errors[16 * i + 6] / 1000.,
            flags[i] as f64,
        ]);
    }
    let pass = |r: &[f64; 11], k: usize| -> bool {
        match k {
            0 => true,
            1 => r[10] == 0.,
            2 => r[10] == 0. && r[7] < 0.5,
            _ => r[10] == 0. && r[7] < 0.25,
        }
    };
    let colors = ["#666666", "#0072B2", "#D55E00", "#AA4499"];
    let labels = [
        r"$\mathrm{All}$",
        r"$\mathrm{Quality\ flags}=0$",
        r"$r_{68}<0.5^\circ$",
        r"$r_{68}<0.25^\circ$",
    ];
    let mut count = vec![0u64; 4 * 24];
    let mut medians = vec![f64::NAN; 4 * 24 * 3];
    let mut selected_counts = vec![0u64; 4];
    for k in 0..4 {
        selected_counts[k] = rows.iter().filter(|r| pass(r, k)).count() as u64;
        for hour in 0..24 {
            let data: Vec<_> = rows
                .iter()
                .filter(|r| pass(r, k) && r[1].floor() as usize == hour)
                .collect();
            count[k * 24 + hour] = data.len() as u64;
            for axis in 0..3 {
                if data.len() >= 5 {
                    medians[(k * 24 + hour) * 3 + axis] =
                        quantile(data.iter().map(|r| r[4 + axis]).collect(), 0.5);
                }
            }
        }
    }
    let dest = Path::new(&args[4]);
    std::fs::create_dir_all(dest)?;
    let mut figure = ArticleLayout::new(179.324, 11.)?.figure(1., 208.)?;
    for axis in 0..2 {
        let band = if axis == 0 {
            [-145., -135.]
        } else {
            [18., 22.]
        };
        let mut a = Axes::new(
            [5., 17.],
            if axis == 0 {
                [-169., -134.]
            } else {
                [-4., 26.]
            },
            r"$\mathrm{UTC\ day\ in\ December\ 2022}$",
            if axis == 0 {
                r"$\lambda-\lambda_\odot\;[{}^\circ]$"
            } else {
                r"$\beta\;[{}^\circ]$"
            },
        );
        a.xticks = vec![5., 8., 11., 14., 17.];
        a.secondary_y = Some(SecondaryAxis::new(
            r"$\mathrm{Elevation}\;[{}^\circ]$",
            vec![0., 45., 90.],
            |e| band[0] + e / 90. * (band[1] - band[0]),
        )?);
        let mut p = Panel::new(Rect::new(17. + 94. * axis as f64, 20., 48., 43.), a);
        for k in 0..2 {
            let points: Vec<_> = rows
                .iter()
                .filter(|r| if k == 0 { true } else { pass(r, 2) })
                .map(|r| [r[0], r[2 + axis]])
                .collect();
            p.markers(
                &mut figure,
                &points,
                &MarkerStyle {
                    shape: MarkerShape::Circle,
                    size_pt: if k == 0 { 1.8 } else { 2.1 },
                    color: if k == 0 {
                        [0.7, 0.7, 0.7]
                    } else {
                        [0., 0.447, 0.698]
                    },
                },
            )?;
        }
        let elevation: Vec<_> = (0..(12 * 24))
            .filter_map(|hour| {
                let data: Vec<_> = rows
                    .iter()
                    .filter(|r| ((r[0] - 5.) * 24.).floor() as usize == hour)
                    .map(|r| r[6])
                    .collect();
                if data.is_empty() {
                    None
                } else {
                    Some([
                        5. + (hour as f64 + 0.5) / 24.,
                        band[0] + quantile(data, 0.5) / 90. * (band[1] - band[0]),
                    ])
                }
            })
            .collect();
        p.push(Layer::Line(Line::new(elevation, "#228833")));
        if axis == 1 {
            let mut legend = Legend::new(vec![LegendEntry::line(
                r"$\mathrm{Elevation\ (right)}$",
                "#228833",
            )]);
            legend.position = LegendPosition::OutsideAboveCenter;
            p.legend = Some(legend);
        }
        figure.panels.push(p);
    }
    for axis in 0..2 {
        let values: Vec<_> = (0..4)
            .flat_map(|k| (0..24).map(move |hour| (k, hour)))
            .map(|(k, hour)| medians[(k * 24 + hour) * 3 + axis])
            .filter(|v| v.is_finite())
            .collect();
        let lo = values.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let pad = ((hi - lo) * 0.15).max(0.15);
        let mut a = Axes::new(
            [0., 24.],
            [lo - pad, hi + pad],
            "",
            if axis == 0 {
                r"$\lambda-\lambda_\odot\;[{}^\circ]$"
            } else {
                r"$\beta\;[{}^\circ]$"
            },
        );
        a.xticks = vec![0., 6., 12., 18., 24.];
        let mut p = Panel::new(Rect::new(17. + 91. * axis as f64, 99., 65., 38.), a);
        for k in 0..4 {
            let points: Vec<_> = (0..24)
                .map(|hour| [hour as f64 + 0.5, medians[(k * 24 + hour) * 3 + axis]])
                .collect();
            let mut l = Line::new(points, colors[k]);
            l.width_pt = 1.1;
            p.push(Layer::Line(l));
        }
        if axis == 0 {
            let mut legend = Legend::new(
                (0..4)
                    .map(|k| LegendEntry::line(labels[k], colors[k]))
                    .collect(),
            );
            legend.position = LegendPosition::OutsideAboveCenter;
            legend.columns = 2;
            p.legend = Some(legend);
        }
        figure.panels.push(p);
    }
    for axis in 0..2 {
        let max_count = count.iter().max().copied().unwrap_or(1) as f64;
        let mut a = Axes::new(
            [0., 24.],
            if axis == 0 {
                [0., max_count * 1.1]
            } else {
                [0., 90.]
            },
            r"$\mathrm{Local\ mean\ solar\ time}\;[\mathrm{h}]$",
            if axis == 0 {
                r"$\mathrm{Meteors\ per\ hour}$"
            } else {
                r"$\mathrm{Radiant\ elevation}\;[{}^\circ]$"
            },
        );
        a.xticks = vec![0., 6., 12., 18., 24.];
        let mut p = Panel::new(Rect::new(17. + 91. * axis as f64, 164., 65., 28.), a);
        for k in 0..4 {
            let points: Vec<_> = (0..24)
                .map(|hour| {
                    [
                        hour as f64 + 0.5,
                        if axis == 0 {
                            count[k * 24 + hour] as f64
                        } else {
                            medians[(k * 24 + hour) * 3 + 2]
                        },
                    ]
                })
                .collect();
            p.push(Layer::Line(Line::new(points, colors[k])));
        }
        figure.panels.push(p);
    }
    figure.save_for_article(
        dest.join("wmpl_uncertainty_diurnal.pdf"),
        "figures/wmpl_uncertainty_diurnal.pdf",
    )?;
    let mut figure = ArticleLayout::new(179.324, 11.)?.figure(1., 76.)?;
    for axis in 0..2 {
        let positive: Vec<_> = rows
            .iter()
            .map(|r| r[8 + axis])
            .filter(|v| v.is_finite() && *v > 0.)
            .collect();
        let lower = 10_f64.powf(quantile(positive.clone(), 0.).log10().floor());
        let upper = 10_f64.powf(quantile(positive, 1.).log10().ceil());
        let mut a = Axes::new(
            [0., 90.],
            [lower, upper.max(lower * 10.)],
            r"$\mathrm{Radiant\ elevation}\;[{}^\circ]$",
            if axis == 0 {
                r"$\sigma_\beta\;[{}^\circ]$"
            } else {
                r"$\sigma_{V_g}\;[\mathrm{km\,s^{-1}}]$"
            },
        );
        a.set_yscale(AxisScale::Log10)?;
        a.xticks = vec![0., 30., 60., 90.];
        let mut p = Panel::new(Rect::new(19. + 90. * axis as f64, 9., 61., 48.), a);
        for k in 0..2 {
            let pts: Vec<_> = rows
                .iter()
                .filter(|r| (r[10] == 0.) == (k == 1))
                .map(|r| [r[6], r[8 + axis]])
                .collect();
            p.markers(
                &mut figure,
                &pts,
                &MarkerStyle {
                    shape: MarkerShape::Circle,
                    size_pt: 1.8,
                    color: if k == 0 {
                        [0.7, 0.7, 0.7]
                    } else {
                        [0., 0.447, 0.698]
                    },
                },
            )?;
        }
        figure.panels.push(p);
    }
    figure.save_for_article(
        dest.join("wmpl_parameter_uncertainty.pdf"),
        "figures/wmpl_parameter_uncertainty.pdf",
    )?;
    let out = hdf5::File::create(dest.join("wmpl_uncertainty_summary.h5"))?;
    out.new_dataset::<f64>()
        .shape([n, 11])
        .create("selected_rows")?
        .write_raw(&rows.concat())?;
    out.new_dataset_builder()
        .with_data(&selected_counts)
        .create("sample_counts")?;
    out.new_dataset::<u64>()
        .shape([4, 24])
        .create("hour_counts")?
        .write_raw(&count)?;
    out.new_dataset::<f64>()
        .shape([4, 24, 3])
        .create("hour_median_longitude_beta_elevation")?
        .write_raw(&medians)?;
    out.new_attr_builder().with_data("Frozen original-phase 980-event membership; all dates including December 12. Radiant hourly medians subtract the external GMN solar-longitude drift then restore its value at 262 degrees. No harmonic/trend fit. Quality flags are conditional bootstrap diagnostics, not alias rejection. Counts and elevation must be checked before comparing diurnal spans.").create("analysis_definition")?;
    let common: Vec<_> = (0..24)
        .filter(|hour| (0..4).all(|k| count[k * 24 + hour] >= 5))
        .collect();
    let mut spans = Vec::new();
    for k in 0..4 {
        for axis in 0..2 {
            let v: Vec<_> = common
                .iter()
                .map(|hour| medians[(k * 24 + hour) * 3 + axis])
                .collect();
            spans.push(if v.len() >= 2 {
                v.iter().copied().fold(f64::NEG_INFINITY, f64::max)
                    - v.iter().copied().fold(f64::INFINITY, f64::min)
            } else {
                f64::NAN
            });
        }
    }
    out.new_dataset::<f64>()
        .shape([4, 2])
        .create("common_hour_spans_longitude_beta_deg")?
        .write_raw(&spans)?;
    out.new_dataset_builder()
        .with_data(&common.iter().map(|i| *i as u64).collect::<Vec<_>>())
        .create("common_hours")?;
    println!(
        "Frozen sample {n}; counts {:?}; common populated hours {}; spans {:?}; median sigma_beta {:0.6} deg, sigma_Vg {:0.6} km/s",
        selected_counts,
        common.len(),
        spans,
        quantile(rows.iter().map(|r| r[8]).collect(), 0.5),
        quantile(rows.iter().map(|r| r[9]).collect(), 0.5)
    );
    Ok(())
}
