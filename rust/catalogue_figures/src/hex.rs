//! Independent short-baseline audit. Native article size; no visible provenance.
use anyhow::Result;
use rustplotlib::*;
use serde_json::Value;
use std::path::Path;
const BLUE: [f64; 3] = [0., 0.447, 0.698];
const ORANGE: [f64; 3] = [0.835, 0.369, 0.];
fn data(h: &hdf5::File, name: &str) -> Result<Vec<f64>> {
    Ok(h.dataset(name)?.read_raw::<f64>()?)
}
fn bounds(v: &[f64]) -> [f64; 2] {
    let lo = v.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let pad = ((hi - lo) * 0.15).max(0.05);
    [lo - pad, hi + pad]
}
fn dots(p: &mut Panel, f: &mut Figure, v: &[[f64; 2]], color: [f64; 3], size: f64) -> Result<()> {
    p.markers(
        f,
        v,
        &MarkerStyle {
            shape: MarkerShape::Circle,
            size_pt: size,
            color,
        },
    )?;
    Ok(())
}
pub fn render(spec: &Value, root: &Path, dest: &Path) -> Result<()> {
    let rows = spec["rows"].as_array().unwrap();
    let full = hdf5::File::open(
        root.parent()
            .unwrap()
            .join("dec05_16_full/radiant_history.h5"),
    )?;
    let radiant = data(&full, "calibrated_gcrs/radiant")?;
    let table = hdf5::File::open(root.join("gmn_reference.h5"))?;
    let reference = data(&table, "solar_longitude_sce_longitude_beta_vg_dispersion")?;
    let mut f = ArticleLayout::new(179.324, 11.)?.figure(1., 109.)?;
    for axis in 0..2 {
        let mut a = Axes::new(
            [5., 17.],
            if axis == 0 { [-190., -130.] } else { [0., 30.] },
            r"$\mathrm{UTC\ day\ in\ December\ 2022}$",
            if axis == 0 {
                r"$\lambda-\lambda_\odot\;[{}^\circ]$"
            } else {
                r"$\beta\;[{}^\circ]$"
            },
        );
        a.xticks = vec![5., 8., 11., 14., 17.];
        let mut p = Panel::new(Rect::new(20. + 88. * axis as f64, 24., 59., 59.), a);
        for group in 0..3 {
            let points: Vec<_> = rows
                .iter()
                .zip(radiant.chunks_exact(6))
                .filter(|(row, r)| {
                    if group == 2 {
                        r[4] >= 16.
                    } else {
                        (row[6].as_f64().unwrap() > 0.) == (group == 1)
                    }
                })
                .map(|(row, r)| {
                    [
                        (row[0].as_f64().unwrap() - 1669852800.) / 86400. + 1.,
                        if axis == 0 {
                            r[3] - 360. * ((r[3] + 150.) / 360.).round()
                        } else {
                            r[4]
                        },
                    ]
                })
                .collect();
            dots(
                &mut p,
                &mut f,
                &points,
                if group == 0 {
                    [0.75; 3]
                } else if group == 1 {
                    BLUE
                } else {
                    ORANGE
                },
                if group == 2 { 2.4 } else { 1.7 },
            )?;
        }
        let expected: Vec<_> = rows
            .iter()
            .zip(radiant.chunks_exact(6))
            .map(|(row, r)| {
                let n = reference.len() / 5;
                let j = (0..n)
                    .take_while(|i| reference[5 * i] <= r[5])
                    .last()
                    .unwrap_or(0)
                    .min(n - 2);
                let w = ((r[5] - reference[5 * j]) / (reference[5 * (j + 1)] - reference[5 * j]))
                    .clamp(0., 1.);
                let v = reference[5 * j + 1 + axis]
                    + w * (reference[5 * (j + 1) + 1 + axis] - reference[5 * j + 1 + axis]);
                [
                    (row[0].as_f64().unwrap() - 1669852800.) / 86400. + 1.,
                    if axis == 0 { v - 360. } else { v },
                ]
            })
            .collect();
        let mut l = Line::new(expected, "#111111");
        l.width_pt = 1.4;
        p.push(Layer::Line(l));
        if axis == 0 {
            let mut legend = Legend::new(vec![LegendEntry::line(
                r"$\mathrm{GMN\ moving\ reference}$",
                "#111111",
            )]);
            legend.position = LegendPosition::OutsideAboveCenter;
            p.legend = Some(legend);
        }
        f.panels.push(p);
    }
    f.save_for_article(
        dest.join("moving_radiant_selection.pdf"),
        "figures/moving_radiant_selection.pdf",
    )?;
    let mut f = ArticleLayout::new(179.324, 11.)?.figure(1., 100.)?;
    for col in 0..2 {
        let mut a = Axes::new(
            [0., 30.],
            if col == 0 { [0., 18.] } else { [0., 15.] },
            r"$\beta\;[{}^\circ]$",
            if col == 0 {
                r"$\mathrm{Hex/anemone\ separation}\;[{}^\circ]$"
            } else {
                r"$\mathrm{Anemone\ zenith\ angle}\;[{}^\circ]$"
            },
        );
        a.xticks = vec![0., 10., 20., 30.];
        let mut p = Panel::new(Rect::new(20. + 88. * col as f64, 12., 59., 62.), a);
        for high in [false, true] {
            let points: Vec<_> = rows
                .iter()
                .filter(|r| (r[1].as_f64().unwrap() >= 16.) == high)
                .map(|r| {
                    [
                        r[1].as_f64().unwrap(),
                        r[if col == 0 { 8 } else { 7 }].as_f64().unwrap(),
                    ]
                })
                .collect();
            dots(
                &mut p,
                &mut f,
                &points,
                if high { ORANGE } else { BLUE },
                2.4,
            )?;
        }
        f.panels.push(p);
    }
    f.save_for_article(dest.join("hex_cohort.pdf"), "figures/hex_cohort.pdf")?;
    for c in spec["cases"].as_array().unwrap() {
        let name = c["event"].as_str().unwrap();
        let h = hdf5::File::open(root.join("events").join(name))?;
        let t = data(&h, "relative_time_s")?;
        let range = data(&h, "range_m")?;
        let hex = data(&h, "hex_only_unit_east_north")?;
        let ant = data(&h, "anemone_selected_unit_east_north")?;
        let mask = h.dataset("original_fit_mask")?.read_raw::<bool>()?;
        let snr = data(&h, "snr_linear")?;
        let mut selected_snr: Vec<_> = snr
            .iter()
            .zip(&mask)
            .filter_map(|(s, m)| m.then_some(*s))
            .collect();
        selected_snr.sort_by(f64::total_cmp);
        let strong_cut = selected_snr[3 * selected_snr.len() / 4];
        let anchor = h.dataset("anchor_index")?.read_scalar::<u64>()? as usize;
        let positions: Vec<Vec<[f64; 2]>> = [&hex, &ant]
            .iter()
            .map(|u| {
                u.chunks_exact(2)
                    .enumerate()
                    .map(|(i, p)| [p[0] * range[i] / 1000., p[1] * range[i] / 1000.])
                    .collect()
            })
            .collect();
        let n = t.len();
        let selected: Vec<usize> = (0..n).filter(|i| mask[*i]).collect();
        let bx = bounds(
            &positions
                .iter()
                .flat_map(|v| selected.iter().map(|i| v[*i][0]))
                .collect::<Vec<_>>(),
        );
        let by = bounds(
            &positions
                .iter()
                .flat_map(|v| selected.iter().map(|i| v[*i][1]))
                .collect::<Vec<_>>(),
        );
        let width = (bx[1] - bx[0]).max(by[1] - by[0]);
        let xy = [
            [(bx[0] + bx[1] - width) / 2., (bx[0] + bx[1] + width) / 2.],
            [(by[0] + by[1] - width) / 2., (by[0] + by[1] + width) / 2.],
        ];
        let mut f = ArticleLayout::new(179.324, 11.)?.figure(1., 199.)?;
        // Scientific identification uses UTC from event naming; source paths stay in code.
        f.labels.push(Label::new(
            format!(
                r"$\mathrm{{December\ {}\;{}\!:\!{}\!:\!{}\ UTC}}\qquad\beta={:.2}^\circ$",
                &name[6..8],
                &name[9..11],
                &name[11..13],
                &name[13..15],
                c["beta_deg"].as_f64().unwrap()
            ),
            89.,
            6.,
        ));
        for col in 0..2 {
            let a = Axes::new(
                xy[0],
                xy[1],
                r"$\mathrm{East}\;[\mathrm{km}]$",
                r"$\mathrm{North}\;[\mathrm{km}]$",
            );
            let mut p = Panel::new(Rect::new(21. + 89. * col as f64, 28., 58., 58.), a);
            dots(
                &mut p,
                &mut f,
                &selected
                    .iter()
                    .map(|i| positions[col][*i])
                    .collect::<Vec<_>>(),
                if col == 0 {
                    [0.6, 0.77, 0.88]
                } else {
                    [0.95, 0.75, 0.6]
                },
                1.8,
            )?;
            dots(
                &mut p,
                &mut f,
                &selected
                    .iter()
                    .filter(|i| snr[**i] >= strong_cut)
                    .map(|i| positions[col][*i])
                    .collect::<Vec<_>>(),
                if col == 0 { BLUE } else { ORANGE },
                3.,
            )?;
            p.markers(
                &mut f,
                &[positions[col][anchor]],
                &MarkerStyle {
                    shape: MarkerShape::Diamond,
                    size_pt: 5.,
                    color: [0.; 3],
                },
            )?;
            f.panels.push(p);
            f.labels.push(Label::new(
                if col == 0 {
                    r"$\mathrm{Hexagon\ only}$"
                } else {
                    r"$\mathrm{Anemone\ selected}$"
                },
                50. + 89. * col as f64,
                19.,
            ));
        }
        for axis in 0..2 {
            let mut a = Axes::new(
                bounds(&t),
                if axis == 0 { bx } else { by },
                r"$\mathrm{Time\ from}\ t_0\;[\mathrm{s}]$",
                if axis == 0 {
                    r"$\mathrm{East}\;[\mathrm{km}]$"
                } else {
                    r"$\mathrm{North}\;[\mathrm{km}]$"
                },
            );
            if t[n - 1] - t[0] < 1. {
                a.xticks = vec![t[0], (t[0] + t[n - 1]) / 2., t[n - 1]];
            }
            let mut p = Panel::new(Rect::new(21. + 89. * axis as f64, 121., 58., 51.), a);
            for k in 0..2 {
                dots(
                    &mut p,
                    &mut f,
                    &selected
                        .iter()
                        .map(|i| [t[*i], positions[k][*i][axis]])
                        .collect::<Vec<_>>(),
                    if k == 0 {
                        [0.6, 0.77, 0.88]
                    } else {
                        [0.95, 0.75, 0.6]
                    },
                    1.8,
                )?;
                dots(
                    &mut p,
                    &mut f,
                    &selected
                        .iter()
                        .filter(|i| snr[**i] >= strong_cut)
                        .map(|i| [t[*i], positions[k][*i][axis]])
                        .collect::<Vec<_>>(),
                    if k == 0 { BLUE } else { ORANGE },
                    3.,
                )?;
            }
            if axis == 0 {
                let mut legend = Legend::new(vec![
                    LegendEntry::line(r"$\mathrm{Hex}$", "#0072b2"),
                    LegendEntry::line(r"$\mathrm{Anemone}$", "#d55e00"),
                ]);
                legend.position = LegendPosition::OutsideAboveCenter;
                p.legend = Some(legend);
            }
            f.panels.push(p);
        }
        let stem = format!("hex_positions_{}", name.trim_end_matches(".h5"));
        f.save_for_article(
            dest.join(format!("{stem}.pdf")),
            &format!("figures/{stem}.pdf"),
        )?;
        // The phase surfaces expose the full short-baseline alias family.
        let side = h.dataset("map_hex_coherence")?.shape()[0];
        let extent = h
            .dataset("map_direction_cosine_extent")?
            .read_scalar::<f64>()?
            * range[anchor]
            / 1000.;
        let edges: Vec<_> = (0..=side)
            .map(|i| -extent + (i as f64 - 0.5) * 2. * extent / (side - 1) as f64)
            .collect();
        let mut f = ArticleLayout::new(179.324, 11.)?.figure(1., 119.)?;
        let scale = f.scale(Scale::new(
            [-1., 1.],
            Normalization::Linear,
            ColorMap::diverging(),
        )?);
        for col in 0..2 {
            let mut a = Axes::new(
                [-extent, extent],
                [-extent, extent],
                r"$\mathrm{East}\;[\mathrm{km}]$",
                r"$\mathrm{North}\;[\mathrm{km}]$",
            );
            a.xticks = vec![-40., 0., 40.];
            a.yticks = vec![-40., 0., 40.];
            let mut p = Panel::new(Rect::new(21. + 89. * col as f64, 20., 58., 58.), a);
            p.push(Layer::Pcolormesh(Field::new(
                edges.clone(),
                edges.clone(),
                data(
                    &h,
                    if col == 0 {
                        "map_hex_coherence"
                    } else {
                        "map_anemone_coherence"
                    },
                )?,
                scale,
            )?));
            for k in 0..2 {
                p.markers(
                    &mut f,
                    &[positions[k][anchor]],
                    &MarkerStyle {
                        shape: if k == 0 {
                            MarkerShape::Circle
                        } else {
                            MarkerShape::Triangle
                        },
                        size_pt: 6.,
                        color: if k == 0 { [0.; 3] } else { [1.; 3] },
                    },
                )?;
            }
            f.labels.push(Label::new(
                if col == 0 {
                    r"$\mathrm{Hexagon\ phases}$"
                } else {
                    r"$\mathrm{Anemone\ phases}$"
                },
                50. + 89. * col as f64,
                9.,
            ));
            f.panels.push(p);
        }
        let mut cb = Colorbar::new(
            Rect::new(21., 98., 147., 2.5),
            scale,
            r"$\mathrm{Mean}\ \cos(\mathrm{phase\ residual})$",
            vec![-1., 0., 1.],
        );
        cb.horizontal = true;
        f.colorbars.push(cb);
        let stem = format!("hex_aliases_{}", name.trim_end_matches(".h5"));
        f.save_for_article(
            dest.join(format!("{stem}.pdf")),
            &format!("figures/{stem}.pdf"),
        )?;
        println!(
            "{} beta {:.2} median separation {:.3} deg",
            name,
            c["beta_deg"].as_f64().unwrap(),
            c["median_hex_anemone_separation_deg"].as_f64().unwrap()
        );
    }
    Ok(())
}
