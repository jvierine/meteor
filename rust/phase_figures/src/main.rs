//! Publication-sized figures for the phase calibration memo. No rendered provenance.
use anyhow::{ensure, Result};
use rustplotlib::*;
use serde_json::Value;
use std::{fs,path::Path};

fn values(v:&Value)->Vec<f64>{v.as_array().unwrap().iter().map(|x|x.as_f64().unwrap()).collect()}
fn calibration_display_extent(input:&Value)->Result<f64>{
    let data_limit=input["extent_deg"].as_f64().unwrap_or(6.1);
    let limit=input["display_extent_deg"].as_f64().unwrap_or(data_limit.min(7.));
    ensure!(limit.is_finite()&&limit>0.&&limit<=data_limit,"display extent must lie inside the computed field");
    Ok(limit)
}

struct FullArrayBeam {
    grid: Vec<f64>,
    gain: Vec<f64>,
}
impl FullArrayBeam {
    fn load(path: &Path) -> Result<Self> {
        let mut grid = Vec::new();
        let mut gain = Vec::new();
        for line in fs::read_to_string(path)?.lines() {
            let words: Vec<_> = line.split_whitespace().collect();
            if words.first() == Some(&"Dcosx/Dcosy") {
                grid = words[1..].iter().map(|v| v.parse()).collect::<Result<_, _>>()?;
            } else if !grid.is_empty() && words.len() == grid.len() + 1 {
                for v in &words[1..] {
                    let g: f64 = v.parse()?;
                    gain.push(if g < 1e-3 { 1e-4 } else { g });
                }
            }
        }
        ensure!(grid.len() > 2 && gain.len() == grid.len() * grid.len(), "beam grid dimensions");
        Ok(Self { grid, gain })
    }
    fn sample(&self, east: f64, north: f64) -> f64 {
        let n = self.grid.len();
        let step = self.grid[1] - self.grid[0];
        let e = (east - self.grid[0]) / step;
        let r = (north - self.grid[0]) / step;
        let i = e.floor() as isize;
        let j = r.floor() as isize;
        if i < 0 || j < 0 || i as usize + 1 >= n || j as usize + 1 >= n {
            return 1e-4;
        }
        let de = e - i as f64;
        let dn = r - j as f64;
        // Match maarsy_config.get_beam_pattern_func_full(): RGI points
        // are (east, north), indexing the first and second table axes.
        let k = i as usize * n + j as usize;
        (1. - de) * ((1. - dn) * self.gain[k] + dn * self.gain[k + 1])
            + de * ((1. - dn) * self.gain[k + n] + dn * self.gain[k + n + 1])
    }
    fn contour(&self, limit: f64, scale: usize) -> Result<Contour> {
        let n = (2. * limit / 0.05).ceil() as usize + 1;
        let angle: Vec<_> = (0..n).map(|i| -limit + 2. * limit * i as f64 / (n - 1) as f64).collect();
        let reference = self.sample(0., 0.);
        let gain = angle.iter().flat_map(|north| angle.iter().map(move |east| {
            10. * (self.sample(east.to_radians().sin(), north.to_radians().sin()) / reference).log10()
        })).collect();
        let mut contours = Contour::new(angle.clone(), angle, gain, vec![-20., -10., -3.], scale, false)?;
        contours.width_pt = 0.65;
        Ok(contours)
    }
}

#[cfg(test)]
mod beam_tests {
    use super::*;
    #[test]
    fn central_view_preserves_the_stored_search_extent(){
        let input=serde_json::json!({"extent_deg":10.});
        assert_eq!(calibration_display_extent(&input).unwrap(),7.);
        assert_eq!(input["extent_deg"].as_f64(),Some(10.));
        assert_eq!(calibration_display_extent(&serde_json::json!({"extent_deg":6.1})).unwrap(),6.1);
        assert_eq!(calibration_display_extent(&serde_json::json!({"extent_deg":10.,"display_extent_deg":5.})).unwrap(),5.);
        assert!(calibration_display_extent(&serde_json::json!({"extent_deg":10.,"display_extent_deg":11.})).is_err());
    }
    #[test]
    fn interpolation_matches_configuration_axis_order() {
        let beam = FullArrayBeam { grid: vec![-1., 0., 1.], gain: (1..=9).map(f64::from).collect() };
        assert_eq!(beam.sample(-0.5, 0.5), 4.);
        assert_eq!(beam.sample(0.5, -0.5), 6.);
    }
    #[test]
    fn full_array_has_main_lobe_and_sidelobe_contours() {
        let beam = FullArrayBeam::load(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../cal/maarsy_antenna_00.txt")).unwrap();
        let contours = beam.contour(10., 0).unwrap();
        for level in [-20., -10., -3.] {
            assert!(!contours.segments(level).is_empty(), "missing {level} dB contour");
        }
        let center = contours.values[200 * 401 + 200];
        assert!(center.abs() < 1e-10);
    }
}
fn pointing(input:&Value,dest:&Path)->Result<()>{
    fs::create_dir_all(dest)?;let layout=ArticleLayout::new(179.324,11.)?;let mut f=layout.figure(1.,175.)?;
    let beam = FullArrayBeam::load(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../cal/maarsy_antenna_00.txt"))?;
    let black = f.scale(Scale::new([-20., -3.], Normalization::Linear, ColorMap::new(vec![[0.; 3], [0.; 3]])?)?);
    let summed=input["histogram_quantity"].as_str()==Some("summed_linear_snr");
    let counted=input["histogram_quantity"].as_str()==Some("pulse_count");
    let (bounds,ticks,bar_label)=if summed||counted{
        let v:Vec<_>=["hist_before","hist_after"].iter().flat_map(|k|values(&input[*k])).filter(|v|*v>0.).collect();let lo=v.iter().copied().fold(f64::INFINITY,f64::min).log10().floor() as i32;let hi=v.iter().copied().fold(0.,f64::max).log10().ceil() as i32;
        let mut ticks:Vec<_>=(lo..=hi.max(lo+1)).step_by(2).map(|p|10_f64.powi(p)).collect();let upper=10_f64.powi(hi.max(lo+1));if ticks.last().copied()!=Some(upper){ticks.push(upper);}
        ([10_f64.powi(lo),upper],ticks,if counted{r"$\mathrm{Head\ echo\ pulses\ per\ bin}$"}else{r"$\mathrm{Sum\ of\ linear\ pulse\ SNR}$"})
    }else{([0.00001,0.05],vec![0.00001,0.001,0.05],r"$\mathrm{Fraction\ of\ total\ pulse\ SNR\ per\ bin}$")};
    let scale=f.scale(Scale::new(bounds,Normalization::Log,ColorMap::sequential())?);
    for (i,key) in ["before","after"].iter().enumerate(){
        let limit=calibration_display_extent(input)?;
        let ticks=if limit>=10.{vec![-10.,-5.,0.,5.,10.]}else if limit>=7.{vec![-6.,-3.,0.,3.,6.]}else{vec![-4.,0.,4.]};
        let x=19.+85.*i as f64;let mut axes=Axes::new([-limit,limit],[-limit,limit],r"$\mathrm{East}\;[{}^\circ]$",r"$\mathrm{North}\;[{}^\circ]$");axes.xticks=ticks.clone();axes.yticks=ticks;
        let mut panel=Panel::new(Rect::new(x,28.,61.,61.),axes);let edges=values(&input["edges"]);let mut density=values(&input[format!("hist_{key}")]);for v in &mut density{if *v<=0.{*v=f64::NAN;}}
        panel.push(Layer::Pcolormesh(Field::new(edges.clone(),edges,density,scale)?));
        panel.push(Layer::Contour(beam.contour(limit, black)?));
        let mut cross=Line::new(vec![[-0.5,0.],[0.5,0.],[f64::NAN;2],[0.,-0.5],[0.,0.5]],"#333333");cross.width_pt=0.7;panel.push(Layer::Line(cross));f.panels.push(panel);
        let day=input["day"].as_str().unwrap();let period=input["period_label"].as_str().map(str::to_owned).unwrap_or_else(||format!("{}-{}-{}",&day[..4],&day[4..6],&day[6..]));let title=if i==0{format!(r"$\text{{{period}}}\quad\text{{Original}}$")}else if input["calibration_accepted"].as_bool()==Some(false){r"$\text{Candidate (not accepted)}$".to_string()}else{r"$\text{Recalibrated}$".to_string()};f.labels.push(Label::new(title,x+30.5,4.));
        if let Some(c)=input["main_lobe_coherence_unweighted"][i].as_f64(){f.labels.push(Label::new(format!(r"$\overline{{C}}_{{\mathrm{{core}}}}={c:.6}$"),x+30.5,18.));}
        if let Some(c)=input["main_lobe_coherence"][i].as_f64(){f.labels.push(Label::new(format!(r"$\overline{{C}}_{{\mathrm{{core,SNR}}}}={c:.6}$"),x+30.5,24.));}
        if i==0{if let Some(n)=input["calibration_pulses"].as_u64(){f.labels.push(Label::new(format!(r"$N_{{\mathrm{{core}}}}={n}\quad(-6\,\mathrm{{dB}})$"),x+30.5,11.));}}
        if i==1{let full=input["independent_channel_phases"].as_bool().unwrap_or(false);let c=values(&input[if full{"residual_center_deg"}else{"pointing_correction_deg"}]);let annotation=if full{format!(r"$\text{{Beam center:}}\ E={:+.2}^\circ,\ N={:+.2}^\circ$",c[0],c[1])}else{format!(r"$\Delta E={:+.2}^\circ,\quad\Delta N={:+.2}^\circ$",c[0],c[1])};f.labels.push(Label::new(annotation,x+30.5,11.));}
    }
    let mut cb=Colorbar::new(Rect::new(19.,105.,146.,2.),scale,bar_label,ticks);cb.horizontal=true;f.colorbars.push(cb);
    let phase:Vec<_>=values(&input["phase_deg"]).into_iter().map(f64::to_radians).collect();
    for (column,(channels,labels,title)) in [(vec![1,2,3,4,5,6,7],vec!["A","B","C","D","E","F","M"],"Anemone"),(vec![9,10,15],vec!["B06","C02","B08"],"Hexagon")].iter().enumerate(){
        let raw=channels.iter().map(|c|phase[*c].abs()).fold(0.01,f64::max)*1.2;let step=if raw>0.15{0.05}else{0.02};let limit=(raw/step).ceil()*step;
        let mut axes=Axes::new([0.5,channels.len() as f64+0.5],[-limit,limit],format!(r"$\mathrm{{{title}\ channel}}$"),r"$\Delta\phi\;[\mathrm{rad}]$");axes.xticks=(1..=channels.len()).map(|i|i as f64).collect();axes.xticklabels=Some(labels.iter().map(|s|s.to_string()).collect());axes.yticks=vec![-limit,0.,limit];
        let mut panel=Panel::new(Rect::new(19.+85.*column as f64,124.,61.,33.),axes);let mut zero=Line::new(vec![[0.5,0.],[channels.len() as f64+0.5,0.]],"#999999");zero.width_pt=0.5;panel.push(Layer::Line(zero));
        let points:Vec<_>=channels.iter().enumerate().map(|(i,ch)|[i as f64+1.,phase[*ch]]).collect();for p in &points{let mut stem=Line::new(vec![[p[0],0.],*p],"#171717");stem.width_pt=1.;panel.push(Layer::Line(stem));}
        panel.markers(&mut f,&points,&MarkerStyle{shape:MarkerShape::Circle,size_pt:4.,color:[0.09;3]})?;f.panels.push(panel);
    }
    let filename=format!("calibration_{}.pdf",input["day"].as_str().unwrap());f.save_for_article(dest.join(&filename),&format!("phase_figures/{filename}"))?;Ok(())
}
fn geminid_gcrs(input: &Value, dest: &Path, geometry: Option<&Value>) -> Result<()> {
    let layout = ArticleLayout::new(179.324, 11.)?;
    let mut f = layout.figure(1., 180.)?;
    let days = values(&input["december_utc_day"]);
    let first_day=days.iter().copied().fold(f64::INFINITY,f64::min).floor();
    let last_day=days.iter().copied().fold(f64::NEG_INFINITY,f64::max).ceil();
    let day_step=if last_day-first_day>7.{2}else{1};
    let series:Vec<_>=["original_gcrs","calibrated_gcrs"].iter().filter_map(|case|input["series"].as_array().unwrap().iter().find(|s|s["case"].as_str()==Some(case))).collect();
    ensure!(series.len()==2,"original and recalibrated GCRS series required");
    let names = [r"$\mathrm{Original}$", r"$\mathrm{Recalibrated}$"];
    let shapes = [MarkerShape::Circle, MarkerShape::Triangle];
    for axis in 0..2 {
        for row in 0..2 {
            let mut ys = Vec::new();
            for s in &series {
                if row == 0 { ys.extend(values(&s["axes"][axis]["raw"])); }
                else { for bin in s["axes"][axis]["hourly"].as_array().unwrap() { ys.push(bin[2].as_f64().unwrap()); ys.push(bin[3].as_f64().unwrap()); } }
            }
            let lo = ys.iter().copied().fold(f64::INFINITY,f64::min);
            let hi = ys.iter().copied().fold(f64::NEG_INFINITY,f64::max);
            let pad = ((hi-lo)*0.12).max(0.1);
            let ylabel = match (row, axis) { (0,0) => r"$\lambda-\lambda_\odot\;[{}^\circ]$", (0,_) => r"$\beta\;[{}^\circ]$", (_,0) => r"$\Delta(\lambda-\lambda_\odot)\;[{}^\circ]$", _ => r"$\Delta\beta\;[{}^\circ]$" };
            let xlabel = if row == 0 { r"$\mathrm{UTC\ day\ in\ December\ 2022}$" } else { r"$\mathrm{Local\ mean\ solar\ time}\;[\mathrm{h}]$" };
            let mut axes = Axes::new(if row==0 {[first_day,last_day]}else{[0.,24.]}, [lo-pad,hi+pad], xlabel, ylabel);
            axes.xticks = if row==0 {(first_day as i32..=last_day as i32).step_by(day_step).map(|v|v as f64).collect()} else {vec![0.,6.,12.,18.,24.]};
            if row==1 && geometry.is_some(){axes.secondary_y=Some(SecondaryAxis::new(r"$\mathrm{Radiant\ elevation}\;[{}^\circ]$",vec![0.,30.,60.,90.],|e|lo-pad+e/90.*(hi-lo+2.*pad))?);}
            let mut p = Panel::new(Rect::new(18.+axis as f64*95.,30.+row as f64*80.,49.,50.),axes);
            if row==1 {if let Some(g)=geometry{let points=g["hourly_elevation"].as_array().unwrap().iter().map(|b|[b[0].as_f64().unwrap(),lo-pad+b[1].as_f64().unwrap()/90.*(hi-lo+2.*pad)]).collect();let mut line=Line::new(points,"#666666");line.dash=Some("3 2".into());p.push(Layer::Line(line));}}
            for (i,s) in series.iter().enumerate() {
                let style = LineStyle::for_series(i);
                let color = [1,3,5].map(|at| u8::from_str_radix(&style.color[at..at+2],16).unwrap() as f64/255.);
                let points: Vec<[f64;2]> = if row==0 { days.iter().copied().zip(values(&s["axes"][axis]["raw"])).map(|(x,y)|[x,y]).collect() } else {s["axes"][axis]["hourly"].as_array().unwrap().iter().map(|b|[b[0].as_f64().unwrap(),b[1].as_f64().unwrap()]).collect()};
                if row==1 {
                    let bounds:Vec<_> = s["axes"][axis]["hourly"].as_array().unwrap().iter().map(|b|[b[2].as_f64().unwrap(),b[3].as_f64().unwrap()]).collect();
                    p.errorbars(&points,None,Some(&bounds),&style.color,0.8,2.5,0.8)?;
                    let mut line = Vec::new();
                    for point in &points {if line.last().is_some_and(|last:&[f64;2]|point[0]-last[0]>1.5){line.push([f64::NAN;2]);}line.push(*point);}
                    p.push(Layer::Line(style.line(line)));
                }
                p.markers(&mut f,&points,&MarkerStyle {shape:shapes[i],size_pt:if row==0{2.2}else{3.},color})?;
            }
            if row==0 && axis==0 {
                let mut legend = Legend::new((0..2).map(|i| LegendEntry::marker(names[i],shapes[i],LineStyle::for_series(i).color)).collect());
                legend.position = LegendPosition::OutsideAboveCenter;
                p.legend = Some(legend);
            }
            f.panels.push(p);
        }
    }
    f.labels.push(Label::new(format!(r"$N={}\;\mathrm{{paired\ Geminids}}$",input["events"].as_u64().unwrap()),139.,13.));
    f.save_for_article(dest.join("geminid_gcrs_radiant_history.pdf"),"phase_figures/geminid_gcrs_radiant_history.pdf")?;
    Ok(())
}
fn main()->Result<()> {
    let args:Vec<String>=std::env::args().collect();
    let input:Value=serde_json::from_str(&fs::read_to_string(&args[1])?)?;
    let dest=Path::new(&args[2]);fs::create_dir_all(dest)?;
    if input["kind"].as_str()==Some("geminid_gcrs"){let geometry=args.get(3).map(|p|fs::read_to_string(p).and_then(|s|serde_json::from_str::<Value>(&s).map_err(std::io::Error::other))).transpose()?;return geminid_gcrs(&input,dest,geometry.as_ref());}
    if input["kind"].as_str()==Some("pointing"){return pointing(&input,dest);}
    let layout=ArticleLayout::new(179.324,11.)?;
    let months=input["months"].as_array().unwrap();
    for (page,rows) in months.chunks(2).enumerate() {
        let mut f=layout.figure(1.,rows.len() as f64*88.+16.)?;
        let scale=f.scale(Scale::new([0.00001,0.05],Normalization::Log,ColorMap::sequential())?);
        for (row,month) in rows.iter().enumerate() {
            for (column,label) in ["before","after"].iter().enumerate() {
                let x=19.+column as f64*85.;let y=8.+row as f64*88.;
                let mut axes=Axes::new([-6.1,6.1],[-6.1,6.1],r"$\mathrm{East}\;[{}^\circ]$",r"$\mathrm{North}\;[{}^\circ]$");
                axes.xticks=vec![-4.,0.,4.];axes.yticks=vec![-4.,0.,4.];
                let mut p=Panel::new(Rect::new(x,y,61.,61.),axes);
                let edges=values(&month["edges"]);
                let mut density=values(&month[format!("hist_{label}")]);
                for d in &mut density{if *d<=0.{*d=f64::NAN;}}
                p.push(Layer::Pcolormesh(Field::new(edges.clone(),edges,density,scale)?));
                let mut cross=Line::new(vec![[-0.6,0.],[0.6,0.],[f64::NAN;2],[0.,-0.6],[0.,0.6]],"#333333");
                cross.width_pt=0.8;p.push(Layer::Line(cross));
                f.panels.push(p);
                let day=month["row_label"].as_str().unwrap_or(month["day"].as_str().unwrap());
                let name=if column==0{"Original"}else{args.get(3).map(String::as_str).unwrap_or("Recalibrated")};
                f.labels.push(Label::new(format!(r"$\text{{{}}}\quad\text{{{name}}}$",day),x+30.5,y-4.));
            }
        }
        let bottom=rows.len() as f64*88.-9.;
        let mut cb=Colorbar::new(Rect::new(19.,bottom,146.,2.),scale,r"$\mathrm{Fraction\ of\ total\ pulse\ SNR\ per\ bin}$",vec![0.00001,0.001,0.05]);
        cb.horizontal=true;f.colorbars.push(cb);
        let name=format!("monthly_positions_{:02}.pdf",page+1);
        f.save_for_article(dest.join(&name),&format!("phase_figures/{name}"))?;
    }
    if !months.is_empty() {
        let mut f=layout.figure(1.,133.)?;
        for (i,channels) in [vec![1,2,4],vec![5,6,7],vec![10,15]].iter().enumerate() {
            let mut axes=Axes::new([2016.,2025.],[-180.,180.],if i==2{r"$\mathrm{Year}$"}else{""},r"$\Delta\phi\;[{}^\circ]$");
            axes.xticks=(2016..=2024).step_by(2).map(|i|i as f64).collect();axes.yticks=vec![-180.,0.,180.];
            let mut p=Panel::new(Rect::new(20.,8.+i as f64*42.,151.,28.),axes);
            for channel in channels {
                let points:Vec<[f64;2]>=months.iter().map(|m|{
                    let d=m["day"].as_str().unwrap();let year=d[..4].parse::<f64>().unwrap();let month=d[4..6].parse::<f64>().unwrap();
                    [year+(month-0.5)/12.,m["phase_deg"][*channel].as_f64().unwrap()]
                }).collect();
                p.plot(points,format!(r"$\mathrm{{Channel\ {channel}}}$"));
            }
            f.panels.push(p);
        }
        f.save_for_article(dest.join("phase_drift.pdf"),"phase_figures/phase_drift.pdf")?;
    }
    if let Some(g)=input["geminids"].as_object(){if !g.is_empty(){
        let mut f=layout.figure(1.,143.)?;
        for (i,axis) in ["longitude","latitude"].iter().enumerate(){
            let res=&input["geminids"][*axis];
            let mut limit=0.5f64;
            for name in ["before","after"]{for row in res[name]["bins"].as_array().unwrap(){limit=limit.max(row[2].as_f64().unwrap().abs()).max(row[3].as_f64().unwrap().abs());}}
            limit=(limit*1.15).ceil();
            let mut axes=Axes::new([0.,24.],[-limit,limit],r"$\mathrm{Local\ solar\ time}\;[\mathrm{h}]$",if i==0{r"$\Delta(\lambda-\lambda_\odot)\;[{}^\circ]$"}else{r"$\Delta\beta\;[{}^\circ]$"});
            axes.xticks=vec![0.,6.,12.,18.,24.];
            let mut p=Panel::new(Rect::new(23.,8.+i as f64*69.,147.,48.),axes);
            for (s,name) in ["before","after"].iter().enumerate(){
                let rows=res[*name]["bins"].as_array().unwrap();
                let points:Vec<_>=rows.iter().map(|r|[r[0].as_f64().unwrap(),r[1].as_f64().unwrap()]).collect();
                let bounds:Vec<_>=rows.iter().map(|r|[r[2].as_f64().unwrap(),r[3].as_f64().unwrap()]).collect();
                let style=LineStyle::for_series(s);
                p.errorbars(&points,None,Some(&bounds),&style.color,1.,3.,1.)?;
                p.plot(points,if s==0{"Original"}else{"Recalibrated"});
            }
            f.panels.push(p);
        }
        f.save_for_article(dest.join("geminid_diurnal.pdf"),"phase_figures/geminid_diurnal.pdf")?;
    }}
    if let Some(years)=input["geminid_years"].as_object(){
        for(year,results)in years {
            let mut figure=layout.figure(1.,143.)?;
            let mut valid=true;
            for(i,axis)in ["longitude","latitude"].iter().enumerate(){
                let res=&results[*axis];
                if !res["before"]["bins"].is_array()||!res["after"]["bins"].is_array(){valid=false;break;}
                let mut limit=0.5f64;
                for name in ["before","after"]{for row in res[name]["bins"].as_array().unwrap(){limit=limit.max(row[2].as_f64().unwrap().abs()).max(row[3].as_f64().unwrap().abs());}}
                limit=(limit*1.15).ceil();
                let mut axes=Axes::new([0.,24.],[-limit,limit],r"$\mathrm{Local\ solar\ time}\;[\mathrm{h}]$",if i==0{r"$\Delta(\lambda-\lambda_\odot)\;[{}^\circ]$"}else{r"$\Delta\beta\;[{}^\circ]$"});
                axes.xticks=vec![0.,6.,12.,18.,24.];
                let mut panel=Panel::new(Rect::new(23.,8.+i as f64*69.,147.,48.),axes);
                for(series,name)in ["before","after"].iter().enumerate(){
                    let rows=res[*name]["bins"].as_array().unwrap();let points:Vec<_>=rows.iter().map(|r|[r[0].as_f64().unwrap(),r[1].as_f64().unwrap()]).collect();
                    let bounds:Vec<_>=rows.iter().map(|r|[r[2].as_f64().unwrap(),r[3].as_f64().unwrap()]).collect();let style=LineStyle::for_series(series);
                    panel.errorbars(&points,None,Some(&bounds),&style.color,1.,3.,1.)?;panel.plot(points,if series==0{"Original"}else{"Recalibrated"});
                }
                figure.panels.push(panel);
            }
            if valid{let name=format!("geminid_diurnal_{year}.pdf");figure.save_for_article(dest.join(&name),&format!("phase_figures/{name}"))?;}
        }
    }
    Ok(())
}
