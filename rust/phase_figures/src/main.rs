//! Publication-sized figures for the phase calibration memo. No rendered provenance.
use anyhow::Result;
use rustplotlib::*;
use serde_json::Value;
use std::{fs,path::Path};

fn values(v:&Value)->Vec<f64>{v.as_array().unwrap().iter().map(|x|x.as_f64().unwrap()).collect()}
fn main()->Result<()> {
    let args:Vec<String>=std::env::args().collect();
    let input:Value=serde_json::from_str(&fs::read_to_string(&args[1])?)?;
    let dest=Path::new(&args[2]);fs::create_dir_all(dest)?;
    let layout=ArticleLayout::new(179.324,11.)?;
    let months=input["months"].as_array().unwrap();
    for (page,rows) in months.chunks(2).enumerate() {
        let mut f=layout.figure(1.,rows.len() as f64*88.+8.)?;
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
                let day=month["day"].as_str().unwrap();
                let name=if column==0{"Original"}else{"Recalibrated"};
                f.labels.push(Label::new(format!(r"$\mathrm{{{}}}\quad\text{{{name}}}$",day),x+30.5,y-4.));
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
    Ok(())
}
