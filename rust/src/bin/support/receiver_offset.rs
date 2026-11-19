//! Fixed receiver calibration applied to a saved ENU state and its derivative.
use anyhow::{ensure, Result};
use serde_json::json;
pub fn corrected(x: &[f64], east: f64, north: f64) -> Result<[f64; 7]> {
    ensure!(x.len() == 7, "state shape");
    let r = x[..3].iter().map(|v| v * v).sum::<f64>().sqrt();
    let rate = (0..3).map(|i| x[i] * x[i + 3]).sum::<f64>() / r;
    let de = east.to_radians().sin();
    let dn = north.to_radians().sin();
    let e = x[0] + r * de;
    let n = x[1] + r * dn;
    ensure!(r * r > e * e + n * n, "corrected direction below horizon");
    let u = (r * r - e * e - n * n).sqrt();
    let ve = x[3] + rate * de;
    let vn = x[4] + rate * dn;
    let vu = (r * rate - e * ve - n * vn) / u;
    Ok([e, n, u, ve, vn, vu, x[6]])
}
pub fn median(v: &[f64]) -> f64 {
    let mut v = v.to_vec();
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n % 2 == 0 {
        (v[n / 2 - 1] + v[n / 2]) / 2.
    } else {
        v[n / 2]
    }
}
pub fn axes(elevation: &[f64], r: &[f64]) -> serde_json::Value {
    json!((0..2)
        .map(|axis| {
            let raw: Vec<_> = r.chunks_exact(6).map(|p| p[axis + 3]).collect();
            let bins: Vec<_> = (0..9)
                .filter_map(|b| {
                    let ids: Vec<_> = (0..elevation.len())
                        .filter(|i| {
                            elevation[*i] >= b as f64 * 10. && elevation[*i] < (b + 1) as f64 * 10.
                        })
                        .collect();
                    (ids.len() >= 5).then(|| {
                        [
                            median(&ids.iter().map(|i| elevation[*i]).collect::<Vec<_>>()),
                            median(&ids.iter().map(|i| raw[*i]).collect::<Vec<_>>()),
                            ids.len() as f64,
                        ]
                    })
                })
                .collect();
            json!({"raw":raw,"bins":bins})
        })
        .collect::<Vec<_>>())
}
