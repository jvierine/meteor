//! MAARSY numerical kernels. C ABI arrays are contiguous, interleaved complex f64.
use num_complex::Complex64 as C;
use rustfft::FftPlanner;
use std::slice;
mod trajectory;

/// Forward, unnormalised FFT matched-filter bank. Missing end samples are zero.
/// voltage shape [pulse,range,channel]; code shape [2,code_len].
#[no_mangle]
pub unsafe extern "C" fn maarsy_mf(
    z: *const C, np: usize, nr: usize, nc: usize, codes: *const C,
    nt: usize, nf: usize, out: *mut C,
) -> i32 {
    if np == 0 || nr == 0 || nc == 0 || nt == 0 || nf < nt { return -1; }
    let z = slice::from_raw_parts(z, np*nr*nc);
    let codes = slice::from_raw_parts(codes, 2*nt);
    let out = slice::from_raw_parts_mut(out, np*nr*nc*nf);
    let fft = FftPlanner::<f64>::new().plan_fft_forward(nf);
    let mut scratch = vec![C::new(0.,0.); fft.get_inplace_scratch_len()];
    for p in 0..np { for r in 0..nr { for c in 0..nc {
        let base = ((p*nr+r)*nc+c)*nf;
        let row = &mut out[base..base+nf];
        row.fill(C::new(0.,0.));
        for j in 0..nt.min(nr-r) { row[j] = z[(p*nr+r+j)*nc+c]*codes[(p%2)*nt+j].conj(); }
        fft.process_with_scratch(row, &mut scratch);
    } } }
    0
}

/// Phase-only beamforming with a circular search domain, then local refinement.
/// baseline contains k*[dx,dy], output [l,m,coherence] per observation.
#[no_mangle]
pub unsafe extern "C" fn maarsy_image(
    z: *const C, n: usize, nb: usize, baseline: *const f64,
    radius: f64, grid: usize, out: *mut f64,
) -> i32 {
    if n == 0 || nb < 3 || grid < 3 || radius <= 0. || radius >= 1. { return -1; }
    let z = slice::from_raw_parts(z,n*nb);
    let b = slice::from_raw_parts(baseline,2*nb);
    let out = slice::from_raw_parts_mut(out,3*n);
    let step = 2.*radius/(grid-1) as f64;
    let mut coords = Vec::new();
    let mut steering = Vec::new();
    for j in 0..grid { for i in 0..grid {
        let l = -radius+i as f64*step;
        let m = -radius+j as f64*step;
        if l*l+m*m <= radius*radius {
            coords.push((l,m));
            for k in 0..nb { steering.push(C::from_polar(1.,-b[2*k]*l-b[2*k+1]*m)); }
        }
    } }
    for row in 0..n {
        let meas: Vec<C> = z[row*nb..(row+1)*nb].iter().map(|v| {
            if v.norm() > 0. && v.re.is_finite() && v.im.is_finite() { v/v.norm() } else { C::new(0.,0.) }
        }).collect();
        let valid = meas.iter().filter(|v|v.norm_sqr()>0.).count();
        if valid < 3 { out[3*row..3*row+3].fill(f64::NAN); continue; }
        let score = |l:f64,m:f64| {
            if l*l+m*m>radius*radius { return -1.; }
            meas.iter().enumerate().map(|(k,v)|*v*C::from_polar(1.,-b[2*k]*l-b[2*k+1]*m)).sum::<C>().norm_sqr()
        };
        let mut best = -1.; let mut lm = (0.,0.);
        for (i,c) in coords.iter().enumerate() {
            let val = (0..nb).map(|k|meas[k]*steering[i*nb+k]).sum::<C>().norm_sqr();
            if val > best { best=val; lm=*c; }
        }
        let mut delta=step;
        for _ in 0..7 {
            delta/=3.; let center=lm;
            for j in -3..=3 { for i in -3..=3 {
                let l=center.0+i as f64*delta; let m=center.1+j as f64*delta;
                let val=score(l,m); if val>best {best=val;lm=(l,m);}
            } }
        }
        out[3*row]=lm.0;out[3*row+1]=lm.1;out[3*row+2]=best.sqrt()/valid as f64;
    }
    0
}

/// Weighted straight-line diagnostic trajectory, with epoch supplied by caller.
/// This is NOT a replacement for the production MSIS drag fit.
#[no_mangle]
pub unsafe extern "C" fn maarsy_line_fit(
    t:*const f64, xyz:*const f64, weights:*const f64, n:usize, out:*mut f64,
) -> i32 {
    if n<3{return -1;}
    let t=slice::from_raw_parts(t,n);let p=slice::from_raw_parts(xyz,n*3);
    let w=slice::from_raw_parts(weights,n);let out=slice::from_raw_parts_mut(out,6);
    let sw:f64=w.iter().sum();
    if !sw.is_finite() || sw<=0. {return -2;}
    let mt=t.iter().zip(w).map(|(a,b)|a*b).sum::<f64>()/sw;
    let st=t.iter().zip(w).map(|(a,b)|b*(a-mt).powi(2)).sum::<f64>();
    if st<=0. || !st.is_finite(){return -2;}
    for j in 0..3 {
        let mp=(0..n).map(|i|w[i]*p[3*i+j]).sum::<f64>()/sw;
        let slope=(0..n).map(|i|w[i]*(t[i]-mt)*(p[3*i+j]-mp)).sum::<f64>()/st;
        out[j]=mp-slope*mt;out[j+3]=slope;
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn fft_gate() { unsafe {
        let z=vec![C::new(1.,0.);4];let codes=vec![C::new(1.,0.);4];let mut out=vec![C::new(0.,0.);16];
        assert_eq!(maarsy_mf(z.as_ptr(),1,4,1,codes.as_ptr(),2,4,out.as_mut_ptr()),0);
        assert!((out[0].re-2.).abs()<1e-12);assert!((out[12].re-1.).abs()<1e-12);
    } }
    #[test] fn line() {unsafe {
        let t=[0.,1.,2.];let p=[1.,2.,3.,3.,5.,7.,5.,8.,11.];let w=[1.,1.,1.];let mut o=[0.;6];
        assert_eq!(maarsy_line_fit(t.as_ptr(),p.as_ptr(),w.as_ptr(),3,o.as_mut_ptr()),0);
        assert_eq!(o,[1.,2.,3.,2.,3.,4.]);
    } }
    #[test] fn image_direction() {unsafe {
        let b=[1.,3.,4.,-2.,-3.,5.,7.,8.];let z:Vec<C>=b.chunks(2).map(|b|C::from_polar(1.,b[0]*0.02-b[1]*0.03)).collect();let mut out=[0.;3];
        assert_eq!(maarsy_image(z.as_ptr(),1,4,b.as_ptr(),0.105,31,out.as_mut_ptr()),0);
        assert!((out[0]-0.02).abs()<1e-5 && (out[1]+0.03).abs()<1e-5 && out[2]>0.999999);
    } }
}
