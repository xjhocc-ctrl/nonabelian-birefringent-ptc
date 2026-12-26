use std::f64::consts::PI;
use std::fs::File;
use std::io::{BufWriter, Write};

type Mat4 = [[f64; 4]; 4];
type Mat6 = [[f64; 6]; 6];

#[inline]
fn mat4_mul(a: &Mat4, b: &Mat4) -> Mat4 {
    let mut c = [[0.0f64; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            c[i][j] = a[i][0]*b[0][j] + a[i][1]*b[1][j] + a[i][2]*b[2][j] + a[i][3]*b[3][j];
        }
    }
    c
}

#[inline]
fn mat6_mul(a: &Mat6, b: &Mat6) -> Mat6 {
    let mut c = [[0.0f64; 6]; 6];
    for i in 0..6 {
        for k in 0..6 {
            let aik = a[i][k];
            for j in 0..6 {
                c[i][j] += aik * b[k][j];
            }
        }
    }
    c
}

/// Exact 2x2 effective inverse permittivity eta_perp(phi, theta_inc) in (s, p) transverse basis
/// for a uniaxial crystal with extraordinary index n_e along (cos phi, sin phi, 0) and ordinary n_o elsewhere!
/// Wavevector direction k_hat = (sin th_i, 0, cos th_i).
/// Transverse basis: s = (0, 1, 0), p = (cos th_i, 0, -sin th_i).
#[inline]
fn eta_perp_oblique(phi: f64, th_i: f64, n_o: f64, n_e: f64) -> (f64, f64, f64) {
    let inv_o2 = 1.0 / (n_o * n_o);
    let inv_e2 = 1.0 / (n_e * n_e);
    let diff = inv_e2 - inv_o2;
    let (sp, cp) = phi.sin_cos();
    let ci = th_i.cos();
    // Projections of optical axis a_hat = (cp, sp, 0) onto s and p:
    let a_s = sp;
    let a_p = cp * ci;
    let e_ss = inv_o2 + diff * a_s * a_s;
    let e_sp = diff * a_s * a_p;
    let e_pp = inv_o2 + diff * a_p * a_p;
    (e_ss, e_sp, e_pp)
}

/// Exact 4x4 propagator for d^2 D/dt^2 + k^2 * eta_perp * D = 0 using closed-form 2x2 eigendecomposition!
#[inline]
fn slice_p_eta2(k: f64, tau: f64, e11: f64, e12: f64, e22: f64) -> Mat4 {
    let tr = e11 + e22;
    let df = e11 - e22;
    let disc = (df * df + 4.0 * e12 * e12).sqrt();
    let l1 = 0.5 * (tr + disc);
    let l2 = 0.5 * (tr - disc);
    let w1 = k * l1.sqrt();
    let w2 = k * l2.sqrt();
    let (s1, c1) = (w1 * tau).sin_cos();
    let (s2, c2) = (w2 * tau).sin_cos();
    let sw1 = s1 / w1;
    let sw2 = s2 / w2;

    // Eigenvector angle psi:
    let psi = 0.5 * (2.0 * e12).atan2(df);
    let (sp, cp) = psi.sin_cos();
    let cc = cp * cp;
    let ss = sp * sp;
    let sc = sp * cp;

    let d11 = c1*cc + c2*ss; let d12 = (c1 - c2)*sc; let d22 = c1*ss + c2*cc;
    let b11 = sw1*cc + sw2*ss; let b12 = (sw1 - sw2)*sc; let b22 = sw1*ss + sw2*cc;
    let g11 = -w1*s1*cc - w2*s2*ss; let g12 = (-w1*s1 + w2*s2)*sc; let g22 = -w1*s1*ss - w2*s2*cc;
    [
        [d11, d12, b11, b12],
        [d12, d22, b12, b22],
        [g11, g12, d11, d12],
        [g12, g22, d12, d22],
    ]
}

#[inline]
fn fresnel_det_2x2(n1_11: f64, n1_12: f64, n1_22: f64, n2_11: f64, n2_12: f64, n2_22: f64) -> f64 {
    // Given eta = N^-2, compute exact N = eta^(-1/2) for both, then ln|det(0.5*(I + N1^-1 N2))|
    let inv_sqrt = |e11: f64, e12: f64, e22: f64| -> (f64, f64, f64, f64, f64, f64) {
        let tr = e11 + e22;
        let df = e11 - e22;
        let disc = (df*df + 4.0*e12*e12).sqrt();
        let l1 = 0.5*(tr + disc);
        let l2 = 0.5*(tr - disc);
        let n1 = 1.0 / l1.sqrt(); let n2 = 1.0 / l2.sqrt();
        let ni1 = l1.sqrt(); let ni2 = l2.sqrt();
        let psi = 0.5 * (2.0*e12).atan2(df);
        let (s, c) = psi.sin_cos();
        let cc = c*c; let ss = s*s; let sc = s*c;
        (n1*cc + n2*ss, (n1 - n2)*sc, n1*ss + n2*cc, ni1*cc + ni2*ss, (ni1 - ni2)*sc, ni1*ss + ni2*cc)
    };
    let (_, _, _, i11, i12, i22) = inv_sqrt(n1_11, n1_12, n1_22);
    let (m11, m12, m22, _, _, _) = inv_sqrt(n2_11, n2_12, n2_22);
    let t11 = 0.5 * (1.0 + i11*m11 + i12*m12);
    let t12 = 0.5 * (i11*m12 + i12*m22);
    let t21 = 0.5 * (i12*m11 + i22*m12);
    let t22 = 0.5 * (1.0 + i12*m12 + i22*m22);
    (t11*t22 - t12*t21).abs().ln()
}

fn lyap2_mat4_seq(mats: &[Mat4], seq: &[usize]) -> (f64, f64) {
    let mut u = [1.0f64, 0.0, 0.0, 0.0];
    let mut v = [0.0f64, 1.0, 0.0, 0.0];
    let mut s1 = 0.0; let mut s2 = 0.0;
    for &idx in seq {
        let m = &mats[idx];
        u = [
            m[0][0]*u[0]+m[0][1]*u[1]+m[0][2]*u[2]+m[0][3]*u[3],
            m[1][0]*u[0]+m[1][1]*u[1]+m[1][2]*u[2]+m[1][3]*u[3],
            m[2][0]*u[0]+m[2][1]*u[1]+m[2][2]*u[2]+m[2][3]*u[3],
            m[3][0]*u[0]+m[3][1]*u[1]+m[3][2]*u[2]+m[3][3]*u[3],
        ];
        v = [
            m[0][0]*v[0]+m[0][1]*v[1]+m[0][2]*v[2]+m[0][3]*v[3],
            m[1][0]*v[0]+m[1][1]*v[1]+m[1][2]*v[2]+m[1][3]*v[3],
            m[2][0]*v[0]+m[2][1]*v[1]+m[2][2]*v[2]+m[2][3]*v[3],
            m[3][0]*v[0]+m[3][1]*v[1]+m[3][2]*v[2]+m[3][3]*v[3],
        ];
        let n1 = (u[0]*u[0]+u[1]*u[1]+u[2]*u[2]+u[3]*u[3]).sqrt();
        s1 += n1.ln();
        let i1 = 1.0/n1; for c in &mut u { *c *= i1; }
        let dot = v[0]*u[0]+v[1]*u[1]+v[2]*u[2]+v[3]*u[3];
        for c in 0..4 { v[c] -= dot*u[c]; }
        let n2 = (v[0]*v[0]+v[1]*v[1]+v[2]*v[2]+v[3]*v[3]).sqrt();
        s2 += n2.ln();
        let i2 = 1.0/n2; for c in &mut v { *c *= i2; }
    }
    let nf = seq.len() as f64;
    (s1/nf, s2/nf)
}

fn gen_rs(n: usize) -> Vec<u8> {
    (0..n).map(|i| {
        let mut x = i; let mut c = 0u32;
        while x > 0 { if (x & 3) == 3 { c += 1; } x >>= 1; }
        (c & 1) as u8
    }).collect()
}
fn gen_tm(n: usize) -> Vec<u8> { (0..n).map(|i| (i.count_ones() & 1) as u8).collect() }
fn gen_rnd(n: usize, seed: u64) -> Vec<u8> {
    let mut x = seed;
    (0..n).map(|_| { x ^= x << 13; x ^= x >> 7; x ^= x << 17; (x & 1) as u8 }).collect()
}

fn exp1_oblique_incidence_cone() {
    println!("===========================================================================================");
    println!("  EXP 1: OBLIQUE-INCIDENCE 3D VECTOR MAXWELL (N=8 rotating xy-axis, theta_inc = 0°..85°)");
    println!("===========================================================================================");
    let n_o = 1.50f64;
    let n_e = 3.00f64;
    let n_ph = 8usize;
    let tau = 1.0 / (n_ph as f64);
    let mut w = BufWriter::new(File::create("results/oblique_cone.csv").unwrap());
    writeln!(w, "theta_inc_deg,fresnel_pred,per_sum_num,diff,peak_g_rot,peak_k").unwrap();

    for &ti_deg in &[0.0f64, 15.0, 30.0, 45.0, 60.0, 75.0, 85.0] {
        let ti = ti_deg.to_radians();
        // Exact Fresnel budget around the 8-phase ring!
        let mut f_sum = 0.0;
        let mut etas = Vec::with_capacity(n_ph);
        for j in 0..n_ph {
            let phi = (j as f64) * PI / (n_ph as f64);
            etas.push(eta_perp_oblique(phi, ti, n_o, n_e));
        }
        for j in 0..n_ph {
            let e1 = etas[j];
            let e2 = etas[(j + 1) % n_ph];
            f_sum += fresnel_det_2x2(e1.0, e1.1, e1.2, e2.0, e2.1, e2.2);
        }
        let f_avg = f_sum / (n_ph as f64);

        // Numerical average of <l1+l2> over k in (0, 200] AND peak gain per full rotation!
        let nk = 1200usize;
        let k_max = 180.0;
        let mut num_sum = 0.0;
        let mut peak_g = 0.0f64;
        let mut peak_k = 0.0f64;
        for ik in 0..nk {
            let k = ((ik as f64 + 0.5) * k_max / (nk as f64)) * (n_ph as f64);
            let mut m: Mat4 = [[1.,0.,0.,0.],[0.,1.,0.,0.],[0.,0.,1.,0.],[0.,0.,0.,1.]];
            for &(e11, e12, e22) in &etas {
                let p = slice_p_eta2(k, tau, e11, e12, e22);
                m = mat4_mul(&p, &m);
            }
            let a = m[0][0]+m[1][1]+m[2][2]+m[3][3];
            let m2 = mat4_mul(&m, &m);
            let tr2 = m2[0][0]+m2[1][1]+m2[2][2]+m2[3][3];
            let b = 0.5*(a*a - tr2);
            let disc = a*a - 4.0*b + 8.0;
            let (g1, g2) = if disc < 0.0 {
                let u = 0.5*a; let v = 0.5*(-disc).sqrt();
                let sr = u*u - v*v - 4.0; let si = 2.0*u*v;
                let mag = (sr*sr + si*si).sqrt();
                let rr = (0.5*(mag+sr)).max(0.0).sqrt();
                let ri = (0.5*(mag-sr)).max(0.0).sqrt().copysign(si);
                let l1 = ((0.5*(u+rr)).powi(2)+(0.5*(v+ri)).powi(2)).sqrt();
                let l2 = ((0.5*(u-rr)).powi(2)+(0.5*(v-ri)).powi(2)).sqrt();
                let g = l1.max(l2).ln().max(0.0);
                (g, g)
            } else {
                let sq = disc.sqrt();
                let s1 = 0.5*(a+sq); let s2 = 0.5*(a-sq);
                let g1 = if s1.abs() > 2.0 { (0.5*s1.abs()).acosh() } else { 0.0 };
                let g2 = if s2.abs() > 2.0 { (0.5*s2.abs()).acosh() } else { 0.0 };
                (g1.max(g2), g1.min(g2))
            };
            num_sum += (g1 + g2) / (n_ph as f64);
            if g1 > peak_g { peak_g = g1; peak_k = k; }
        }
        let num_avg = num_sum / (nk as f64);
        println!(
            "  th_i={:4.1}° | EXACT_Fresnel={:.6} | NUM_avg={:.6} | diff={:+.2e} | peak_g/rot={:.4} ({:5.2} dB) @ k={:.2}",
            ti_deg, f_avg, num_avg, num_avg - f_avg, peak_g, 20.0*peak_g/10.0f64.ln(), peak_k
        );
        writeln!(w, "{:.1},{:.7},{:.7},{:+.3e},{:.5},{:.2}", ti_deg, f_avg, num_avg, num_avg - f_avg, peak_g, peak_k).unwrap();
    }

    // ALSO check if a RANDOM oblique angle (e.g. th_i=45°) keeps the Rudin-Shapiro sum rule!
    let ti = 45.0f64.to_radians();
    let etas: Vec<(f64,f64,f64)> = (0..n_ph).map(|j| eta_perp_oblique((j as f64)*PI/(n_ph as f64), ti, n_o, n_e)).collect();
    let mut f_sum = 0.0;
    for j in 0..n_ph { let e1=etas[j]; let e2=etas[(j+1)%n_ph]; f_sum += fresnel_det_2x2(e1.0,e1.1,e1.2,e2.0,e2.1,e2.2); }
    let f_avg = f_sum / (n_ph as f64);
    let seq_rs: Vec<usize> = {
        let mut p = 0i32; let bits = gen_rs(2048);
        bits.into_iter().map(|b| { p = (p + if b == 0 { 1 } else { -1 }).rem_euclid(n_ph as i32); p as usize }).collect()
    };
    let mut s_rs = 0.0;
    for ik in 0..300 {
        let k = ((ik as f64 + 0.5) * 180.0 / 300.0) * (n_ph as f64);
        let mats: Vec<Mat4> = etas.iter().map(|&(a,b,c)| slice_p_eta2(k, tau, a, b, c)).collect();
        let (l1, l2) = lyap2_mat4_seq(&mats, &seq_rs);
        s_rs += l1 + l2;
    }
    println!("  [OBLIQUE 45° RS CHECK]: RS <l1+l2> = {:.6} vs EXACT_Fresnel = {:.6} (diff={:+.2e})",
        s_rs / 300.0, f_avg, s_rs / 300.0 - f_avg);
}

#[inline]
fn rot6_pair(theta: f64, axis_pair: (usize, usize)) -> Mat6 {
    let mut r = [[0.0f64; 6]; 6];
    for i in 0..6 { r[i][i] = 1.0; }
    let (s, c) = theta.sin_cos();
    let (i, j) = axis_pair;
    r[i][i] = c; r[i][j] = -s; r[j][i] = s; r[j][j] = c;
    r[i+3][i+3] = c; r[i+3][j+3] = -s; r[j+3][i+3] = s; r[j+3][j+3] = c;
    r
}

#[inline]
fn slice_p6(k: f64, tau: f64, n1: f64, n2: f64, n3: f64) -> Mat6 {
    let mut m = [[0.0f64; 6]; 6];
    let ns = [n1, n2, n3];
    for a in 0..3 {
        let w = k / ns[a];
        let (s, c) = (w * tau).sin_cos();
        m[a][a] = c;
        m[a][a+3] = s / w;
        m[a+3][a] = -w * s;
        m[a+3][a+3] = c;
    }
    m
}

fn lyap3_seq(seq: &[u8], ma: &Mat6, mb: &Mat6) -> (f64, f64, f64) {
    let mut qs = [[0.0f64; 6]; 3];
    qs[0][0] = 1.0; qs[1][1] = 1.0; qs[2][2] = 1.0;
    let mut sums = [0.0f64; 3];
    for &sym in seq {
        let m = if sym == 0 { ma } else { mb };
        for c in 0..3 {
            let v = qs[c];
            let mut nv = [0.0f64; 6];
            for i in 0..6 {
                nv[i] = m[i][0]*v[0]+m[i][1]*v[1]+m[i][2]*v[2]+m[i][3]*v[3]+m[i][4]*v[4]+m[i][5]*v[5];
            }
            qs[c] = nv;
        }
        // Modified Gram-Schmidt on 3 vectors in R^6
        for c in 0..3 {
            for p in 0..c {
                let mut dot = 0.0;
                for i in 0..6 { dot += qs[c][i] * qs[p][i]; }
                for i in 0..6 { qs[c][i] -= dot * qs[p][i]; }
            }
            let mut n2 = 0.0;
            for i in 0..6 { n2 += qs[c][i] * qs[c][i]; }
            let nrm = n2.sqrt();
            sums[c] += nrm.ln();
            let inv = 1.0 / nrm;
            for i in 0..6 { qs[c][i] *= inv; }
        }
    }
    let nf = seq.len() as f64;
    (sums[0]/nf, sums[1]/nf, sums[2]/nf)
}

fn exp2_sp6_golay_locking_zoo() {
    // 3-MODE COUPLED BIAXIAL / ELASTIC WAVE SYSTEM IN Sp(6, R)!
    // n = (1.2, 2.0, 3.0), step rotates in BOTH (x,y) AND (y,z) planes (fully non-Abelian SO(3)!):
    //   A = R_yz(+d) * R_xy(+d) * P(k)
    //   B = R_yz(-d) * R_xy(-d) * P(k)
    println!("\n===========================================================================================");
    println!("  EXP 2: Sp(6, R) 3-MODE CHIRAL CRYSTALS — DOES GOLAY/RS FORCE TRIPLE OR DOUBLE LOCKING?!");
    println!("===========================================================================================");
    let (n1, n2, n3) = (1.2f64, 2.0f64, 3.0f64);
    let d = 22.5f64.to_radians();
    let r_pos = mat6_mul(&rot6_pair(d, (1, 2)), &rot6_pair(d, (0, 1)));
    let r_neg = mat6_mul(&rot6_pair(-d, (1, 2)), &rot6_pair(-d, (0, 1)));

    // Exact Fresnel sum rule budget for R_pos:
    // N1 = diag(1.2, 2.0, 3.0), N2 = R * N1 * R^T -> computed cleanly in Python, here print numerical sum!
    let n_steps = 4096usize;
    let seqs: Vec<(&str, Vec<u8>)> = vec![
        ("Periodic", vec![0u8; n_steps]),
        ("Thue-Morse", gen_tm(n_steps)),
        ("Rudin-Shapiro", gen_rs(n_steps)),
        ("Random", gen_rnd(n_steps, 0xCAFEBABE99887766)),
    ];
    let nk = 400usize;
    let tol = 0.002f64;
    println!("  Sequence      | <l1+l2+l3> | (<l1>,<l2>,<l3>)          | triple% | pair%  | distinct3% | zero%");
    for (name, seq) in &seqs {
        let (mut s1, mut s2, mut s3) = (0.0, 0.0, 0.0);
        let (mut trp, mut pr, mut d3, mut zr) = (0usize, 0usize, 0usize, 0usize);
        for ik in 0..nk {
            let k = (ik as f64 + 0.5) * 60.0 / (nk as f64);
            let p = slice_p6(k, 1.0, n1, n2, n3);
            let ma = mat6_mul(&r_pos, &p);
            let mb = mat6_mul(&r_neg, &p);
            let (l1, l2, l3) = lyap3_seq(seq, &ma, &mb);
            s1 += l1; s2 += l2; s3 += l3;
            if l1 < tol { zr += 1; }
            else if (l1 - l3).abs() < tol { trp += 1; }
            else if (l1 - l2).abs() < tol || (l2 - l3).abs() < tol { pr += 1; }
            else { d3 += 1; }
        }
        let nf = nk as f64;
        println!(
            "  {:13} | {:10.5} | ({:.4}, {:.4}, {:.4})   | {:6.1}% | {:5.1}% | {:9.1}% | {:5.1}%",
            name, (s1+s2+s3)/nf, s1/nf, s2/nf, s3/nf,
            100.0*trp as f64/nf, 100.0*pr as f64/nf, 100.0*d3 as f64/nf, 100.0*zr as f64/nf
        );
    }
}

fn main() {
    exp1_oblique_incidence_cone();
    exp2_sp6_golay_locking_zoo();
}
