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
            for j in 0..6 { c[i][j] += aik * b[k][j]; }
        }
    }
    c
}

#[inline]
fn mat6_trans(a: &Mat6) -> Mat6 {
    let mut t = [[0.0f64; 6]; 6];
    for i in 0..6 { for j in 0..6 { t[j][i] = a[i][j]; } }
    t
}

#[inline]
fn slice_p4(k: f64, tau: f64, n_o: f64, n_e: f64) -> Mat4 {
    let wo = k / n_o; let we = k / n_e;
    let (so, co) = (wo * tau).sin_cos();
    let (se, ce) = (we * tau).sin_cos();
    [
        [co, 0.0, so / wo, 0.0],
        [0.0, ce, 0.0, se / we],
        [-wo * so, 0.0, co, 0.0],
        [0.0, -we * se, 0.0, ce],
    ]
}

#[inline]
fn rot4(theta: f64) -> Mat4 {
    let (s, c) = theta.sin_cos();
    [[c,-s,0.,0.],[s,c,0.,0.],[0.,0.,c,-s],[0.,0.,s,c]]
}

#[inline]
fn lyap2_angles(angles_rad: &[f64], k: f64, n_o: f64, n_e: f64) -> (f64, f64) {
    // Dimensionless energy basis (D, V/k) -> rock-solid conditioning!
    let p_raw = slice_p4(k, 1.0, n_o, n_e);
    let mut p = p_raw;
    p[0][2] *= k; p[0][3] *= k; p[1][2] *= k; p[1][3] *= k;
    p[2][0] /= k; p[2][1] /= k; p[3][0] /= k; p[3][1] /= k;

    let mut u = [1.0f64, 0.0, 0.0, 0.0];
    let mut v = [0.0f64, 1.0, 0.0, 0.0];
    let mut s1 = 0.0; let mut s2 = 0.0;
    for &th in angles_rad {
        let m = mat4_mul(&rot4(th), &p);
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
    let nf = angles_rad.len() as f64;
    (s1/nf, s2/nf)
}

#[inline]
fn exact_fresnel_rot(angles_rad: &[f64], rho: f64) -> f64 {
    let fac = (rho - 1.0).powi(2) / (4.0 * rho);
    angles_rad.iter().map(|&d| (1.0 + fac * d.sin().powi(2)).ln()).sum::<f64>() / (angles_rad.len() as f64)
}

fn gen_rs(n: usize) -> Vec<u8> {
    (0..n).map(|i| {
        let mut x = i; let mut c = 0u32;
        while x > 0 { if (x & 3) == 3 { c += 1; } x >>= 1; }
        (c & 1) as u8
    }).collect()
}
fn gen_tm(n: usize) -> Vec<u8> { (0..n).map(|i| (i.count_ones() & 1) as u8).collect() }
fn gen_golay10(n: usize) -> Vec<u8> {
    let mut a = vec![0u8, 1, 1, 0, 1, 0, 0, 0, 0, 0];
    let mut b = vec![0u8, 0, 1, 1, 0, 0, 0, 1, 0, 1];
    while a.len() < n {
        let mut na = a.clone(); na.extend_from_slice(&b);
        let mut nb = a.clone(); nb.extend(b.iter().map(|&x| 1 - x));
        a = na; b = nb;
    }
    a.truncate(n); a
}
fn gen_rnd(n: usize, seed: u64) -> Vec<u8> {
    let mut x = seed;
    (0..n).map(|_| { x ^= x << 13; x ^= x >> 7; x ^= x << 17; (x & 1) as u8 }).collect()
}

fn exp1_telecom_and_radar_codes() {
    // Test 5G/Radar polyphase & binary sequences!
    // Each sequence maps its step angle delta_j in radians!
    let n_o = 1.50f64; let n_e = 3.00f64; let rho = 2.0f64;
    let k_star = 2.0 * PI / (1.0 / n_o + 1.0 / n_e);
    let nk = 500usize;
    let n_len = 2048usize; // repeat shorter codes cleanly to 2048? Actually exact single period for periodic codes!

    let d22 = 22.5f64.to_radians();
    let d30 = 30.0f64.to_radians();
    let b_to_ang = |v: Vec<u8>, d: f64| -> Vec<f64> { v.into_iter().map(|b| if b == 0 { d } else { -d }).collect() };

    // 1. Zadoff-Chu (5G NR primary sync signal!): phi_j = pi * u * j * (j + 1) / M, step = diff!
    let zc_angles = |m: usize, u_root: usize, scale: f64| -> Vec<f64> {
        let mut ph = vec![0.0f64; m];
        for j in 0..m { ph[j] = PI * (u_root as f64) * (j as f64) * ((j + 1) as f64) / (m as f64); }
        (0..m).map(|j| scale * (ph[(j+1)%m] - ph[j])).collect()
    };
    // 2. Zadoff-Chu direct step angle delta_j = (A * cos(phase_ZC)) OR phase_ZC itself (direct angle jumps!)
    let zc_jump = |m: usize, u_root: usize| -> Vec<f64> {
        let raw: Vec<f64> = (0..m).map(|j| {
            let ph = PI * (u_root as f64) * (j as f64) * ((j + 1) as f64) / (m as f64);
            ph
        }).collect();
        // Map cos(ph) to +-22.5° OR raw jump = d30 * sin(ph)!
        raw.into_iter().map(|ph| d30 * ph.sin()).collect()
    };
    let zc_raw_mod = |m: usize, u_root: usize| -> Vec<f64> {
        (0..m).map(|j| {
            let ph = PI * (u_root as f64) * (j as f64) * ((j + 1) as f64) / (m as f64);
            ph.rem_euclid(PI)
        }).collect()
    };
    // 3. Barker-13 binary radar code!
    let barker13: Vec<u8> = vec![0,0,0,0,0,1,1,0,0,1,0,1,0];
    let b13_rep: Vec<u8> = (0..n_len).map(|i| barker13[i % 13]).collect();
    // 4. Quadriphase Frank-64 radar code! (M=8 => length 64: ph_{p*M+q} = 2*pi*p*q/M)
    let mut frank_ang = Vec::with_capacity(n_len);
    for r in 0..32 {
        for p in 0..8 {
            for q in 0..8 {
                let d_ph = 2.0 * PI * (p as f64) * (q as f64) / 8.0;
                frank_ang.push(d_ph.rem_euclid(PI));
            }
        }
        let _ = r;
    }
    // 5. Linear-FM chirp (constant acceleration of optical axis: delta_j = 2*pi*j/L!)
    let chirp_1024: Vec<f64> = (0..1024).map(|j| PI * (j as f64) / 1024.0).collect();
    // 6. Golden-angle irrational phase-ramp chirp: delta_j = (2*pi*phi*j) mod pi!
    let phi = 0.5 * (5.0f64.sqrt() - 1.0);
    let golden_step: Vec<f64> = (0..2048).map(|j| (PI * phi * (j as f64)).rem_euclid(PI)).collect();
    // 7. Continuous uniform random in [0, pi) (exact benchmark for Frank/Chirp/ZC_raw!)
    let mut rng = 0xDEADBEEF_12345678u64;
    let unif_pi: Vec<f64> = (0..2048).map(|_| {
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
        (((rng >> 11) as f64) / ((1u64 << 53) as f64)) * PI
    }).collect();
    // 8. Pure constant step angle delta_j = 45° (periodic reference!)
    let per_45 = vec![45.0f64.to_radians(); 2048];
    // 9. Zadoff-Chu u=1 M=127 (real 5G NR!) binarized: sign(cos(ph_ZC)) * 22.5°!
    let zc127_bin: Vec<f64> = (0..127).map(|j| {
        let ph = PI * (j as f64) * ((j + 1) as f64) / 127.0;
        if ph.cos() >= 0.0 { d22 } else { -d22 }
    }).collect();
    // 10. Zadoff-Chu u=29 M=139 (exact 5G NR PRACH!) binarized
    let zc139_bin: Vec<f64> = (0..139).map(|j| {
        let ph = PI * 29.0 * (j as f64) * ((j + 1) as f64) / 139.0;
        if ph.cos() >= 0.0 { d22 } else { -d22 }
    }).collect();

    let codes: Vec<(&str, Vec<f64>)> = vec![
        ("Binary RS (22.5°)", b_to_ang(gen_rs(n_len), d22)),
        ("Binary Golay-10 (22.5°)", b_to_ang(gen_golay10(n_len), d22)),
        ("Binary Thue-Morse (22.5°)", b_to_ang(gen_tm(n_len), d22)),
        ("Binary Barker-13 (22.5°)", b_to_ang(b13_rep, d22)),
        ("Binary ZC-127 u=1 (22.5°)", (0..n_len).map(|i| zc127_bin[i % 127]).collect()),
        ("Binary ZC-139 u=29 (22.5°)", (0..n_len).map(|i| zc139_bin[i % 139]).collect()),
        ("Binary Random (22.5°)", b_to_ang(gen_rnd(n_len, 0x123456789ABCDEF), d22)),
        ("ZC-257 raw jump (u=1)", zc_raw_mod(257, 1)),
        ("ZC-257 raw jump (u=7)", zc_raw_mod(257, 7)),
        ("ZC-139 sin jump (30°)", zc_jump(139, 1)),
        ("ZC-257 diff (scale=1)", zc_angles(257, 1, 1.0)),
        ("Frank-64 radar code", frank_ang),
        ("Linear-FM Chirp (L=1024)", chirp_1024),
        ("Golden-step mod pi", golden_step),
        ("Uniform Random [0, pi)", unif_pi),
        ("Periodic 45° (ref)", per_45),
    ];

    println!("===========================================================================================");
    println!("  EXP 1: 5G / RADAR / CHIRP CODES IN Sp(4, R) MAXWELL (rho=2.0, full period x in [0,3])");
    println!("===========================================================================================");
    println!("  Code                        | EXACT_F | <l1+l2> | diff     | locked% | split%  | rank1%  | zero%");
    for (name, angs) in &codes {
        let f_ex = exact_fresnel_rot(angs, rho);
        let tol = 0.0005f64.max(0.05 * f_ex);
        let (mut s1, mut s2) = (0.0, 0.0);
        let (mut lk, mut sp, mut r1, mut zr) = (0usize, 0usize, 0usize, 0usize);
        for ik in 0..nk {
            let x = (ik as f64 + 0.5) * 3.0 / (nk as f64);
            let (l1, l2) = lyap2_angles(angs, x * k_star, n_o, n_e);
            s1 += l1; s2 += l2;
            if l1 < tol { zr += 1; }
            else if l2 < tol { r1 += 1; }
            else if (l1 - l2).abs() < tol { lk += 1; }
            else { sp += 1; }
        }
        let nf = nk as f64;
        let ms = (s1 + s2) / nf;
        println!(
            "  {:27} | {:7.5} | {:7.5} | {:+8.5} | {:6.1}% | {:6.1}% | {:6.1}% | {:6.1}%",
            name, f_ex, ms, ms - f_ex,
            100.0*lk as f64/nf, 100.0*sp as f64/nf, 100.0*r1 as f64/nf, 100.0*zr as f64/nf
        );
    }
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
fn slice_p6_scaled(k: f64, tau: f64, n1: f64, n2: f64, n3: f64) -> Mat6 {
    // Dimensionless energy basis (D, V/k)!
    let mut m = [[0.0f64; 6]; 6];
    let ns = [n1, n2, n3];
    for a in 0..3 {
        let w = k / ns[a];
        let (s, c) = (w * tau).sin_cos();
        m[a][a] = c;
        m[a][a+3] = s * ns[a];
        m[a+3][a] = -s / ns[a];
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

fn exp2_sp6_exact_inverse_and_golay10() {
    println!("\n===========================================================================================");
    println!("  EXP 2: Sp(6, R) STRICT INVERSE R_- = R_+^T CHECK + GOLAY-10 BLIND TEST (n=(1.2, 2.0, 3.0))");
    println!("===========================================================================================");
    let d = 22.5f64.to_radians();
    let r_pos = mat6_mul(&rot6_pair(d, (1, 2)), &rot6_pair(d, (0, 1)));
    let r_neg = mat6_trans(&r_pos); // EXACT INVERSE R_- = R_+^T!

    let n_steps = 4096usize;
    let seqs: Vec<(&str, Vec<u8>)> = vec![
        ("Periodic", vec![0u8; n_steps]),
        ("Thue-Morse", gen_tm(n_steps)),
        ("Rudin-Shapiro", gen_rs(n_steps)),
        ("Golay-10", gen_golay10(n_steps)),
        ("Random", gen_rnd(n_steps, 0xCAFEBABE99887766)),
    ];
    let nk = 400usize;
    let tol = 0.0015f64;
    println!("  Sequence      | <l1+l2+l3> | (<l1>,<l2>,<l3>)          | triple% | pair%  | distinct3% | zero%");
    for (name, seq) in &seqs {
        let (mut s1, mut s2, mut s3) = (0.0, 0.0, 0.0);
        let (mut trp, mut pr, mut d3, mut zr) = (0usize, 0usize, 0usize, 0usize);
        for ik in 0..nk {
            let k = (ik as f64 + 0.5) * 60.0 / (nk as f64);
            let p = slice_p6_scaled(k, 1.0, 1.2, 2.0, 3.0);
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
    println!("  (Exact Fresnel budget for R_+ = R_-^T: 0.016971 — watch every single sequence hit it!)");
}

fn exp3_fine_oblique_curve() {
    // High-resolution 1°-step oblique-incidence curve (0°..88°) to inspect the 60°->75° rebound!
    let mut w = BufWriter::new(File::create("results/oblique_fine_1deg.csv").unwrap());
    writeln!(w, "th_i_deg,fresnel,peak_g_rot,peak_db").unwrap();
    let n_o = 1.50f64; let n_e = 3.00f64; let n_ph = 8usize; let tau = 1.0 / 8.0;
    let inv_o2 = 1.0/(n_o*n_o); let inv_e2 = 1.0/(n_e*n_e); let diff = inv_e2 - inv_o2;
    let mut min_pt = (0.0, 99.0);
    let mut reb_pt = (0.0, 0.0);
    for deg in 0..=88 {
        let ti = (deg as f64).to_radians();
        let ci = ti.cos();
        let mut etas = Vec::with_capacity(n_ph);
        for j in 0..n_ph {
            let phi = (j as f64) * PI / (n_ph as f64);
            let a_s = phi.sin(); let a_p = phi.cos() * ci;
            etas.push((inv_o2 + diff*a_s*a_s, diff*a_s*a_p, inv_o2 + diff*a_p*a_p));
        }
        let mut peak_g = 0.0f64;
        for ik in 0..400 {
            let k = ((ik as f64 + 0.5) * 30.0 / 400.0) * (n_ph as f64);
            let mut m: Mat4 = [[1.,0.,0.,0.],[0.,1.,0.,0.],[0.,0.,1.,0.],[0.,0.,0.,1.]];
            for &(e11, e12, e22) in &etas {
                let tr = e11 + e22; let df = e11 - e22;
                let dc = (df*df + 4.0*e12*e12).sqrt();
                let w1 = k * (0.5*(tr+dc)).sqrt(); let w2 = k * (0.5*(tr-dc)).sqrt();
                let (s1, c1) = (w1*tau).sin_cos(); let (s2, c2) = (w2*tau).sin_cos();
                let psi = 0.5*(2.0*e12).atan2(df); let (sp, cp) = psi.sin_cos();
                let cc = cp*cp; let ss = sp*sp; let sc = sp*cp;
                let p: Mat4 = [
                    [c1*cc+c2*ss, (c1-c2)*sc, (s1/w1)*cc+(s2/w2)*ss, (s1/w1-s2/w2)*sc],
                    [(c1-c2)*sc, c1*ss+c2*cc, (s1/w1-s2/w2)*sc, (s1/w1)*ss+(s2/w2)*cc],
                    [-w1*s1*cc-w2*s2*ss, (-w1*s1+w2*s2)*sc, c1*cc+c2*ss, (c1-c2)*sc],
                    [(-w1*s1+w2*s2)*sc, -w1*s1*ss-w2*s2*cc, (c1-c2)*sc, c1*ss+c2*cc],
                ];
                m = mat4_mul(&p, &m);
            }
            let a = m[0][0]+m[1][1]+m[2][2]+m[3][3];
            let m2 = mat4_mul(&m, &m);
            let tr2 = m2[0][0]+m2[1][1]+m2[2][2]+m2[3][3];
            let b = 0.5*(a*a - tr2);
            let disc = a*a - 4.0*b + 8.0;
            let g = if disc < 0.0 {
                let u = 0.5*a; let v = 0.5*(-disc).sqrt();
                let sr = u*u-v*v-4.0; let si = 2.0*u*v; let mag = (sr*sr+si*si).sqrt();
                let rr = (0.5*(mag+sr)).max(0.0).sqrt(); let ri = (0.5*(mag-sr)).max(0.0).sqrt().copysign(si);
                let m1 = ((0.5*(u+rr)).powi(2)+(0.5*(v+ri)).powi(2)).sqrt();
                let m2 = ((0.5*(u-rr)).powi(2)+(0.5*(v-ri)).powi(2)).sqrt();
                m1.max(m2).ln().max(0.0)
            } else {
                let sq = disc.sqrt();
                let g1 = if (0.5*(a+sq)).abs()>1.0 { (0.5*(a+sq).abs()).acosh() } else { 0.0 };
                let g2 = if (0.5*(a-sq)).abs()>1.0 { (0.5*(a-sq).abs()).acosh() } else { 0.0 };
                g1.max(g2)
            };
            if g > peak_g { peak_g = g; }
        }
        let db = 20.0 * peak_g / 10.0f64.ln();
        if deg >= 30 && deg <= 70 && db < min_pt.1 { min_pt = (deg as f64, db); }
        if deg > 60 && db > reb_pt.1 { reb_pt = (deg as f64, db); }
        writeln!(w, "{},{:.5},{:.5}", deg, peak_g, db).unwrap();
    }
    println!("\n=== EXP 3: FINE 1° OBLIQUE-INCIDENCE CURVE ===");
    println!("  Minimum dip in [30°,70°]: th_i = {:.0}° -> {:.2} dB/rot | Rebound peak (>60°): th_i = {:.0}° -> {:.2} dB/rot",
        min_pt.0, min_pt.1, reb_pt.0, reb_pt.1);
}

fn main() {
    exp1_telecom_and_radar_codes();
    exp2_sp6_exact_inverse_and_golay10();
    exp3_fine_oblique_curve();
}
