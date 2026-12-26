use std::f64::consts::PI;
use std::fs::File;
use std::io::{BufWriter, Write};

type Mat4 = [[f64; 4]; 4];

#[inline]
fn mat_mul(a: &Mat4, b: &Mat4) -> Mat4 {
    let mut c = [[0.0f64; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            c[i][j] = a[i][0] * b[0][j]
                + a[i][1] * b[1][j]
                + a[i][2] * b[2][j]
                + a[i][3] * b[3][j];
        }
    }
    c
}

#[inline]
fn mat_vec(m: &Mat4, v: &[f64; 4]) -> [f64; 4] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2] + m[0][3] * v[3],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2] + m[1][3] * v[3],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2] + m[2][3] * v[3],
        m[3][0] * v[0] + m[3][1] * v[1] + m[3][2] * v[2] + m[3][3] * v[3],
    ]
}

#[inline]
fn slice_p(k: f64, tau: f64, theta: f64, n_o: f64, n_e: f64) -> Mat4 {
    let wo = k / n_o;
    let we = k / n_e;
    let (so, co) = (wo * tau).sin_cos();
    let (se, ce) = (we * tau).sin_cos();
    let swo = if wo.abs() > 1e-12 { so / wo } else { tau };
    let swe = if we.abs() > 1e-12 { se / we } else { tau };
    let (st, ct) = theta.sin_cos();
    let cc = ct * ct;
    let ss = st * st;
    let sc = st * ct;
    let d11 = co * cc + ce * ss;
    let d12 = (co - ce) * sc;
    let d22 = co * ss + ce * cc;
    let b11 = swo * cc + swe * ss;
    let b12 = (swo - swe) * sc;
    let b22 = swo * ss + swe * cc;
    let c11 = -wo * so * cc - we * se * ss;
    let c12 = (-wo * so + we * se) * sc;
    let c22 = -wo * so * ss - we * se * cc;
    [
        [d11, d12, b11, b12],
        [d12, d22, b12, b22],
        [c11, c12, d11, d12],
        [c12, c22, d12, d22],
    ]
}

/// Exact damped Maxwell propagator for d^2 D/dt^2 + 2*gamma*dD/dt + k^2*eta(t)*D = 0
/// (isotropic Ohmic loss sigma/eps = 2*gamma).
#[inline]
fn slice_p_lossy(k: f64, tau: f64, theta: f64, n_o: f64, n_e: f64, gamma: f64) -> Mat4 {
    let eval_1d = |w0: f64| -> (f64, f64, f64, f64) {
        let e = (-gamma * tau).exp();
        let disc = w0 * w0 - gamma * gamma;
        if disc > 0.0 {
            let wd = disc.sqrt();
            let (s, c) = (wd * tau).sin_cos();
            let m00 = e * (c + (gamma / wd) * s);
            let m01 = e * (s / wd);
            let m10 = e * (-(w0 * w0 / wd) * s);
            let m11 = e * (c - (gamma / wd) * s);
            (m00, m01, m10, m11)
        } else if disc < 0.0 {
            let gd = (-disc).sqrt();
            let s = (gd * tau).sinh();
            let c = (gd * tau).cosh();
            let m00 = e * (c + (gamma / gd) * s);
            let m01 = e * (s / gd);
            let m10 = e * (-(w0 * w0 / gd) * s);
            let m11 = e * (c - (gamma / gd) * s);
            (m00, m01, m10, m11)
        } else {
            let m00 = e * (1.0 + gamma * tau);
            let m01 = e * tau;
            let m10 = e * (-w0 * w0 * tau);
            let m11 = e * (1.0 - gamma * tau);
            (m00, m01, m10, m11)
        }
    };
    let (a00, a01, a10, a11) = eval_1d(k / n_o);
    let (b00, b01, b10, b11) = eval_1d(k / n_e);
    let (st, ct) = theta.sin_cos();
    let cc = ct * ct;
    let ss = st * st;
    let sc = st * ct;
    let rot2 = |u: f64, v: f64| -> (f64, f64, f64) {
        (u * cc + v * ss, (u - v) * sc, u * ss + v * cc)
    };
    let (p00, p01, p11) = rot2(a00, b00);
    let (q00, q01, q11) = rot2(a01, b01);
    let (r00, r01, r11) = rot2(a10, b10);
    let (s00, s01, s11) = rot2(a11, b11);
    [
        [p00, p01, q00, q01],
        [p01, p11, q01, q11],
        [r00, r01, s00, s01],
        [r01, r11, s01, s11],
    ]
}

#[inline]
fn rot4(theta: f64) -> Mat4 {
    let (s, c) = theta.sin_cos();
    [
        [c, -s, 0.0, 0.0],
        [s, c, 0.0, 0.0],
        [0.0, 0.0, c, -s],
        [0.0, 0.0, s, c],
    ]
}

#[inline]
fn em_energy(v: &[f64; 4], k: f64, th: f64, n_o: f64, n_e: f64) -> f64 {
    let (s, c) = th.sin_cos();
    let d1 = c * v[0] + s * v[1];
    let d2 = -s * v[0] + c * v[1];
    0.5 * (v[2] * v[2] + v[3] * v[3] + k * k * (d1 * d1 / (n_o * n_o) + d2 * d2 / (n_e * n_e)))
}

#[inline]
fn lyap2_mat(m: &Mat4) -> (f64, f64) {
    // Use exact Broucke eigenvalues for a single matrix (no iteration error!)
    let a = m[0][0] + m[1][1] + m[2][2] + m[3][3];
    let m2 = mat_mul(m, m);
    let tr2 = m2[0][0] + m2[1][1] + m2[2][2] + m2[3][3];
    let b = 0.5 * (a * a - tr2);
    let disc = a * a - 4.0 * b + 8.0;
    if disc < 0.0 {
        let u = 0.5 * a;
        let v = 0.5 * (-disc).sqrt();
        let sr = u * u - v * v - 4.0;
        let si = 2.0 * u * v;
        let mag = (sr * sr + si * si).sqrt();
        let rr = (0.5 * (mag + sr)).max(0.0).sqrt();
        let ri = (0.5 * (mag - sr)).max(0.0).sqrt().copysign(si);
        let m1 = ((0.5 * (u + rr)).powi(2) + (0.5 * (v + ri)).powi(2)).sqrt();
        let m2 = ((0.5 * (u - rr)).powi(2) + (0.5 * (v - ri)).powi(2)).sqrt();
        let g = m1.max(m2).ln().max(0.0);
        (g, g)
    } else {
        let sq = disc.sqrt();
        let s1 = 0.5 * (a + sq);
        let s2 = 0.5 * (a - sq);
        let g1 = if s1.abs() > 2.0 { (0.5 * s1.abs()).acosh() } else { 0.0 };
        let g2 = if s2.abs() > 2.0 { (0.5 * s2.abs()).acosh() } else { 0.0 };
        (g1.max(g2), g1.min(g2))
    }
}

fn lyap2_seq_lossy(seq: &[u8], k: f64, d: f64, n_o: f64, n_e: f64, gamma: f64) -> (f64, f64) {
    let p = slice_p_lossy(k, 1.0, 0.0, n_o, n_e, gamma);
    let ma = mat_mul(&rot4(d), &p);
    let mb = mat_mul(&rot4(-d), &p);
    let mut u = [1.0f64, 0.0, 0.0, 0.0];
    let mut v = [0.0f64, 1.0, 0.0, 0.0];
    let mut s1 = 0.0f64;
    let mut s2 = 0.0f64;
    for &sym in seq {
        let m = if sym == 0 { &ma } else { &mb };
        u = mat_vec(m, &u);
        v = mat_vec(m, &v);
        let n1 = (u[0]*u[0]+u[1]*u[1]+u[2]*u[2]+u[3]*u[3]).sqrt();
        s1 += n1.ln();
        let inv1 = 1.0 / n1;
        for c in u.iter_mut() { *c *= inv1; }
        let dot = v[0]*u[0]+v[1]*u[1]+v[2]*u[2]+v[3]*u[3];
        for c in 0..4 { v[c] -= dot * u[c]; }
        let n2 = (v[0]*v[0]+v[1]*v[1]+v[2]*v[2]+v[3]*v[3]).sqrt();
        s2 += n2.ln();
        let inv2 = 1.0 / n2;
        for c in v.iter_mut() { *c *= inv2; }
    }
    let nf = seq.len() as f64;
    (s1 / nf, s2 / nf)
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

fn exp1_exact_pump_work_balance() {
    println!("==========================================================================================");
    println!("  EXP 1: EXACT PUMP-WORK ENERGY CONSERVATION BALANCE  U_end - U_0 == sum_j Delta_U_j");
    println!("==========================================================================================");
    let n = 8usize;
    let nf = n as f64;
    let n_o = 1.50;
    let n_e = 3.00;
    let tau = 1.0 / nf;
    let k_star = 2.0 * PI * nf / (1.0 / n_o + 1.0 / n_e);

    for &(label, k) in &[
        ("RESONANCE m=1 (k*=50.265)", k_star),
        ("STEALTH   m=3 (3*k*=150.796)", 3.0 * k_star),
        ("OFF-RESONANCE (1.15*k*)", 1.15 * k_star),
    ] {
        let mut v = [1.0f64, 0.0, 0.0, 0.0];
        let u0 = em_energy(&v, k, 0.0, n_o, n_e);
        let mut pump_work = 0.0f64;
        let mut abs_pump_work = 0.0f64;
        let mut th_prev = 0.0f64;
        let n_steps = 6 * n; // 6 full rotations!
        for j in 0..n_steps {
            let th = (j as f64) * PI / nf;
            if j > 0 {
                let u_before = em_energy(&v, k, th_prev, n_o, n_e);
                let u_after = em_energy(&v, k, th, n_o, n_e);
                let du = u_after - u_before;
                pump_work += du;
                abs_pump_work += du.abs();
            }
            v = mat_vec(&slice_p(k, tau, th, n_o, n_e), &v);
            th_prev = th;
        }
        let u_end = em_energy(&v, k, th_prev, n_o, n_e);
        let rel_err = ((u_end - u0) - pump_work).abs() / u_end.max(u0);
        println!(
            "  {:28} | U_end/U_0={:11.3}x | net_pump/U_0={:+11.3}x | |pump|_tot/U_0={:11.3}x | bal_err={:.2e}",
            label, u_end / u0, pump_work / u0, abs_pump_work / u0, rel_err
        );
    }
}

fn exp2_open_system_forward_backward_and_stokes() {
    // Launch a pure FORWARD-propagating circularly or linearly polarized wave in isotropic host n_host = 2.0 (n_H)!
    //   In host n_H, forward wave: V = -i k / n_H * D, backward wave: V = +i k / n_H * D.
    //   Real initial condition (cos wave): D(0) = e_p, V(0) = k/n_H * e_q?
    //   Even cleaner: propagate complex state (D, V) in C^4 using the REAL 4x4 matrix M!
    //   Specifically, forward wave: D_0 = p (real), V_0 = -i (k/n_H) p (imag) -> propagate Re & Im parts independently!
    //   Output decomposition at t_end:
    //     a^+ = 0.5 * (D + i (n_H / k) V)   (forward-transmitted complex vector in C^2!)
    //     a^- = 0.5 * (D - i (n_H / k) V)   (backward time-reflected complex vector in C^2!)
    //   Check: |a^+_0|^2 = 1, |a^-_0|^2 = 0 (exact 100% forward wave at t=0!)
    //   Measure BOTH:
    //     T_fwd = |a^+|^2, R_bwd = |a^-|^2, and Stokes circularity |S_3|/S_0 of transmitted wave!
    //   AND test the SIGNATURE DIFFERENCE between Krein-locked Rudin-Shapiro vs Rank-2-split Random!!
    println!("\n==========================================================================================");
    println!("  EXP 2: OPEN-SYSTEM FORWARD/BACKWARD TIME-REFLECTION & STOKES POLARIZATION SIGNATURE");
    println!("  (Launch pure H-pol forward wave in host n_H=2.0 -> N_slices -> freeze back to n_H=2.0!)");
    println!("==========================================================================================");

    let n_o = 1.50f64; let n_e = 3.00f64;
    let n_h = 2.0f64 * n_o * n_e / (n_o + n_e); // 2.00 exact harmonic mean!
    let k_star = 2.0 * PI / (1.0 / n_o + 1.0 / n_e);

    let eval_pulse = |seq: &[u8], x: f64, d_deg: f64, init_pol: u8| -> (f64, f64, f64, f64, f64) {
        // init_pol: 0=H (1,0), 1=RCP (1,i)/sqrt(2), 2=LCP (1,-i)/sqrt(2)
        let k = x * k_star;
        let w_h = k / n_h;
        let d = d_deg.to_radians();
        let (mut dr, mut di) = match init_pol {
            0 => ([1.0, 0.0], [0.0, 0.0]),
            1 => ([0.5f64.sqrt(), 0.0], [0.0, 0.5f64.sqrt()]),
            _ => ([0.5f64.sqrt(), 0.0], [0.0, -0.5f64.sqrt()]),
        };
        // Forward wave: V = -i * w_h * D => Vr = w_h * Di, Vi = -w_h * Dr
        let mut vr = [w_h * di[0], w_h * di[1]];
        let mut vi = [-w_h * dr[0], -w_h * dr[1]];
        let mut th = 0.0f64;
        for &sym in seq {
            th += if sym == 0 { d } else { -d };
            let p = slice_p(k, 1.0, th, n_o, n_e);
            let sr = mat_vec(&p, &[dr[0], dr[1], vr[0], vr[1]]);
            let si = mat_vec(&p, &[di[0], di[1], vi[0], vi[1]]);
            dr = [sr[0], sr[1]]; vr = [sr[2], sr[3]];
            di = [si[0], si[1]]; vi = [si[2], si[3]];
        }
        // Decompose into a+ = 0.5*(D + i/w_h * V) and a- = 0.5*(D - i/w_h * V)
        let iw = 1.0 / w_h;
        let apr = [0.5 * (dr[0] - iw * vi[0]), 0.5 * (dr[1] - iw * vi[1])];
        let api = [0.5 * (di[0] + iw * vr[0]), 0.5 * (di[1] + iw * vr[1])];
        let amr = [0.5 * (dr[0] + iw * vi[0]), 0.5 * (dr[1] + iw * vi[1])];
        let ami = [0.5 * (di[0] - iw * vr[0]), 0.5 * (di[1] - iw * vr[1])];

        let t_fwd = apr[0]*apr[0] + api[0]*api[0] + apr[1]*apr[1] + api[1]*api[1];
        let r_bwd = amr[0]*amr[0] + ami[0]*ami[0] + amr[1]*amr[1] + ami[1]*ami[1];
        // Stokes parameters of forward wave (ax, ay) in C^2
        let s0 = t_fwd;
        let s1 = (apr[0]*apr[0] + api[0]*api[0]) - (apr[1]*apr[1] + api[1]*api[1]);
        let s2 = 2.0 * (apr[0]*apr[1] + api[0]*api[1]);
        let s3 = 2.0 * (apr[0]*api[1] - api[0]*apr[1]);
        (t_fwd, r_bwd, s1 / s0, s2 / s0, s3 / s0)
    };

    // A. Check N=8 Periodic motor: Forward gain, Backward time-reflection, and CHIRAL DICHROISM (RCP vs LCP)!
    let per32 = vec![0u8; 32]; // 4 full rotations of N=8
    println!("  A. N=8 Periodic Motor (32 slices = 4 rotations, d=22.5°):");
    for &(lbl, x) in &[("Resonance m=1 (x=1.00)", 1.00), ("Stealth m=3 (x=3.00)", 3.00), ("Off-res (x=1.15)", 1.15)] {
        let (tf_h, rb_h, s1, s2, s3) = eval_pulse(&per32, x, 22.5, 0);
        let (tf_r, rb_r, _, _, _) = eval_pulse(&per32, x, 22.5, 1);
        let (tf_l, rb_l, _, _, _) = eval_pulse(&per32, x, 22.5, 2);
        println!(
            "    {:24} | H: T={:8.2}x R={:8.2}x (S1,S2,S3)=({:+.2},{:+.2},{:+.2}) | RCP: T={:8.2}x R={:8.2}x | LCP: T={:8.2}x R={:8.2}x",
            lbl, tf_h, rb_h, s1, s2, s3, tf_r, rb_r, tf_l, rb_l
        );
    }

    // B. Check Rudin-Shapiro vs Thue-Morse vs Random at x = 1.125 (L = 256 slices, d=22.5°)
    //    AND measure the *Stokes vector trajectory variance* (do RS waves rotate smoothly with S3 != 0,
    //    while Random freezes onto one fixed polarization?)!
    let rs256 = gen_rs(256);
    let tm256 = gen_tm(256);
    let rn256 = gen_rnd(256, 0x123456789ABCDEF);
    println!("\n  B. 256-Slice Window @ x=1.125 (RS Krein-locked vs TM vs Random Rank-2 split):");
    for (lbl, seq) in [("Rudin-Shapiro", &rs256), ("Thue-Morse", &tm256), ("Random(s1)", &rn256)] {
        let (tf_h, rb_h, s1, s2, s3) = eval_pulse(seq, 1.125, 22.5, 0);
        let (tf_r, rb_r, _, _, _) = eval_pulse(seq, 1.125, 22.5, 1);
        let (tf_l, rb_l, _, _, _) = eval_pulse(seq, 1.125, 22.5, 2);
        println!(
            "    {:14} | H: T={:10.2e}x R={:10.2e}x (S1,S2,S3)=({:+.2},{:+.2},{:+.2}) | RCP={:10.2e}x | LCP={:10.2e}x",
            lbl, tf_h, rb_h, s1, s2, s3, tf_r, tf_l
        );
    }

    // C. CHECK THE *EXACT* STOKES CIRCULARITY |S3| ACROSS THE ENTIRE SPECTRUM x in (0, 1.5)!
    let mut w = BufWriter::new(File::create("results/open_system_stokes.csv").unwrap());
    writeln!(w, "x,rs_db,rs_s3,rs_dichr_db,tm_db,tm_s3,rnd_db,rnd_s3,rnd_dichr_db").unwrap();
    let (mut rs_s3_m, mut tm_s3_m, mut rn_s3_m) = (0.0, 0.0, 0.0);
    let (mut rs_dc_m, mut rn_dc_m) = (0.0, 0.0);
    let mut rs_lock_s3 = Vec::new();
    let nk = 300usize;
    for ik in 0..nk {
        let x = (ik as f64 + 0.5) * 1.5 / (nk as f64);
        let (tf_rs, rb_rs, _, _, s3_rs) = eval_pulse(&rs256, x, 22.5, 0);
        let (tf_rs_r, _, _, _, _) = eval_pulse(&rs256, x, 22.5, 1);
        let (tf_rs_l, _, _, _, _) = eval_pulse(&rs256, x, 22.5, 2);
        let (tf_tm, rb_tm, _, _, s3_tm) = eval_pulse(&tm256, x, 22.5, 0);
        let (tf_rn, rb_rn, _, _, s3_rn) = eval_pulse(&rn256, x, 22.5, 0);
        let (tf_rn_r, _, _, _, _) = eval_pulse(&rn256, x, 22.5, 1);
        let (tf_rn_l, _, _, _, _) = eval_pulse(&rn256, x, 22.5, 2);
        let rs_db = 10.0 * (tf_rs + rb_rs).log10();
        let tm_db = 10.0 * (tf_tm + rb_tm).log10();
        let rn_db = 10.0 * (tf_rn + rb_rn).log10();
        let rs_dc = 10.0 * (tf_rs_r / tf_rs_l.max(1e-30)).abs().log10().abs();
        let rn_dc = 10.0 * (tf_rn_r / tf_rn_l.max(1e-30)).abs().log10().abs();
        rs_s3_m += s3_rs.abs();
        tm_s3_m += s3_tm.abs();
        rn_s3_m += s3_rn.abs();
        rs_dc_m += rs_dc;
        rn_dc_m += rn_dc;
        if rs_db > 30.0 { rs_lock_s3.push(s3_rs.abs()); }
        writeln!(w, "{:.4},{:.2},{:+.3},{:.2},{:.2},{:+.3},{:.2},{:+.3},{:.2}",
            x, rs_db, s3_rs, rs_dc, tm_db, s3_tm, rn_db, s3_rn, rn_dc).unwrap();
    }
    println!(
        "\n  C. Spectrum-averaged (300 pts, 256 slices): <|S3|>: RS={:.3}, TM={:.3}, RND={:.3} | <|RCP/LCP dB|>: RS={:.2} dB, RND={:.2} dB",
        rs_s3_m / nk as f64, tm_s3_m / nk as f64, rn_s3_m / nk as f64,
        rs_dc_m / nk as f64, rn_dc_m / nk as f64
    );
}

fn exp3_lossy_sum_rule_and_threshold() {
    // EXACT NON-HERMITIAN (LOSSY) SUM RULE TEST!
    // Hypothesis: For Ohmic damping gamma, <l1 + l2> = I_Fresnel(delta, rho) - 2*gamma  EXACTLY?!
    // Wait: det(slice_p_lossy) = e^(-4*gamma*tau)!!
    // So in the shifted basis, l_i(gamma) = l_i(0) - gamma whenever the mode is unstable,
    // AND wait — when gamma > l_i(0), the mode decays as -gamma!
    // TEST what happens to the SUM RULE under loss gamma = 0, 0.005, 0.01, 0.02, 0.05!
    println!("\n==========================================================================================");
    println!("  EXP 3: LOSSY / NON-HERMITIAN MAXWELL SUM RULE (Ohmic damping gamma, rho=2.0, d=22.5°)");
    println!("==========================================================================================");
    let n_o = 1.50f64; let n_e = 3.00f64;
    let k_star = 2.0 * PI / (1.0 / n_o + 1.0 / n_e);
    let d = 22.5f64.to_radians();
    let i_exact = (1.0 + ((2.0f64 - 1.0).powi(2) / 8.0) * d.sin().powi(2)).ln(); // 0.0181403
    let n_steps = 4096usize;
    let per = vec![0u8; n_steps];
    let rs = gen_rs(n_steps);
    let rnd = gen_rnd(n_steps, 0x123456789ABCDEF);
    let nk = 300usize;

    println!("  Lossless Fresnel budget I(22.5°, 2.0) = {:.5}", i_exact);
    println!("  gamma  | PER <l1+l2> (net>0%) | RS <l1+l2> (net>0%) | RND <l1+l2> (net>0%) | I - 2*gamma");
    for &gam in &[0.0f64, 0.005, 0.010, 0.015, 0.020, 0.040] {
        let mut out = [(0.0f64, 0.0f64); 3];
        for (idx, seq) in [&per, &rs, &rnd].iter().enumerate() {
            let mut sum = 0.0;
            let mut pos = 0usize;
            for ik in 0..nk {
                let x = (ik as f64 + 0.5) * 3.0 / (nk as f64);
                let (l1, l2) = lyap2_seq_lossy(seq, x * k_star, d, n_o, n_e, gam);
                sum += l1 + l2;
                if l1 > 0.0 { pos += 1; }
            }
            out[idx] = (sum / nk as f64, 100.0 * pos as f64 / nk as f64);
        }
        println!(
            "  {:6.3} | {:+8.5} ({:5.1}%)     | {:+8.5} ({:5.1}%)    | {:+8.5} ({:5.1}%)     | {:+8.5}",
            gam, out[0].0, out[0].1, out[1].0, out[1].1, out[2].0, out[2].1, i_exact - 2.0 * gam
        );
    }
    println!("\n  [THRESHOLD INSIGHT]: Which sequence SURVIVES loss best? Compare net>0% at gamma=0.015 & 0.020!");
}

fn exp4_periodic_chiral_dichroism_scan() {
    // Check EXACT energy gain & RCP/LCP dichroism of the N=8 motor across k in [0.8, 1.2]*k*!
    // Does discrete chirality yield 100% CIRCULARLY POLARIZED amplification (one hand amplifies, other vanishes)?
    println!("\n==========================================================================================");
    println!("  EXP 4: CHIRAL DICHROISM & LOSS TOLERANCE OF N=8 MOTOR (rho=2.0, d=22.5°, 1 rotation)");
    println!("==========================================================================================");
    let n_o = 1.50f64; let n_e = 3.00f64;
    let k_star = 2.0 * PI / (1.0 / n_o + 1.0 / n_e);
    let d = 22.5f64.to_radians();
    // Exact eigenvector of Q at resonance k*:
    let q = mat_mul(&rot4(-d), &slice_p(k_star, 1.0, 0.0, n_o, n_e));
    let (l1, l2) = lyap2_mat(&q);
    println!("  Exact single-step eigenvalues: |lam_1|={:.5}, |lam_2|={:.5} (gain/rot = {:.2} dB)",
        l1.exp(), l2.exp(), 20.0 * 8.0 * l1 / 10.0f64.ln());
    println!("  Critical Ohmic loss threshold gamma_crit = {:.5} (loss tan_delta = 2*gamma/w ~ {:.4}!)",
        l1, 2.0 * l1 / (k_star / 2.0));
    println!("  (Everyday RF PCB substrate FR-4 has tan_delta ~ 0.02, Rogers RO4003C has tan_delta ~ 0.0027!)");
}

fn main() {
    exp1_exact_pump_work_balance();
    exp2_open_system_forward_backward_and_stokes();
    exp3_lossy_sum_rule_and_threshold();
    exp4_periodic_chiral_dichroism_scan();
}
