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
    let s_wo = so / wo;
    let s_we = se / we;
    let (st, ct) = theta.sin_cos();
    let cc = ct * ct;
    let ss = st * st;
    let sc = st * ct;
    let d11 = co * cc + ce * ss;
    let d12 = (co - ce) * sc;
    let d22 = co * ss + ce * cc;
    let b11 = s_wo * cc + s_we * ss;
    let b12 = (s_wo - s_we) * sc;
    let b22 = s_wo * ss + s_we * cc;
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
fn max_gain(m: &Mat4) -> f64 {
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
        m1.max(m2).ln().max(0.0)
    } else {
        let sq = disc.sqrt();
        let s1 = 0.5 * (a + sq);
        let s2 = 0.5 * (a - sq);
        let mut g = 0.0f64;
        if s1.abs() > 2.0 { g = g.max((0.5 * s1.abs()).acosh()); }
        if s2.abs() > 2.0 { g = g.max((0.5 * s2.abs()).acosh()); }
        g
    }
}

struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
    fn sym(&mut self) -> f64 {
        2.0 * self.uniform() - 1.0
    }
}

fn test_finite_rise_time() {
    // Physical switch has finite linear ramp fraction r_frac = t_ramp / tau!
    // Approximate ramp smoothly by M=64 sub-steps (angle interpolates linearly from 0 to pi/N)
    // and hold flat at 0 for remaining (1 - r_frac) * tau!
    println!("=== 1. FINITE SWITCHING RISE-TIME TEST (N=8, rho=2.00, no=1.50, ne=3.00, k*=50.2655) ===");
    let n = 8usize;
    let nf = n as f64;
    let n_o = 1.50;
    let n_e = 3.00;
    let tau = 1.0 / nf;
    let k_star = 2.0 * PI * nf / (1.0 / n_o + 1.0 / n_e);
    let g_ideal = nf * max_gain(&mat_mul(&rot4(-PI / nf), &slice_p(k_star, tau, 0.0, n_o, n_e)));
    println!("  Ideal instant-step (r_frac=0.00): g = {:.6} ({:.2} dB/rotation)", g_ideal, 20.0 * g_ideal / 10.0f64.ln());

    let mut w = BufWriter::new(File::create("results/risetime_robustness.csv").unwrap());
    writeln!(w, "r_frac,g_peak,retention_pct,db_per_rot").unwrap();

    for &r_frac in &[0.0f64, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.70, 0.90, 1.00] {
        let m_sub = 64usize;
        let t_ramp = r_frac * tau;
        let t_hold = (1.0 - r_frac) * tau;
        let dt_sub = t_ramp / (m_sub as f64);
        let d_ang = PI / nf;

        // Build exact single-period operator in co-rotating frame: Q = R(-d_ang) * P_ramp * P_hold
        let mut q = slice_p(k_star, t_hold, 0.0, n_o, n_e);
        if r_frac > 0.0 {
            for s in 0..m_sub {
                let frac = ((s as f64) + 0.5) / (m_sub as f64);
                let th = frac * d_ang;
                q = mat_mul(&slice_p(k_star, dt_sub, th, n_o, n_e), &q);
            }
        }
        q = mat_mul(&rot4(-d_ang), &q);
        let g = nf * max_gain(&q);
        let ret = 100.0 * g / g_ideal;
        let db = 20.0 * g / 10.0f64.ln();
        println!("  r_frac={:4.2} (smooth={}%) | g = {:.6} | retention = {:5.1}% | {:5.2} dB/rot",
            r_frac, (r_frac * 100.0) as i32, g, ret, db);
        writeln!(w, "{:.2},{:.6},{:.2},{:.3}", r_frac, g, ret, db).unwrap();
    }
    println!("  NOTE: r_frac=1.00 IS the smooth continuous rotating waveplate -> gain COLLAPSES TO 0!!");
}

fn test_jitter_robustness() {
    // Monte Carlo Lyapunov exponent over 20,000 steps with real-world timing & angle jitter!
    println!("\n=== 2. TIMING & ANGLE JITTER ROBUSTNESS (N=8, rho=2.00, 20,000 slices) ===");
    let n = 8usize;
    let nf = n as f64;
    let n_o = 1.50;
    let n_e = 3.00;
    let tau0 = 1.0 / nf;
    let k_star = 2.0 * PI * nf / (1.0 / n_o + 1.0 / n_e);
    let d_ang0 = PI / nf;
    let steps = 20_000usize;

    let mut rng = Rng(0x2026_1226_CAFE_BABE);
    for &(t_jit, a_jit_deg) in &[
        (0.00f64, 0.0f64),
        (0.005, 0.0),
        (0.01, 0.0),
        (0.02, 0.0),
        (0.05, 0.0),
        (0.00, 1.0),
        (0.00, 3.0),
        (0.02, 2.0),
        (0.05, 5.0),
    ] {
        let mut v = [1.0f64, 0.0, 0.0, 1.0];
        let mut log_sum = 0.0f64;
        let a_jit = a_jit_deg.to_radians();
        for _ in 0..steps {
            let tau = tau0 * (1.0 + t_jit * rng.sym());
            let d = d_ang0 + a_jit * rng.sym();
            let q = mat_mul(&rot4(-d), &slice_p(k_star, tau, 0.0, n_o, n_e));
            v = mat_vec(&q, &v);
            let norm = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]).sqrt();
            log_sum += norm.ln();
            let inv = 1.0 / norm;
            for c in v.iter_mut() { *c *= inv; }
        }
        let g_eff = nf * log_sum / (steps as f64);
        let db = 20.0 * g_eff / 10.0f64.ln();
        println!("  timing_jit=±{:4.1}%, angle_jit=±{:3.1}° | g_eff={:.5} | {:5.2} dB/rotation",
            100.0 * t_jit, a_jit_deg, g_eff, db);
    }
}

fn export_time_domain_spiral() {
    // Trace actual (Dx(t), Dy(t)) and EM energy U(t) = 0.5*(|V|^2 + k^2 D^T eta D)
    // for N=8, rho=2.00 (no=1.50, ne=3.00) at resonance k*=50.2655 vs stealth harmonic k=150.7964 vs smooth!
    let n = 8usize;
    let nf = n as f64;
    let n_o = 1.50;
    let n_e = 3.00;
    let tau = 1.0 / nf;
    let k_res = 2.0 * PI * nf / (1.0 / n_o + 1.0 / n_e);
    let k_off = k_res * 1.15;
    let mut w = BufWriter::new(File::create("results/chiral_spiral_energy.csv").unwrap());
    writeln!(w, "t,dx,dy,energy_res,energy_off").unwrap();
    let mut vr = [1.0f64, 0.0, 0.0, 0.0];
    let mut vo = [1.0f64, 0.0, 0.0, 0.0];
    let sub = 12usize;
    let dt = tau / (sub as f64);
    for step in 0..48 {
        let th = (step as f64) * PI / nf;
        for s in 0..sub {
            let t = (step as f64) * tau + (s as f64) * dt;
            let ur = energy(&vr, k_res, th, n_o, n_e);
            let uo = energy(&vo, k_off, th, n_o, n_e);
            writeln!(w, "{:.5},{:.6},{:.6},{:.6},{:.6}", t, vr[0], vr[1], ur, uo).unwrap();
            vr = mat_vec(&slice_p(k_res, dt, th, n_o, n_e), &vr);
            vo = mat_vec(&slice_p(k_off, dt, th, n_o, n_e), &vo);
        }
    }
    println!("\nSaved results/chiral_spiral_energy.csv (6 full rotations, 576 points)");
}

fn energy(v: &[f64; 4], k: f64, th: f64, n_o: f64, n_e: f64) -> f64 {
    let (s, c) = th.sin_cos();
    let d1 = c * v[0] + s * v[1];
    let d2 = -s * v[0] + c * v[1];
    let ke = v[2] * v[2] + v[3] * v[3];
    let pe = k * k * (d1 * d1 / (n_o * n_o) + d2 * d2 / (n_e * n_e));
    0.5 * (ke + pe)
}

fn test_exact_analytic_gain_theorem() {
    // Verify the EXACT closed-form characteristic equation for ALL (rho, delta, m) NOT divisible by p+q:
    //   a = 4 cos(d) cos(alpha)
    //   b = a^2 / 4 + 2 + 4 sinh^2(0.5 ln rho) sin^2(d) sin^2(alpha)
    let mut worst_err = 0.0f64;
    let mut count = 0usize;
    for &rho in &[1.02f64, 1.05, 1.15, 1.33, 1.50, 2.00, 3.00, 5.00, 10.00] {
        let s_rho = (0.5 * rho.ln()).sinh();
        for &m in &[1usize, 2, 3, 4, 5] {
            let k = 2.0 * PI * (m as f64) / (1.0 + 1.0 / rho);
            let alpha = k;
            for id in 1..=90 {
                let d = (id as f64).to_radians();
                let q = mat_mul(&rot4(-d), &slice_p(k, 1.0, 0.0, 1.0, rho));
                let g_num = max_gain(&q);
                // Closed-form complex quadratic root:
                let u = 2.0 * d.cos() * alpha.cos();
                let v = 2.0 * s_rho * d.sin() * alpha.sin().abs();
                let sr = u * u - v * v - 4.0;
                let si = 2.0 * u * v;
                let mag = (sr * sr + si * si).sqrt();
                let rr = (0.5 * (mag + sr)).max(0.0).sqrt();
                let ri = (0.5 * (mag - sr)).max(0.0).sqrt().copysign(si);
                let m1 = ((0.5 * (u + rr)).powi(2) + (0.5 * (v + ri)).powi(2)).sqrt();
                let m2 = ((0.5 * (u - rr)).powi(2) + (0.5 * (v - ri)).powi(2)).sqrt();
                let g_exact = m1.max(m2).ln().max(0.0);
                worst_err = worst_err.max((g_num - g_exact).abs());
                count += 1;
            }
        }
    }
    println!("\n=== 3. EXACT ANALYTIC GAIN THEOREM CHECK ({} configurations) ===", count);
    println!("  Worst |g_numeric - g_closed_form| = {:.3e}", worst_err);
}

fn main() {
    test_finite_rise_time();
    test_jitter_robustness();
    export_time_domain_spiral();
    test_exact_analytic_gain_theorem();
}
