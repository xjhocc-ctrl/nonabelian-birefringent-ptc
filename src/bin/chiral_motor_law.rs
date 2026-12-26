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
fn slice_p(k: f64, tau: f64, n_o: f64, n_e: f64) -> Mat4 {
    let wo = k / n_o;
    let we = k / n_e;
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
    [
        [c, -s, 0.0, 0.0],
        [s, c, 0.0, 0.0],
        [0.0, 0.0, c, -s],
        [0.0, 0.0, s, c],
    ]
}

#[inline]
fn analyze(m: &Mat4) -> (u8, f64, f64, f64) {
    // Returns (kind, gain, phi_deg, disc)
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
        let l1r = 0.5 * (u + rr);
        let l1i = 0.5 * (v + ri);
        let l2r = 0.5 * (u - rr);
        let l2i = 0.5 * (v - ri);
        let m1 = (l1r * l1r + l1i * l1i).sqrt();
        let m2 = (l2r * l2r + l2i * l2i).sqrt();
        let (mx, phi) = if m1 >= m2 {
            (m1, l1i.atan2(l1r).abs())
        } else {
            (m2, l2i.atan2(l2r).abs())
        };
        (3, mx.ln().max(0.0), phi.to_degrees(), disc)
    } else {
        let sq = disc.sqrt();
        let s1 = 0.5 * (a + sq);
        let s2 = 0.5 * (a - sq);
        let o1 = s1.abs() > 2.0;
        let o2 = s2.abs() > 2.0;
        let kind = match (o1, o2) {
            (false, false) => 0,
            (true, true) => 2,
            _ => 1,
        };
        let mut g = 0.0f64;
        if o1 {
            g = g.max((0.5 * s1.abs()).acosh());
        }
        if o2 {
            g = g.max((0.5 * s2.abs()).acosh());
        }
        (kind, g, 0.0, disc)
    }
}

/// Evaluate exact single-step gain per full rotation period T=1:
/// g_N(k) = N * ln|lambda_max(R(-pi/N) * P(1/N, 0))|.
#[inline]
fn g_single_step(k: f64, n: usize, n_o: f64, n_e: f64) -> (u8, f64, f64) {
    let nf = n as f64;
    let q = mat_mul(&rot4(-PI / nf), &slice_p(k, 1.0 / nf, n_o, n_e));
    let (kind, g_step, phi, _) = analyze(&q);
    (kind, nf * g_step, phi)
}

fn test_exact_limit_formula() {
    println!("=== 1. EXACT CONVERGENCE OF g_N(k*_N) -> g_inf = pi * sinh(0.5 * ln(rho)) ===");
    for &rho in &[1.05f64, 1.20, 1.50, 2.00, 3.00, 4.00] {
        let n_o = 1.50;
        let n_e = n_o * rho;
        let g_pred = PI * (0.5 * rho.ln()).sinh();
        let inv_sum = 1.0 / n_o + 1.0 / n_e;
        println!(
            "\n  rho = {:.2} | ne={:.3} | ANALYTIC g_inf = {:.6} (energy/T = {:.3}x)",
            rho,
            n_e,
            g_pred,
            (2.0 * g_pred).exp()
        );
        for &n in &[3usize, 4, 8, 16, 64, 256, 1024, 4096] {
            let k_star = 2.0 * PI * (n as f64) / inv_sum;
            // Refine peak slightly around k_star
            let (kind, g0, phi0) = g_single_step(k_star, n, n_o, n_e);
            // Measure FULL bandwidth dk (where g > 0) around k_star!
            let mut dk_hi = 0.0;
            let mut dk_lo = 0.0;
            let step = (k_star * 0.01 / (n as f64)).max(1e-7);
            for s in 1..2000 {
                let d = (s as f64) * step;
                if g_single_step(k_star + d, n, n_o, n_e).1 > 1e-6 {
                    dk_hi = d;
                } else {
                    break;
                }
            }
            for s in 1..2000 {
                let d = (s as f64) * step;
                if g_single_step(k_star - d, n, n_o, n_e).1 > 1e-6 {
                    dk_lo = d;
                } else {
                    break;
                }
            }
            let bw = dk_hi + dk_lo;
            let q_factor = k_star / bw.max(1e-15);
            println!(
                "    N={:4} | k*={:10.3} | kind={} | g_N={:.6} | ratio={:.6} | phi={:6.2}° | BW={:.5} | Q={:8.1}",
                n, k_star, kind, g0, g0 / g_pred, phi0, bw, q_factor
            );
        }
    }
}

fn test_all_harmonics_comb() {
    // Check ALL aliasing harmonics m = 1, 2, 3, 4, 5 AND difference/self harmonics:
    //   wo*tau + we*tau = 2*pi*m  (sum-frequency Krein!)
    //   wo*tau = pi*m, we*tau = pi*m (self-frequency!)
    //   |wo - we|*tau = 2*pi*m (difference-frequency!)
    println!("\n=== 2. FULL HARMONIC COMB FOR N = 8, rho = 2.00 (no=1.50, ne=3.00) ===");
    let n = 8usize;
    let nf = n as f64;
    let n_o = 1.50f64;
    let n_e = 3.00f64;
    let inv_sum = 1.0 / n_o + 1.0 / n_e;
    let inv_diff = (1.0 / n_o - 1.0 / n_e).abs();
    println!("  Check m=1..6 SUM-FREQ (wo+we)*tau = 2*pi*m:");
    for m in 1..=6 {
        let k_m = 2.0 * PI * (m as f64) * nf / inv_sum;
        let (kind, g, phi) = g_single_step(k_m, n, n_o, n_e);
        println!("    m={}: k={:7.3} | kind={} | g={:.6} | phi={:.2}°", m, k_m, kind, g, phi);
    }
    println!("  Check m=1..4 HALF-SUM (wo+we)*tau = pi*(2m-1):");
    for m in 1..=4 {
        let k_m = PI * (2 * m - 1) as f64 * nf / inv_sum;
        let (kind, g, phi) = g_single_step(k_m, n, n_o, n_e);
        println!("    2m-1={}: k={:7.3} | kind={} | g={:.6} | phi={:.2}°", 2 * m - 1, k_m, kind, g, phi);
    }
    println!("  Check m=1..4 DIFF-FREQ |wo-we|*tau = 2*pi*m:");
    for m in 1..=4 {
        let k_m = 2.0 * PI * (m as f64) * nf / inv_diff;
        let (kind, g, phi) = g_single_step(k_m, n, n_o, n_e);
        println!("    m={}: k={:7.3} | kind={} | g={:.6} | phi={:.2}°", m, k_m, kind, g, phi);
    }
}

fn test_general_step_angle_and_ratio() {
    // WAIT: What if each step rotates by ARBITRARY angle delta = alpha * pi/N (say, 1/N vs 2/N vs 3/N, or irrational golden-angle 137.508°!)?
    // Analytic prediction for arbitrary step angle delta at wo*tau + we*tau = 2*pi*m:
    //   g_step(delta) = |sin(delta)| * sinh(0.5 * ln(rho))   OR   |delta| * sinh(...)??
    // LET'S TEST IT!!
    println!("\n=== 3. EXACT STEP-ANGLE LAW g_step(delta) vs sin(delta) & sinh(0.5*ln(rho)) ===");
    let n_o = 1.50f64;
    let n_e = 3.00f64; // rho = 2.00
    let s_rho = (0.5 * 2.0f64.ln()).sinh(); // 0.353553...
    let inv_sum = 1.0 / n_o + 1.0 / n_e;
    let tau = 1.0; // arbitrary tau=1
    let k_star = 2.0 * PI / inv_sum; // exact sum-frequency: wo*tau + we*tau = 2*pi!
    println!("  rho=2.00, sinh(0.5*ln(rho))={:.6} | k*={:.6}", s_rho, k_star);
    println!("  delta_deg | g_step   | pred=sin(d)*s_rho | ratio_sin | pred=d*s_rho | ratio_d | kind | phi_deg");
    for &d_deg in &[0.1f64, 1.0, 5.0, 15.0, 30.0, 45.0, 60.0, 75.0, 85.0, 90.0] {
        let d = d_deg.to_radians();
        let q = mat_mul(&rot4(-d), &slice_p(k_star, tau, n_o, n_e));
        let (kind, g, phi, _) = analyze(&q);
        let p_sin = d.sin().abs() * s_rho;
        let p_d = d.abs() * s_rho;
        println!(
            "  {:8.2}° | {:8.6} | {:17.6} | {:9.5} | {:12.6} | {:7.5} |    {} | {:7.2}°",
            d_deg, g, p_sin, g / p_sin, p_d, g / p_d, kind, phi
        );
    }

    // ALSO TEST m = 1, 2, 3, ... for delta = 30° and CHECK the EXACT analytical closed-form tr(Q) and b(Q)!!
    println!("\n=== 4. CHECKING EXACT m=1 vs m=2 vs ODD-m WITH tau=1, delta=30°, rho=2.00 ===");
    let d = 30f64.to_radians();
    for m in 1..=5 {
        let k_m = (m as f64) * 2.0 * PI / inv_sum;
        let q = mat_mul(&rot4(-d), &slice_p(k_m, tau, n_o, n_e));
        let (kind, g, phi, _) = analyze(&q);
        println!("  m={}: k={:7.3} | wo*tau={:.3} | we*tau={:.3} | kind={} | g_step={:.6} | phi={:.2}°",
            m, k_m, k_m / n_o, k_m / n_e, kind, g, phi);
    }
    println!("\n  WAIT! Test EXACT RATIO g(delta=90°, wo*tau+we*tau=2*pi) vs sinh(0.5*ln(rho)) across rho!");
    for &rho in &[1.05f64, 1.25, 1.50, 2.00, 3.00, 5.00, 10.0] {
        let no = 1.0;
        let ne = rho;
        let ks = 2.0 * PI / (1.0 / no + 1.0 / ne);
        let q = mat_mul(&rot4(-PI / 2.0), &slice_p(ks, 1.0, no, ne));
        let (kind, g, phi, _) = analyze(&q);
        let s = (0.5 * rho.ln()).sinh();
        let exact_asinh = s.asinh(); // WAIT! CHECK arsinh(sin(delta)*sinh(0.5*ln(rho)))!!
        println!("  rho={:5.2} | g_90={:.6} | sinh={:.6} | asinh(sinh)={:.6} | 2*g/ln(rho)={:.6} | kind={} | phi={:.2}°",
            rho, g, s, exact_asinh, 2.0 * g / rho.ln(), kind, phi);
    }
}

fn export_bandwidth_and_limit_csv() {
    // Save exact spectrum around k = 6.283185 * N (rescaled x = k / N) for N=3,4,6,8,16,64!
    let mut w = BufWriter::new(File::create("results/chiral_q_collapse.csv").unwrap());
    writeln!(w, "x,N,g_N,kind").unwrap();
    let n_o = 1.50f64;
    let n_e = 3.00f64;
    for &n in &[3usize, 4, 6, 8, 16, 64] {
        for i in 0..=400 {
            let x = 5.0 + (i as f64) * 2.5 / 400.0;
            let k = x * (n as f64);
            let (kind, g, _) = g_single_step(k, n, n_o, n_e);
            writeln!(w, "{:.5},{},{:.6},{}", x, n, g, kind).unwrap();
        }
    }
}

fn main() {
    test_exact_limit_formula();
    test_all_harmonics_comb();
    test_general_step_angle_and_ratio();
    export_bandwidth_and_limit_csv();
}
