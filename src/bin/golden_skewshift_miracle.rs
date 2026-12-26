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
fn slice_p4_scaled(k: f64, tau: f64, n_o: f64, n_e: f64) -> Mat4 {
    let wo = k / n_o; let we = k / n_e;
    let (so, co) = (wo * tau).sin_cos();
    let (se, ce) = (we * tau).sin_cos();
    [
        [co, 0.0, so * n_o, 0.0],
        [0.0, ce, 0.0, se * n_e],
        [-so / n_o, 0.0, co, 0.0],
        [0.0, -se / n_e, 0.0, ce],
    ]
}

#[inline]
fn rot4(theta: f64) -> Mat4 {
    let (s, c) = theta.sin_cos();
    [[c,-s,0.,0.],[s,c,0.,0.],[0.,0.,c,-s],[0.,0.,s,c]]
}

#[inline]
fn lyap2_skew(n_steps: usize, alpha_slope: f64, k: f64, n_o: f64, n_e: f64) -> (f64, f64) {
    let p = slice_p4_scaled(k, 1.0, n_o, n_e);
    let mut u = [1.0f64, 0.0, 0.0, 0.0];
    let mut v = [0.0f64, 1.0, 0.0, 0.0];
    let mut s1 = 0.0; let mut s2 = 0.0;
    for j in 0..n_steps {
        let th = PI * ((alpha_slope * (j as f64)).fract());
        let (st, ct) = th.sin_cos();
        // Fast inline m = rot4(th) * p:
        let pu0 = p[0][0]*u[0] + p[0][2]*u[2];
        let pu1 = p[1][1]*u[1] + p[1][3]*u[3];
        let pu2 = p[2][0]*u[0] + p[2][2]*u[2];
        let pu3 = p[3][1]*u[1] + p[3][3]*u[3];
        u = [ct*pu0 - st*pu1, st*pu0 + ct*pu1, ct*pu2 - st*pu3, st*pu2 + ct*pu3];

        let pv0 = p[0][0]*v[0] + p[0][2]*v[2];
        let pv1 = p[1][1]*v[1] + p[1][3]*v[3];
        let pv2 = p[2][0]*v[0] + p[2][2]*v[2];
        let pv3 = p[3][1]*v[1] + p[3][3]*v[3];
        v = [ct*pv0 - st*pv1, st*pv0 + ct*pv1, ct*pv2 - st*pv3, st*pv2 + ct*pv3];

        let n1 = (u[0]*u[0]+u[1]*u[1]+u[2]*u[2]+u[3]*u[3]).sqrt();
        s1 += n1.ln();
        let i1 = 1.0 / n1; for c in &mut u { *c *= i1; }
        let dot = v[0]*u[0]+v[1]*u[1]+v[2]*u[2]+v[3]*u[3];
        for c in 0..4 { v[c] -= dot * u[c]; }
        let n2 = (v[0]*v[0]+v[1]*v[1]+v[2]*v[2]+v[3]*v[3]).sqrt();
        s2 += n2.ln();
        let i2 = 1.0 / n2; for c in &mut v { *c *= i2; }
    }
    let nf = n_steps as f64;
    (s1 / nf, s2 / nf)
}

fn exp1_irrational_vs_rational_slopes() {
    println!("===========================================================================================");
    println!("  EXP 1: SKEW-SHIFT delta_j = pi * alpha * j mod pi (rho=2.0, N=16,384, nk=600, x in [0,3])");
    println!("===========================================================================================");
    let n_o = 1.50f64; let n_e = 3.00f64;
    let k_star = 2.0 * PI / (1.0 / n_o + 1.0 / n_e);
    let phi = 0.5 * (5.0f64.sqrt() - 1.0);
    let slopes: Vec<(&str, f64)> = vec![
        ("alpha = phi = 0.618034", phi),
        ("alpha = sqrt(2)-1 = 0.4142", 2.0f64.sqrt() - 1.0),
        ("alpha = e-2 = 0.718282", std::f64::consts::E - 2.0),
        ("alpha = pi-3 = 0.141593", PI - 3.0),
        ("alpha = sqrt(3)-1 = 0.7321", 3.0f64.sqrt() - 1.0),
        ("alpha = 1/3 (rat)", 1.0 / 3.0),
        ("alpha = 1/5 (rat)", 1.0 / 5.0),
        ("alpha = 1/7 (rat)", 1.0 / 7.0),
        ("alpha = 1/16 (rat)", 1.0 / 16.0),
        ("alpha = 1/64 (rat)", 1.0 / 64.0),
        ("alpha = 1/1024 (rat)", 1.0 / 1024.0),
    ];
    let n_steps = 16_384usize;
    let nk = 600usize;
    let tol = 0.001f64;
    println!("  Slope                      | <l1+l2> |  <l1>   | locked% | split%  | rank1%  | zero%   | max|l1-l2|");
    for (name, a) in slopes {
        let (mut s1, mut s2, mut mx_gap) = (0.0, 0.0, 0.0f64);
        let (mut lk, mut sp, mut r1, mut zr) = (0usize, 0usize, 0usize, 0usize);
        for ik in 0..nk {
            let x = (ik as f64 + 0.5) * 3.0 / (nk as f64);
            let (l1, l2) = lyap2_skew(n_steps, a, x * k_star, n_o, n_e);
            s1 += l1; s2 += l2;
            let gap = (l1 - l2).abs();
            if gap > mx_gap { mx_gap = gap; }
            if l1 < tol { zr += 1; }
            else if l2 < tol { r1 += 1; }
            else if gap < tol { lk += 1; }
            else { sp += 1; }
        }
        let nf = nk as f64;
        println!(
            "  {:26} | {:7.5} | {:7.5} | {:6.2}% | {:6.2}% | {:6.2}% | {:6.2}% | {:9.5}",
            name, (s1+s2)/nf, s1/nf,
            100.0*lk as f64/nf, 100.0*sp as f64/nf, 100.0*r1 as f64/nf, 100.0*zr as f64/nf, mx_gap
        );
    }
}

fn exp2_export_and_check_universality_curve() {
    // Print side-by-side comparison of lambda1(x) for alpha=phi vs alpha=sqrt(2)-1 at N=32,768!
    // AND save results/golden_skew_spectrum.csv (300 pts across x in [0, 3])!
    println!("\n===========================================================================================");
    println!("  EXP 2: IS lambda_1(x) = lambda_2(x) STRICTLY INDEPENDENT OF IRRATIONAL alpha?! (N=32,768)");
    println!("===========================================================================================");
    let n_o = 1.50f64; let n_e = 3.00f64;
    let k_star = 2.0 * PI / (1.0 / n_o + 1.0 / n_e);
    let phi = 0.5 * (5.0f64.sqrt() - 1.0);
    let s2 = 2.0f64.sqrt() - 1.0;
    let e2 = std::f64::consts::E - 2.0;

    let mut w = BufWriter::new(File::create("results/golden_skew_spectrum.csv").unwrap());
    writeln!(w, "x,phi_l1,phi_l2,sqrt2_l1,sqrt2_l2,e_l1").unwrap();
    let mut max_diff = 0.0f64;
    let mut sum_diff = 0.0f64;
    let nk = 300usize;
    let n_steps = 32_768usize;
    for ik in 0..nk {
        let x = (ik as f64 + 0.5) * 3.0 / (nk as f64);
        let k = x * k_star;
        let (p1, p2) = lyap2_skew(n_steps, phi, k, n_o, n_e);
        let (q1, q2) = lyap2_skew(n_steps, s2, k, n_o, n_e);
        let (r1, _) = lyap2_skew(n_steps, e2, k, n_o, n_e);
        let d = (p1 - q1).abs().max((p1 - r1).abs());
        if d > max_diff { max_diff = d; }
        sum_diff += d;
        writeln!(w, "{:.5},{:.6},{:.6},{:.6},{:.6},{:.6}", x, p1, p2, q1, q2, r1).unwrap();
    }
    println!("  Across 300 pts (32,768 steps): mean |l1(phi)-l1(other)| = {:.5} | max diff = {:.5}",
        sum_diff / nk as f64, max_diff);

    // Print exact transition edges where lambda1 turns from 0 -> >0!
    println!("  Check sample points x in [0.1, 1.5]:");
    for &x in &[0.10f64, 0.25, 0.35, 0.45, 0.50, 0.60, 0.75, 0.85, 1.00, 1.15, 1.25, 1.40] {
        let (p1, p2) = lyap2_skew(65_536, phi, x * k_star, n_o, n_e);
        let (q1, _) = lyap2_skew(65_536, s2, x * k_star, n_o, n_e);
        // Also compare with EXACT harmonic phase sin(wo*tau)*sin(we*tau) and cos(wo)*cos(we)!
        let wo = x * k_star / n_o;
        let we = x * k_star / n_e;
        println!(
            "    x={:.2} | phi: ({:.5}, {:.5}) gap={:+.5} | s2: {:.5} | sin(wo)sin(we)={:+.3} | sin(wo+we)={:+.3}",
            x, p1, p2, p1 - p2, q1, wo.sin()*we.sin(), (wo+we).sin()
        );
    }
}

fn exp3_rho_sweep_phase_fractions() {
    println!("\n===========================================================================================");
    println!("  EXP 3: BIREFRINGENCE SWEEP OF GOLDEN SKEW-SHIFT (alpha=phi, N=16,384, nk=400)");
    println!("===========================================================================================");
    let phi = 0.5 * (5.0f64.sqrt() - 1.0);
    println!("   rho  | <l1+l2> | EXACT_avg | locked% | split%  | rank1%  | zero%");
    for &(rho, xmax) in &[(1.05f64, 20.0), (1.20, 15.0), (1.50, 5.0), (2.00, 3.0), (3.00, 4.0), (4.00, 5.0), (6.00, 7.0)] {
        let n_o = 1.0; let n_e = rho;
        let k_star = 2.0 * PI / (1.0 / n_o + 1.0 / n_e);
        let fac = (rho - 1.0).powi(2) / (4.0 * rho);
        // Exact average of ln(1 + fac * sin^2(d)) over d in [0, pi) = 2 ln((1 + sqrt(1 + fac)) / 2)!
        let exact_avg = 2.0 * (0.5 * (1.0 + (1.0 + fac).sqrt())).ln();
        let tol = 0.0004f64.max(0.03 * exact_avg);
        let nk = 400usize;
        let (mut s1, mut s2) = (0.0, 0.0);
        let (mut lk, mut sp, mut r1, mut zr) = (0usize, 0usize, 0usize, 0usize);
        for ik in 0..nk {
            let x = (ik as f64 + 0.5) * xmax / (nk as f64);
            let (l1, l2) = lyap2_skew(16_384, phi, x * k_star, n_o, n_e);
            s1 += l1; s2 += l2;
            if l1 < tol { zr += 1; }
            else if l2 < tol { r1 += 1; }
            else if (l1 - l2).abs() < tol { lk += 1; }
            else { sp += 1; }
        }
        let nf = nk as f64;
        println!(
            "  {:5.2} | {:7.5} | {:9.5} | {:6.2}% | {:6.2}% | {:6.2}% | {:6.2}%",
            rho, (s1+s2)/nf, exact_avg,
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

fn exp4_sp6_golden_skew_shift() {
    println!("\n===========================================================================================");
    println!("  EXP 4: Sp(6, R) 3-MODE GOLDEN SKEW-SHIFT — TRIPLE-LOCKING TEST (n=(1.2, 2.0, 3.0), N=16k)");
    println!("===========================================================================================");
    let phi = 0.5 * (5.0f64.sqrt() - 1.0);
    let psi = 2.0f64.sqrt() - 1.0;
    let nk = 300usize;
    let tol = 0.0015f64;
    for &(label, mode) in &[("1-axis R_xy(pi*phi*j)", 0u8), ("2-axis R_yz(pi*psi*j)R_xy(pi*phi*j)", 1u8), ("Random 2-axis", 2u8)] {
        let (mut trp, mut pr, mut d3, mut zr) = (0usize, 0usize, 0usize, 0usize);
        let (mut s1, mut s2, mut s3) = (0.0, 0.0, 0.0);
        for ik in 0..nk {
            let k = (ik as f64 + 0.5) * 60.0 / (nk as f64);
            let ns = [1.2f64, 2.0f64, 3.0f64];
            let mut p = [[0.0f64; 6]; 6];
            for a in 0..3 {
                let w = k / ns[a]; let (s, c) = w.sin_cos();
                p[a][a] = c; p[a][a+3] = s * ns[a]; p[a+3][a] = -s / ns[a]; p[a+3][a+3] = c;
            }
            let mut qs = [[0.0f64; 6]; 3];
            qs[0][0] = 1.0; qs[1][1] = 1.0; qs[2][2] = 1.0;
            let mut sums = [0.0f64; 3];
            let mut rng = 0x1357_9BDF_2468_ACE0u64 ^ (ik as u64);
            let n_steps = 8192usize;
            for j in 0..n_steps {
                let r = match mode {
                    0 => rot6_pair(PI * (phi * j as f64).fract(), (0, 1)),
                    1 => mat6_mul(&rot6_pair(PI * (psi * j as f64).fract(), (1, 2)), &rot6_pair(PI * (phi * j as f64).fract(), (0, 1))),
                    _ => {
                        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
                        let a1 = PI * (((rng >> 11) as f64) / ((1u64 << 53) as f64));
                        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
                        let a2 = PI * (((rng >> 11) as f64) / ((1u64 << 53) as f64));
                        mat6_mul(&rot6_pair(a2, (1, 2)), &rot6_pair(a1, (0, 1)))
                    }
                };
                let m = mat6_mul(&r, &p);
                for c in 0..3 {
                    let v = qs[c];
                    let mut nv = [0.0f64; 6];
                    for i in 0..6 {
                        nv[i] = m[i][0]*v[0]+m[i][1]*v[1]+m[i][2]*v[2]+m[i][3]*v[3]+m[i][4]*v[4]+m[i][5]*v[5];
                    }
                    qs[c] = nv;
                }
                for c in 0..3 {
                    for pr_i in 0..c {
                        let mut dot = 0.0;
                        for i in 0..6 { dot += qs[c][i]*qs[pr_i][i]; }
                        for i in 0..6 { qs[c][i] -= dot*qs[pr_i][i]; }
                    }
                    let mut n2 = 0.0; for i in 0..6 { n2 += qs[c][i]*qs[c][i]; }
                    let nrm = n2.sqrt(); sums[c] += nrm.ln();
                    let inv = 1.0/nrm; for i in 0..6 { qs[c][i] *= inv; }
                }
            }
            let (l1, l2, l3) = (sums[0]/n_steps as f64, sums[1]/n_steps as f64, sums[2]/n_steps as f64);
            s1 += l1; s2 += l2; s3 += l3;
            if l1 < tol { zr += 1; }
            else if (l1 - l3).abs() < tol { trp += 1; }
            else if (l1 - l2).abs() < tol || (l2 - l3).abs() < tol { pr += 1; }
            else { d3 += 1; }
        }
        let nf = nk as f64;
        println!(
            "  {:34} | sum={:.5} | triple={:5.1}% | pair={:5.1}% | dist3={:5.1}% | zero={:5.1}%",
            label, (s1+s2+s3)/nf, 100.0*trp as f64/nf, 100.0*pr as f64/nf, 100.0*d3 as f64/nf, 100.0*zr as f64/nf
        );
    }
}

fn main() {
    exp1_irrational_vs_rational_slopes();
    exp2_export_and_check_universality_curve();
    exp3_rho_sweep_phase_fractions();
    exp4_sp6_golden_skew_shift();
}
