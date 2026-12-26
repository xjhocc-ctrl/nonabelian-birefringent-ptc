use std::f64::consts::PI;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::sync::{Arc, Mutex};
use std::thread;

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

fn lyap2_fn<F: Fn(usize) -> Mat4>(n_steps: usize, step_m: F) -> (f64, f64) {
    let mut u = [1.0f64, 0.0, 0.0, 0.0];
    let mut v = [0.0f64, 1.0, 0.0, 0.0];
    let mut s1 = 0.0f64;
    let mut s2 = 0.0f64;
    for i in 0..n_steps {
        let m = step_m(i);
        let nu = [
            m[0][0] * u[0] + m[0][1] * u[1] + m[0][2] * u[2] + m[0][3] * u[3],
            m[1][0] * u[0] + m[1][1] * u[1] + m[1][2] * u[2] + m[1][3] * u[3],
            m[2][0] * u[0] + m[2][1] * u[1] + m[2][2] * u[2] + m[2][3] * u[3],
            m[3][0] * u[0] + m[3][1] * u[1] + m[3][2] * u[2] + m[3][3] * u[3],
        ];
        let nv = [
            m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2] + m[0][3] * v[3],
            m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2] + m[1][3] * v[3],
            m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2] + m[2][3] * v[3],
            m[3][0] * v[0] + m[3][1] * v[1] + m[3][2] * v[2] + m[3][3] * v[3],
        ];
        u = nu;
        v = nv;
        let n1 = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2] + u[3] * u[3]).sqrt();
        s1 += n1.ln();
        let inv1 = 1.0 / n1;
        for c in u.iter_mut() { *c *= inv1; }
        let dot = v[0] * u[0] + v[1] * u[1] + v[2] * u[2] + v[3] * u[3];
        for c in 0..4 { v[c] -= dot * u[c]; }
        let n2 = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]).sqrt();
        s2 += n2.ln();
        let inv2 = 1.0 / n2;
        for c in v.iter_mut() { *c *= inv2; }
    }
    let nf = n_steps as f64;
    (s1 / nf, s2 / nf)
}

fn exact_periodic_sum(delta: f64, n_o: f64, n_e: f64, x_max: f64, nk: usize) -> (f64, f64) {
    let k_star = 2.0 * PI / (1.0 / n_o + 1.0 / n_e);
    let mut s1 = 0.0;
    let mut s2 = 0.0;
    for ik in 0..nk {
        let k = ((ik as f64 + 0.5) * x_max / (nk as f64)) * k_star;
        let q = mat_mul(&rot4(delta), &slice_p(k, 1.0, n_o, n_e));
        let a = q[0][0] + q[1][1] + q[2][2] + q[3][3];
        let q2 = mat_mul(&q, &q);
        let tr2 = q2[0][0] + q2[1][1] + q2[2][2] + q2[3][3];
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
            s1 += g;
            s2 += g;
        } else {
            let sq = disc.sqrt();
            let r1 = 0.5 * (a + sq);
            let r2 = 0.5 * (a - sq);
            let g1 = if r1.abs() > 2.0 { (0.5 * r1.abs()).acosh() } else { 0.0 };
            let g2 = if r2.abs() > 2.0 { (0.5 * r2.abs()).acosh() } else { 0.0 };
            s1 += g1.max(g2);
            s2 += g1.min(g2);
        }
    }
    (s1 / nk as f64, (s1 + s2) / nk as f64)
}

fn test_irrational_rho_and_biased_signs() {
    println!("==========================================================================================");
    println!("  TEST A: EXACT SUM RULE <l1+l2> FOR IRRATIONAL rho & BIASED RANDOM +-delta (16k steps)");
    println!("==========================================================================================");
    let n_steps = 16_384usize;
    let delta = 30.0f64.to_radians();
    for &(label, rho, x_max) in &[
        ("rho = 2.0 (rational, exact period x=3)", 2.0f64, 3.0f64),
        ("rho = sqrt(2) (IRRATIONAL!, x in [0,20])", 2.0f64.sqrt(), 20.0f64),
        ("rho = phi=1.618 (IRRATIONAL!, x in [0,20])", 0.5 * (1.0 + 5.0f64.sqrt()), 20.0f64),
        ("rho = pi/2=1.571 (IRRATIONAL!, x in [0,20])", PI * 0.5, 20.0f64),
    ] {
        let n_o = 1.50f64;
        let n_e = n_o * rho;
        let k_star = 2.0 * PI / (1.0 / n_o + 1.0 / n_e);
        let (per_l1, per_sum) = exact_periodic_sum(delta, n_o, n_e, x_max, 8000);
        println!("\n  {} | EXACT PERIODIC: <l1>={:.6}, <l1+l2>={:.6}", label, per_l1, per_sum);
        for &p_plus in &[1.0f64, 0.8, 0.5, 0.2] {
            let mut rng = 0x9E3779B97F4A7C15u64 ^ ((p_plus * 1000.0) as u64);
            let seq: Vec<u8> = (0..n_steps).map(|_| {
                rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
                let u = ((rng >> 11) as f64) / ((1u64 << 53) as f64);
                if u < p_plus { 0 } else { 1 }
            }).collect();
            let nk = 1000usize;
            let acc = Arc::new(Mutex::new((0.0f64, 0.0f64)));
            let mut hs = Vec::new();
            for tid in 0..12 {
                let acc = Arc::clone(&acc);
                let sq = seq.clone();
                hs.push(thread::spawn(move || {
                    let mut s1 = 0.0; let mut s2 = 0.0;
                    let mut ik = tid;
                    while ik < nk {
                        let k = ((ik as f64 + 0.5) * x_max / (nk as f64)) * k_star;
                        let p = slice_p(k, 1.0, n_o, n_e);
                        let ma = mat_mul(&rot4(delta), &p);
                        let mb = mat_mul(&rot4(-delta), &p);
                        let (l1, l2) = lyap2_fn(sq.len(), |i| if sq[i] == 0 { ma } else { mb });
                        s1 += l1; s2 += l2;
                        ik += 12;
                    }
                    let mut g = acc.lock().unwrap(); g.0 += s1; g.1 += s2;
                }));
            }
            for h in hs { h.join().unwrap(); }
            let g = *acc.lock().unwrap();
            let sum = (g.0 + g.1) / nk as f64;
            println!(
                "    p(+d)={:.1}: <l1>={:.6} | <l1+l2>={:.6} | diff_vs_per={:+.6} ({:+.2}%)",
                p_plus, g.0 / nk as f64, sum, sum - per_sum, 100.0 * (sum - per_sum) / per_sum
            );
        }
    }
}

fn test_what_breaks_the_sum_rule() {
    // CRITICAL: Test 3 ways to perturb the switching angle!
    //   1. Random sign +-delta (FIXED |delta| = 30°) -> SHOULD BE INVARIANT?!
    //   2. Mixed magnitudes {+15°, +45°} (mean = 30°) -> BREAKS OR HOLDS?!
    //   3. Random uniform angle in [-30°, +30°] -> BREAKS OR HOLDS?!
    //   4. Random DURATION tau in [0.7, 1.3] at fixed +30° -> BREAKS OR HOLDS?!
    println!("\n==========================================================================================");
    println!("  TEST B: SYMMETRY BREAKER — WHAT PROTECTS <l1 + l2>? (rho=2/1, x in [0,3], 12k steps)");
    println!("==========================================================================================");
    let n_o = 1.50f64; let n_e = 3.00f64;
    let k_star = 2.0 * PI / (1.0 / n_o + 1.0 / n_e);
    let n_steps = 12_000usize;
    let nk = 800usize;

    let (_, per30) = exact_periodic_sum(30f64.to_radians(), n_o, n_e, 3.0, 6000);
    let (_, per15) = exact_periodic_sum(15f64.to_radians(), n_o, n_e, 3.0, 6000);
    let (_, per45) = exact_periodic_sum(45f64.to_radians(), n_o, n_e, 3.0, 6000);
    let (_, per0)  = exact_periodic_sum(0.0, n_o, n_e, 3.0, 6000);
    println!("  Reference exact periodic sums: I(0°)={:.6}, I(15°)={:.6}, I(30°)={:.6}, I(45°)={:.6}", per0, per15, per30, per45);
    println!("  Average 0.5*(I(15°)+I(45°)) = {:.6} | 0.5*(I(0°)+I(45°)) = {:.6}", 0.5*(per15+per45), 0.5*(per0+per45));

    // Case 1: Mixed magnitudes {+15°, +45°}
    for &(label, mode) in &[
        ("Fixed |d|=30° (random sign +-30°)", 0u8),
        ("Mixed {+15°, +45°} (same sign)", 1u8),
        ("Mixed {+15°, -45°} (opp sign)", 2u8),
        ("Mixed {0°, +45°} (half off, half on)", 3u8),
        ("Continuous Uniform[-45°, +45°]", 4u8),
        ("Fixed d=+30°, random tau in [0.5,1.5]", 5u8),
        ("Fixed d=+30°, TWO-VALUE tau {0.7, 1.3}", 6u8),
        ("Chiral 3-angle {-30°, 0°, +30°}", 7u8),
    ] {
        let mut rng = 0x1337_BEEF_CAFE_0001u64 + mode as u64;
        let draws: Vec<f64> = (0..n_steps).map(|_| {
            rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
            ((rng >> 11) as f64) / ((1u64 << 53) as f64)
        }).collect();
        let mut s1 = 0.0; let mut s2 = 0.0;
        for ik in 0..nk {
            let k = ((ik as f64 + 0.5) * 3.0 / (nk as f64)) * k_star;
            let p1 = slice_p(k, 1.0, n_o, n_e);
            let (l1, l2) = lyap2_fn(n_steps, |i| {
                let u = draws[i];
                match mode {
                    0 => mat_mul(&rot4(if u < 0.5 { 30f64 } else { -30f64 }.to_radians()), &p1),
                    1 => mat_mul(&rot4(if u < 0.5 { 15f64 } else { 45f64 }.to_radians()), &p1),
                    2 => mat_mul(&rot4(if u < 0.5 { 15f64 } else { -45f64 }.to_radians()), &p1),
                    3 => mat_mul(&rot4(if u < 0.5 { 0f64 } else { 45f64 }.to_radians()), &p1),
                    4 => mat_mul(&rot4((-45.0 + 90.0 * u).to_radians()), &p1),
                    5 => mat_mul(&rot4(30f64.to_radians()), &slice_p(k, 0.5 + u, n_o, n_e)),
                    6 => mat_mul(&rot4(30f64.to_radians()), &slice_p(k, if u < 0.5 { 0.7 } else { 1.3 }, n_o, n_e)),
                    _ => mat_mul(&rot4(if u < 1.0/3.0 { -30f64 } else if u < 2.0/3.0 { 0f64 } else { 30f64 }.to_radians()), &p1),
                }
            });
            s1 += l1; s2 += l2;
        }
        let m1 = s1 / nk as f64;
        let ms = (s1 + s2) / nk as f64;
        println!("  {:40} | <l1>={:.6} | <l1+l2>={:.6}", label, m1, ms);
    }
    // Check average of I(d) for Uniform[-45, +45] and 2/3*I(30) for {-30, 0, 30}!
    let mut i_unif = 0.0;
    for j in 0..91 {
        let d = (j as f64 * 45.0 / 90.0).to_radians();
        i_unif += exact_periodic_sum(d, n_o, n_e, 3.0, 2000).1;
    }
    i_unif /= 91.0;
    println!("  --> PREDICT <I(d)> for Uniform[-45°,45°] = {:.6} | 2/3 * I(30°) = {:.6}", i_unif, (2.0/3.0)*per30);
}

fn export_rudin_shapiro_vs_random_map() {
    // Export high-res spectra (x in [0, 3], 1200 pts) of Periodic, Thue-Morse, Rudin-Shapiro, Random
    // AND check if Rudin-Shapiro's Krein locking happens for ALL angles delta!
    println!("\n==========================================================================================");
    println!("  TEST C: RUDIN-SHAPIRO vs RANDOM LOCKING ACROSS STEP ANGLES delta (16,384 steps)");
    println!("==========================================================================================");
    let n_o = 1.50f64; let n_e = 3.00f64;
    let k_star = 2.0 * PI / (1.0 / n_o + 1.0 / n_e);
    let n_steps = 16_384usize;
    let rs: Vec<u8> = (0..n_steps).map(|i| {
        let mut x = i; let mut c = 0u32;
        while x > 0 { if (x & 3) == 3 { c += 1; } x >>= 1; }
        (c & 1) as u8
    }).collect();
    let mut rng = 0x123456789ABCDEFu64;
    let rnd: Vec<u8> = (0..n_steps).map(|_| { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; (rng & 1) as u8 }).collect();
    let tm: Vec<u8> = (0..n_steps).map(|i| (i.count_ones() & 1) as u8).collect();
    let nk = 600usize;

    for &d_deg in &[15.0f64, 22.5, 30.0, 45.0, 60.0, 75.0] {
        let d = d_deg.to_radians();
        let mut stats = [(0usize, 0usize); 3]; // (locked, split)
        for (si, sq) in [&rs, &tm, &rnd].iter().enumerate() {
            for ik in 0..nk {
                let k = ((ik as f64 + 0.5) * 3.0 / (nk as f64)) * k_star;
                let p = slice_p(k, 1.0, n_o, n_e);
                let ma = mat_mul(&rot4(d), &p);
                let mb = mat_mul(&rot4(-d), &p);
                let (l1, l2) = lyap2_fn(sq.len(), |i| if sq[i] == 0 { ma } else { mb });
                if l1 >= 0.002 && l2 >= 0.002 {
                    if (l1 - l2).abs() < 0.002 { stats[si].0 += 1; } else { stats[si].1 += 1; }
                }
            }
        }
        println!(
            "  d={:4.1}° | RS locked={:5.1}% split={:5.1}% | TM locked={:5.1}% split={:5.1}% | RND locked={:5.1}% split={:5.1}%",
            d_deg,
            100.0 * stats[0].0 as f64 / nk as f64, 100.0 * stats[0].1 as f64 / nk as f64,
            100.0 * stats[1].0 as f64 / nk as f64, 100.0 * stats[1].1 as f64 / nk as f64,
            100.0 * stats[2].0 as f64 / nk as f64, 100.0 * stats[2].1 as f64 / nk as f64,
        );
    }

    // Export d=22.5° RS vs TM vs RND vs PER spectra for plotting
    let mut w = BufWriter::new(File::create("results/rs_vs_random_22_5.csv").unwrap());
    writeln!(w, "x,per_l1,per_l2,rs_l1,rs_l2,tm_l1,tm_l2,rnd_l1,rnd_l2").unwrap();
    let d = 22.5f64.to_radians();
    for ik in 0..800 {
        let x = (ik as f64 + 0.5) * 1.5 / 800.0;
        let k = x * k_star;
        let p = slice_p(k, 1.0, n_o, n_e);
        let ma = mat_mul(&rot4(d), &p);
        let mb = mat_mul(&rot4(-d), &p);
        let (p1, p2) = lyap2_fn(1024, |_| ma);
        let (r1, r2) = lyap2_fn(n_steps, |i| if rs[i] == 0 { ma } else { mb });
        let (t1, t2) = lyap2_fn(n_steps, |i| if tm[i] == 0 { ma } else { mb });
        let (n1, n2) = lyap2_fn(n_steps, |i| if rnd[i] == 0 { ma } else { mb });
        writeln!(w, "{:.5},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6}",
            x, p1, p2, r1, r2, t1, t2, n1, n2).unwrap();
    }
    println!("\nSaved results/rs_vs_random_22_5.csv");
}

fn main() {
    test_irrational_rho_and_biased_signs();
    test_what_breaks_the_sum_rule();
    export_rudin_shapiro_vs_random_map();
}
