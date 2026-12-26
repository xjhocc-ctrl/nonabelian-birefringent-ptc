use std::f64::consts::PI;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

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

fn lyap2_seq(seq: &[u8], ma: &Mat4, mb: &Mat4) -> (f64, f64) {
    let mut u = [1.0f64, 0.0, 0.0, 0.0];
    let mut v = [0.0f64, 1.0, 0.0, 0.0];
    let mut s1 = 0.0f64;
    let mut s2 = 0.0f64;
    for &sym in seq {
        let m = if sym == 0 { ma } else { mb };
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
    let nf = seq.len() as f64;
    (s1 / nf, s2 / nf)
}

fn gen_fibonacci(n: usize) -> Vec<u8> {
    let mut a = vec![0u8];
    let mut b = vec![0u8, 1u8];
    while b.len() < n {
        let mut c = b.clone();
        c.extend_from_slice(&a);
        a = b;
        b = c;
    }
    b.truncate(n);
    b
}
fn gen_thue_morse(n: usize) -> Vec<u8> { (0..n).map(|i| (i.count_ones() & 1) as u8).collect() }
fn gen_rudin_shapiro(n: usize) -> Vec<u8> {
    (0..n).map(|i| {
        let mut x = i; let mut c = 0u32;
        while x > 0 { if (x & 3) == 3 { c += 1; } x >>= 1; }
        (c & 1) as u8
    }).collect()
}
fn gen_paperfolding(n: usize) -> Vec<u8> {
    (1..=n).map(|i| ((i >> (i.trailing_zeros() + 1)) & 1) as u8).collect()
}
fn gen_period_doubling(n: usize) -> Vec<u8> {
    let mut s = vec![0u8];
    while s.len() < n {
        let mut ns = Vec::with_capacity(s.len() * 2);
        for &x in &s { ns.push(0); ns.push(if x == 0 { 1 } else { 0 }); }
        s = ns;
    }
    s.truncate(n); s
}
fn gen_random(n: usize, seed: u64) -> Vec<u8> {
    let mut x = seed;
    (0..n).map(|_| { x ^= x << 13; x ^= x >> 7; x ^= x << 17; (x & 1) as u8 }).collect()
}
fn gen_silver_mean(n: usize) -> Vec<u8> {
    let mut s = vec![0u8];
    while s.len() < n {
        let mut ns = Vec::with_capacity(s.len() * 3);
        for &x in &s {
            if x == 0 { ns.push(0); ns.push(0); ns.push(1); } else { ns.push(0); }
        }
        s = ns;
    }
    s.truncate(n); s
}
fn gen_kolakoski(n: usize) -> Vec<u8> {
    let mut s = vec![1u8, 2u8, 2u8];
    let mut idx = 2; let mut val = 1u8;
    while s.len() < n {
        for _ in 0..s[idx] { s.push(val); if s.len() >= n { break; } }
        val = 3 - val; idx += 1;
    }
    s.into_iter().take(n).map(|x| x - 1).collect()
}

fn test_exact_sum_rule() {
    // CRITICAL TEST: For rational rho = 2/1, P(k, tau=1) is EXACTLY periodic in k with period K_per = 3 * k*!
    // Integrating over ONE FULL EXACT PERIOD x = k/k* in (0, 3.0] eliminates ALL finite-window edge bias!!
    // Check whether <l1>, <l2>, and <l1 + l2> are STRICT INVARIANTS across ALL sequences!
    let t0 = Instant::now();
    let n_o = 1.50f64;
    let n_e = 3.00f64; // rho = 2/1 => exact period in x is 3.0!
    let delta = 22.5f64.to_radians();
    let k_star = 2.0 * PI / (1.0 / n_o + 1.0 / n_e);
    let n_steps = 16_384usize;
    let nk = 1200usize;

    let seqs: Vec<(&str, Vec<u8>)> = vec![
        ("Periodic (0)", vec![0u8; n_steps]),
        ("Alternating", (0..n_steps).map(|i| (i & 1) as u8).collect()),
        ("Period-4 (0011)", (0..n_steps).map(|i| ((i >> 1) & 1) as u8).collect()),
        ("Period-6 (000111)", (0..n_steps).map(|i| if (i % 6) < 3 { 0 } else { 1 }).collect()),
        ("Fibonacci", gen_fibonacci(n_steps)),
        ("SilverMean", gen_silver_mean(n_steps)),
        ("Thue-Morse", gen_thue_morse(n_steps)),
        ("PeriodDoubling", gen_period_doubling(n_steps)),
        ("Rudin-Shapiro", gen_rudin_shapiro(n_steps)),
        ("Paperfolding", gen_paperfolding(n_steps)),
        ("Kolakoski", gen_kolakoski(n_steps)),
        ("Random(s1)", gen_random(n_steps, 0x123456789ABCDEF)),
        ("Random(s2)", gen_random(n_steps, 0xFEDCBA987654321)),
    ];

    println!("==========================================================================================");
    println!("  TEST 1: EXACT FULL-PERIOD LYAPUNOV SUM RULE (x in [0, 3], 16,384 steps, delta=22.5°, rho=2/1)");
    println!("==========================================================================================");
    println!("  Sequence          |  <l1>   |  <l2>   | <l1+l2> |  max_l1 | locked% | split%  | rank1%  | zero%");
    for (name, seq) in &seqs {
        let acc = Arc::new(Mutex::new((0.0f64, 0.0f64, 0.0f64, 0usize, 0usize, 0usize, 0usize)));
        let n_thr = 12usize;
        let mut hs = Vec::new();
        for tid in 0..n_thr {
            let acc = Arc::clone(&acc);
            let sq = seq.clone();
            hs.push(thread::spawn(move || {
                let mut s1 = 0.0; let mut s2 = 0.0; let mut mx = 0.0f64;
                let mut lk = 0usize; let mut sp = 0usize; let mut r1 = 0usize; let mut zr = 0usize;
                let mut ik = tid;
                while ik < nk {
                    // Midpoint rule over full exact period x in (0, 3.0)
                    let x = (ik as f64 + 0.5) * 3.0 / (nk as f64);
                    let k = x * k_star;
                    let p = slice_p(k, 1.0, n_o, n_e);
                    let ma = mat_mul(&rot4(delta), &p);
                    let mb = mat_mul(&rot4(-delta), &p);
                    let (l1, l2) = lyap2_seq(&sq, &ma, &mb);
                    s1 += l1; s2 += l2;
                    if l1 > mx { mx = l1; }
                    if l1 < 0.002 { zr += 1; }
                    else if l2 < 0.002 { r1 += 1; }
                    else if (l1 - l2).abs() < 0.002 { lk += 1; }
                    else { sp += 1; }
                    ik += n_thr;
                }
                let mut g = acc.lock().unwrap();
                g.0 += s1; g.1 += s2; if mx > g.2 { g.2 = mx; }
                g.3 += lk; g.4 += sp; g.5 += r1; g.6 += zr;
            }));
        }
        for h in hs { h.join().unwrap(); }
        let g = *acc.lock().unwrap();
        let nf = nk as f64;
        println!(
            "  {:17} | {:7.5} | {:7.5} | {:7.5} | {:7.4} | {:6.2}% | {:6.2}% | {:6.2}% | {:6.2}%",
            name, g.0 / nf, g.1 / nf, (g.0 + g.1) / nf, g.2,
            100.0 * g.3 as f64 / nf, 100.0 * g.4 as f64 / nf,
            100.0 * g.5 as f64 / nf, 100.0 * g.6 as f64 / nf
        );
    }
    println!("  Elapsed: {:.2}s", t0.elapsed().as_secs_f64());
}

fn test_rudin_shapiro_vs_random_convergence() {
    // DEEP CONVERGENCE CHECK: Does Rudin-Shapiro STAY Krein-locked (l1 == l2) at 65,536 & 262,144 steps,
    // while Random stays Rank-2 split (l1 > l2)?!
    println!("\n==========================================================================================");
    println!("  TEST 2: RUDIN-SHAPIRO vs RANDOM CONVERGENCE (N = 4k, 16k, 65k, 262k steps at x=1.125, 0.77, 0.43)");
    println!("==========================================================================================");
    let n_o = 1.50f64; let n_e = 3.00f64;
    let delta = 22.5f64.to_radians();
    let k_star = 2.0 * PI / (1.0 / n_o + 1.0 / n_e);
    for &x in &[0.43f64, 0.77, 1.125] {
        let p = slice_p(x * k_star, 1.0, n_o, n_e);
        let ma = mat_mul(&rot4(delta), &p);
        let mb = mat_mul(&rot4(-delta), &p);
        println!("\n  --- x = {:.3} ---", x);
        for &n in &[4096usize, 16384, 65536, 262144] {
            let rs = gen_rudin_shapiro(n);
            let rnd = gen_random(n, 0x123456789ABCDEF);
            let tm = gen_thue_morse(n);
            let (rs1, rs2) = lyap2_seq(&rs, &ma, &mb);
            let (rn1, rn2) = lyap2_seq(&rnd, &ma, &mb);
            let (tm1, tm2) = lyap2_seq(&tm, &ma, &mb);
            println!(
                "    N={:6} | RS: ({:.5}, {:.5}) gap={:+.5} | TM: ({:.5}, {:.5}) gap={:+.5} | RND: ({:.5}, {:.5}) gap={:+.5}",
                n, rs1, rs2, rs1 - rs2, tm1, tm2, tm1 - tm2, rn1, rn2, rn1 - rn2
            );
        }
    }
}

fn test_sum_rule_across_angles_and_rho() {
    // Check <l1 + l2> invariance across delta = 15°, 30°, 45°, 60°, 90° and rho = 1.5, 2.0, 3.0!
    // Compare ONLY Periodic vs Alternating vs Rudin-Shapiro vs Thue-Morse vs Random!
    println!("\n==========================================================================================");
    println!("  TEST 3: <l1> & <l1+l2> ACROSS STEP ANGLES delta (rho=2/1, full period x in [0,3], 8192 steps)");
    println!("==========================================================================================");
    let n_o = 1.50f64; let n_e = 3.00f64;
    let k_star = 2.0 * PI / (1.0 / n_o + 1.0 / n_e);
    let n_steps = 8192usize;
    let nk = 600usize;
    let per = vec![0u8; n_steps];
    let tm = gen_thue_morse(n_steps);
    let rs = gen_rudin_shapiro(n_steps);
    let rnd = gen_random(n_steps, 0xCAFEBABE1234567);

    let mut w = BufWriter::new(File::create("results/sum_rule_angles.csv").unwrap());
    writeln!(w, "delta_deg,per_l1,per_sum,tm_l1,tm_sum,rs_l1,rs_sum,rnd_l1,rnd_sum").unwrap();
    for &d_deg in &[10.0f64, 22.5, 30.0, 45.0, 60.0, 75.0, 90.0] {
        let d = d_deg.to_radians();
        let mut vals = [(0.0f64, 0.0f64); 4];
        for (idx, sq) in [&per, &tm, &rs, &rnd].iter().enumerate() {
            let mut s1 = 0.0; let mut s2 = 0.0;
            for ik in 0..nk {
                let x = (ik as f64 + 0.5) * 3.0 / (nk as f64);
                let p = slice_p(x * k_star, 1.0, n_o, n_e);
                let ma = mat_mul(&rot4(d), &p);
                let mb = mat_mul(&rot4(-d), &p);
                let (l1, l2) = lyap2_seq(sq, &ma, &mb);
                s1 += l1; s2 += l2;
            }
            vals[idx] = (s1 / nk as f64, (s1 + s2) / nk as f64);
        }
        println!(
            "  d={:4.1}° | PER: ({:.5}, sum={:.5}) | TM: ({:.5}, sum={:.5}) | RS: ({:.5}, sum={:.5}) | RND: ({:.5}, sum={:.5})",
            d_deg, vals[0].0, vals[0].1, vals[1].0, vals[1].1, vals[2].0, vals[2].1, vals[3].0, vals[3].1
        );
        writeln!(w, "{:.1},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6}",
            d_deg, vals[0].0, vals[0].1, vals[1].0, vals[1].1, vals[2].0, vals[2].1, vals[3].0, vals[3].1).unwrap();
    }
}

fn main() {
    test_exact_sum_rule();
    test_rudin_shapiro_vs_random_convergence();
    test_sum_rule_across_angles_and_rho();
}
