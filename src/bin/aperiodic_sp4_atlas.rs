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
    let swo = if wo.abs() > 1e-12 { so / wo } else { tau };
    let swe = if we.abs() > 1e-12 { se / we } else { tau };
    [
        [co, 0.0, swo, 0.0],
        [0.0, ce, 0.0, swe],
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

/// Compute top-2 Lyapunov exponents (l1, l2) per step via exact Gram-Schmidt on 2 orthonormal columns!
/// For Sp(4, R), the full spectrum is ALWAYS (l1, l2, -l2, -l1).
/// Signature:
///   l1 ~ l2 ~ 0  -> Neutral / transparent / critical
///   l1 > 0, l2 ~ 0 -> Rank-1 parametric amplification (single unstable mode)
///   l1 ~ l2 > 0  -> KREIN-LOCKED (degenerate complex-quartet chiral spiral!)
///   l1 > l2 > 0  -> RANK-2 SPLIT (symmetry-broken double amplification!)
fn lyap2_from_seq<F: Fn(usize) -> Mat4>(n_steps: usize, step_mat: F) -> (f64, f64) {
    let mut u = [1.0f64, 0.0, 0.0, 0.0];
    let mut v = [0.0f64, 1.0, 0.0, 0.0];
    let mut sum1 = 0.0f64;
    let mut sum2 = 0.0f64;
    let renorm_every = 1usize;

    for i in 0..n_steps {
        let m = step_mat(i);
        // u' = M u, v' = M v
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
        if (i + 1) % renorm_every == 0 {
            let n1 = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2] + u[3] * u[3]).sqrt();
            sum1 += n1.ln();
            let inv1 = 1.0 / n1;
            for c in u.iter_mut() { *c *= inv1; }

            let dot = v[0] * u[0] + v[1] * u[1] + v[2] * u[2] + v[3] * u[3];
            for c in 0..4 { v[c] -= dot * u[c]; }
            let n2 = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]).sqrt();
            sum2 += n2.ln();
            let inv2 = 1.0 / n2;
            for c in v.iter_mut() { *c *= inv2; }
        }
    }
    let l1 = sum1 / (n_steps as f64);
    let l2 = sum2 / (n_steps as f64);
    (l1, l2)
}

#[inline]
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

#[inline]
fn gen_thue_morse(n: usize) -> Vec<u8> {
    (0..n).map(|i| (i.count_ones() & 1) as u8).collect()
}

#[inline]
fn gen_rudin_shapiro(n: usize) -> Vec<u8> {
    // Count overlapping "11" pairs in binary representation mod 2
    (0..n)
        .map(|i| {
            let mut x = i;
            let mut cnt = 0u32;
            while x > 0 {
                if (x & 3) == 3 { cnt += 1; }
                x >>= 1;
            }
            (cnt & 1) as u8
        })
        .collect()
}

#[inline]
fn gen_period_doubling(n: usize) -> Vec<u8> {
    let mut s = vec![0u8];
    while s.len() < n {
        let mut ns = Vec::with_capacity(s.len() * 2);
        for &x in &s {
            if x == 0 { ns.push(0); ns.push(1); }
            else { ns.push(0); ns.push(0); }
        }
        s = ns;
    }
    s.truncate(n);
    s
}

#[inline]
fn gen_silver_mean(n: usize) -> Vec<u8> {
    // A -> AAB, B -> A
    let mut s = vec![0u8];
    while s.len() < n {
        let mut ns = Vec::with_capacity(s.len() * 3);
        for &x in &s {
            if x == 0 { ns.push(0); ns.push(0); ns.push(1); }
            else { ns.push(0); }
        }
        s = ns;
    }
    s.truncate(n);
    s
}

#[inline]
fn gen_random(n: usize, seed: u64) -> Vec<u8> {
    let mut x = seed;
    (0..n)
        .map(|_| {
            x ^= x << 13; x ^= x >> 7; x ^= x << 17;
            (x & 1) as u8
        })
        .collect()
}

#[inline]
fn gen_paperfolding(n: usize) -> Vec<u8> {
    // Regular paperfolding sequence: bit above lowest set bit of (i+1)
    (1..=n)
        .map(|i| {
            let tz = i.trailing_zeros();
            ((i >> (tz + 1)) & 1) as u8
        })
        .collect()
}

#[inline]
fn gen_golay_like_kolakoski(n: usize) -> Vec<u8> {
    let mut s = vec![1u8, 2u8, 2u8];
    let mut idx = 2usize;
    let mut val = 1u8;
    while s.len() < n {
        let run = s[idx] as usize;
        for _ in 0..run {
            s.push(val);
            if s.len() >= n { break; }
        }
        val = 3 - val;
        idx += 1;
    }
    s.iter().take(n).map(|&x| x - 1).collect()
}

fn experiment_1_aperiodic_chiral_sequences() {
    // Binary chiral switching: at each tick tau=1, rotate by +delta (symbol 0) or -delta (symbol 1)!
    // Same energy/angle budget for EVERY sequence!
    // Compare ALL deterministic aperiodic sequences + Random + Periodic!
    let t0 = Instant::now();
    let n_steps = 4096usize;
    let n_o = 1.50f64;
    let n_e = 3.00f64; // rho = 2.00
    let delta = 22.5f64.to_radians(); // like 8-phase motor!
    let k_star = 2.0 * PI / (1.0 / n_o + 1.0 / n_e); // exact m=1 resonance = 6.283185!

    let seqs: Vec<(&str, Vec<u8>)> = vec![
        ("Periodic (0000...)", vec![0u8; n_steps]),
        ("Alternating (0101...)", (0..n_steps).map(|i| (i & 1) as u8).collect()),
        ("Fibonacci", gen_fibonacci(n_steps)),
        ("SilverMean", gen_silver_mean(n_steps)),
        ("Thue-Morse", gen_thue_morse(n_steps)),
        ("PeriodDoubling", gen_period_doubling(n_steps)),
        ("Rudin-Shapiro", gen_rudin_shapiro(n_steps)),
        ("Paperfolding", gen_paperfolding(n_steps)),
        ("Kolakoski", gen_golay_like_kolakoski(n_steps)),
        ("Random(seed1)", gen_random(n_steps, 0x123456789ABCDEF)),
    ];

    println!("===================================================================================");
    println!("  EXP 1: APERIODIC CHIRAL SWITCHING (A = R(+22.5°)P, B = R(-22.5°)P, rho=2.0, 4096 steps)");
    println!("===================================================================================");
    println!("  Sequence         | l1(k*)  | l2(k*)  | max_l1  | at alpha/pi | l2@max  | mean_l1 | locked% | split% | peak/per");

    // Scan alpha = k * (1/no + 1/ne) / (2*pi) in [0.05, 1.50] across 600 points!
    let nk = 600usize;
    let mut periodic_max = 0.0f64;
    let mut w = BufWriter::new(File::create("results/aperiodic_spectra.csv").unwrap());
    writeln!(w, "seq,x,l1,l2").unwrap();
    let mut csv_rows: Vec<(String, f64, f64, f64)> = Vec::new();

    for (name, seq) in &seqs {
        let mut max_l1 = 0.0f64;
        let mut max_x = 0.0f64;
        let mut max_l2 = 0.0f64;
        let mut sum_l1 = 0.0f64;
        let mut locked = 0usize; // l1 > 0.005 and |l1 - l2| < 0.005
        let mut split = 0usize;  // l2 > 0.005 and (l1 - l2) > 0.005
        let mut l1_star = 0.0f64;
        let mut l2_star = 0.0f64;

        let res_vec = Arc::new(Mutex::new(Vec::with_capacity(nk)));
        let n_threads = 12usize;
        let mut hs = Vec::new();
        for tid in 0..n_threads {
            let rv = Arc::clone(&res_vec);
            let sq = seq.clone();
            hs.push(thread::spawn(move || {
                let mut local = Vec::new();
                let mut ik = tid;
                while ik < nk {
                    let x = 0.05 + (ik as f64) * 1.45 / ((nk - 1) as f64); // x = k / k*
                    let k = x * k_star;
                    let p = slice_p(k, 1.0, n_o, n_e);
                    let ma = mat_mul(&rot4(delta), &p);
                    let mb = mat_mul(&rot4(-delta), &p);
                    let (l1, l2) = lyap2_from_seq(sq.len(), |i| if sq[i] == 0 { ma } else { mb });
                    local.push((x, l1, l2));
                    ik += n_threads;
                }
                rv.lock().unwrap().extend(local);
            }));
        }
        for h in hs { h.join().unwrap(); }
        let mut rows = res_vec.lock().unwrap().clone();
        rows.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());

        for &(x, l1, l2) in &rows {
            sum_l1 += l1;
            if l1 > max_l1 { max_l1 = l1; max_x = x; max_l2 = l2; }
            if l1 > 0.005 && (l1 - l2).abs() < 0.005 { locked += 1; }
            if l2 > 0.005 && (l1 - l2) > 0.005 { split += 1; }
            if (x - 1.0).abs() < 0.002 { l1_star = l1; l2_star = l2; }
            if ["Periodic (0000...)", "Thue-Morse", "Fibonacci", "Rudin-Shapiro", "Paperfolding", "Random(seed1)"].contains(name) {
                csv_rows.push((name.to_string(), x, l1, l2));
            }
        }
        if *name == "Periodic (0000...)" { periodic_max = max_l1; }
        println!(
            "  {:16} | {:7.4} | {:7.4} | {:7.4} | {:11.4} | {:7.4} | {:7.4} | {:6.1}% | {:5.1}% | {:5.2}x",
            name, l1_star, l2_star, max_l1, max_x, max_l2, sum_l1 / (nk as f64),
            100.0 * locked as f64 / nk as f64,
            100.0 * split as f64 / nk as f64,
            max_l1 / periodic_max.max(1e-9)
        );
    }
    for (nm, x, l1, l2) in csv_rows {
        writeln!(w, "{},{:.5},{:.6},{:.6}", nm, x, l1, l2).unwrap();
    }
    println!("  Elapsed: {:.2}s", t0.elapsed().as_secs_f64());
}

fn experiment_2_sp4_chiral_harper() {
    // 4D Sp(4, R) SYMPLECTIC HARPER / ALMOST-MATHIEU FOR LIGHT!!
    // At each step j: rotate optical axis by delta_j = A * cos(2*pi*phi*j) (golden ratio phi = (sqrt(5)-1)/2)
    // Question: Is there a SHARP Aubry-Andre-like critical amplitude A_c separating
    //   ZERO amplification (l1 = l2 = 0) from KREIN-LOCKED (l1 = l2 > 0) from RANK-2 SPLIT (l1 > l2 > 0)??
    let t0 = Instant::now();
    let phi = 0.5 * (5.0f64.sqrt() - 1.0); // golden ratio conjugate!
    let n_o = 1.50f64;
    let n_e = 3.00f64;
    let k_star = 2.0 * PI / (1.0 / n_o + 1.0 / n_e);
    let n_steps = 4096usize;
    let na = 80usize;
    let nx = 160usize;

    let mut w = BufWriter::new(File::create("results/chiral_harper_sp4.csv").unwrap());
    writeln!(w, "x,A_deg,l1,l2,regime").unwrap();

    let out = Arc::new(Mutex::new(Vec::new()));
    let next_ia = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let mut hs = Vec::new();
    for _ in 0..12 {
        let out = Arc::clone(&out);
        let next_ia = Arc::clone(&next_ia);
        hs.push(thread::spawn(move || {
            loop {
                let ia = next_ia.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if ia >= na { break; }
                let a_deg = 2.0 + (ia as f64) * 178.0 / ((na - 1) as f64); // 2°..180°
                let a_rad = a_deg.to_radians();
                let mut local = Vec::with_capacity(nx);
                for ix in 0..nx {
                    let x = 0.20 + (ix as f64) * 1.60 / ((nx - 1) as f64);
                    let k = x * k_star;
                    let p = slice_p(k, 1.0, n_o, n_e);
                    let (l1, l2) = lyap2_from_seq(n_steps, |j| {
                        let d = a_rad * (2.0 * PI * phi * (j as f64)).cos();
                        mat_mul(&rot4(d), &p)
                    });
                    // Classify exact Sp(4, R) regime!
                    let regime = if l1 < 0.004 {
                        0u8 // Transparent (0, 0)
                    } else if l2 < 0.004 {
                        1u8 // Rank-1 (l1 > 0, l2 = 0)
                    } else if (l1 - l2).abs() < 0.004 {
                        2u8 // Krein-locked (l1 = l2 > 0)
                    } else {
                        3u8 // Rank-2 split (l1 > l2 > 0)
                    };
                    local.push((x, a_deg, l1, l2, regime));
                }
                out.lock().unwrap().extend(local);
            }
        }));
    }
    for h in hs { h.join().unwrap(); }
    let rows = out.lock().unwrap();
    let mut cnt = [0usize; 4];
    let mut best_k = (0.0, 0.0, 0.0, 0.0);
    let mut best_split = (0.0, 0.0, 0.0, 0.0); // x, A, l1, l2
    for &(x, a_deg, l1, l2, reg) in rows.iter() {
        cnt[reg as usize] += 1;
        if reg == 2 && l1 > best_k.2 { best_k = (x, a_deg, l1, l2); }
        if reg == 3 && (l1 - l2) > (best_split.2 - best_split.3) { best_split = (x, a_deg, l1, l2); }
        writeln!(w, "{:.4},{:.2},{:.6},{:.6},{}", x, a_deg, l1, l2, reg).unwrap();
    }
    let tot = rows.len() as f64;
    println!("\n===================================================================================");
    println!("  EXP 2: Sp(4, R) CHIRAL HARPER MAP (theta_j = A*cos(2pi*phi*j), 12,800 pts, {:.2}s)", t0.elapsed().as_secs_f64());
    println!("===================================================================================");
    println!("  Transparent (0,0) : {:5} ({:5.2}%)", cnt[0], 100.0 * cnt[0] as f64 / tot);
    println!("  Rank-1 (l1>0,l2=0): {:5} ({:5.2}%)", cnt[1], 100.0 * cnt[1] as f64 / tot);
    println!("  Krein-locked l1=l2: {:5} ({:5.2}%)", cnt[2], 100.0 * cnt[2] as f64 / tot);
    println!("  RANK-2 SPLIT l1>l2: {:5} ({:5.2}%)  <-- NEW SYMMETRY-BROKEN PHASE?!", cnt[3], 100.0 * cnt[3] as f64 / tot);
    println!("  Peak Krein-locked : x={:.4}, A={:.1}°, l1={:.5}, l2={:.5}", best_k.0, best_k.1, best_k.2, best_k.3);
    println!("  Max Rank-2 split  : x={:.4}, A={:.1}°, l1={:.5}, l2={:.5}", best_split.0, best_split.1, best_split.2, best_split.3);
}

fn experiment_3_binary_chiral_word_extremals() {
    // Exhaustive search over ALL binary chiral words of length L = 2..12 at fixed k=0.75*k*, 1.0*k*, 1.25*k*!
    // Question: Can ANY balanced or unbalanced chiral word beat the steady motor (0000...)?!
    //           AND which words yield EXACT ZERO gain (non-trivial chiral stealth words!!)?
    let n_o = 1.50f64;
    let n_e = 3.00f64;
    let delta = 30.0f64.to_radians();
    let k_star = 2.0 * PI / (1.0 / n_o + 1.0 / n_e);
    println!("\n===================================================================================");
    println!("  EXP 3: EXHAUSTIVE BINARY CHIRAL WORD SEARCH (L=2..12, A=R(+30°)P, B=R(-30°)P, rho=2.0)");
    println!("===================================================================================");
    for &x in &[0.50f64, 0.85, 1.00, 1.15, 1.35] {
        let k = x * k_star;
        let p = slice_p(k, 1.0, n_o, n_e);
        let ma = mat_mul(&rot4(delta), &p);
        let mb = mat_mul(&rot4(-delta), &p);
        let mut best_l1 = -1.0f64;
        let mut best_word = String::new();
        let mut best_len = 0usize;
        let mut steady_l1 = 0.0f64;
        let mut stealth_examples: Vec<String> = Vec::new();
        let mut total_words = 0usize;

        for len in 1..=12usize {
            let max_mask = 1usize << len;
            for mask in 0..max_mask {
                total_words += 1;
                let mut m = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];
                for bit in 0..len {
                    let s = if ((mask >> bit) & 1) == 0 { &ma } else { &mb };
                    m = mat_mul(s, &m);
                }
                let a = m[0][0] + m[1][1] + m[2][2] + m[3][3];
                let m2 = mat_mul(&m, &m);
                let tr2 = m2[0][0] + m2[1][1] + m2[2][2] + m2[3][3];
                let b = 0.5 * (a * a - tr2);
                let disc = a * a - 4.0 * b + 8.0;
                let g = if disc < 0.0 {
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
                    let mut gg = 0.0f64;
                    if s1.abs() > 2.0 { gg = gg.max((0.5 * s1.abs()).acosh()); }
                    if s2.abs() > 2.0 { gg = gg.max((0.5 * s2.abs()).acosh()); }
                    gg
                };
                let l1 = g / (len as f64);
                if len == 1 && mask == 0 { steady_l1 = l1; }
                if l1 > best_l1 + 1e-7 {
                    best_l1 = l1;
                    best_len = len;
                    best_word = (0..len).map(|bit| if ((mask >> bit) & 1) == 0 { 'L' } else { 'R' }).collect();
                }
                if len >= 4 && l1 < 1e-10 && mask != 0 && mask != max_mask - 1 && stealth_examples.len() < 2 {
                    // Check non-trivial balance or primitive word
                    let ones = mask.count_ones() as usize;
                    if ones != len / 2 || len % 2 == 1 {
                        stealth_examples.push((0..len).map(|bit| if ((mask >> bit) & 1) == 0 { 'L' } else { 'R' }).collect());
                    }
                }
            }
        }
        println!(
            "  x={:.2} | steady_motor={:.5} | BEST={:.5} ({:.2}x!) word={} (L={}) | tested={} | asym_stealth={:?}",
            x, steady_l1, best_l1, best_l1 / steady_l1.max(1e-9), best_word, best_len, total_words, stealth_examples
        );
    }
}

fn main() {
    experiment_1_aperiodic_chiral_sequences();
    experiment_2_sp4_chiral_harper();
    experiment_3_binary_chiral_word_extremals();
}
