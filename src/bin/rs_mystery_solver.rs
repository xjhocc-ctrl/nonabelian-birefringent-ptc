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

#[inline]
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

fn spectrum_stats(seq: &[u8], delta_deg: f64, nk: usize) -> (f64, f64, f64, f64, f64, f64) {
    // Returns (mean_l1, mean_sum, locked%, split%, rank1%, zero%)
    let n_o = 1.50f64;
    let n_e = 3.00f64;
    let k_star = 2.0 * PI / (1.0 / n_o + 1.0 / n_e);
    let d = delta_deg.to_radians();
    let mut s1 = 0.0;
    let mut s2 = 0.0;
    let mut lk = 0usize;
    let mut sp = 0usize;
    let mut r1 = 0usize;
    let mut zr = 0usize;
    for ik in 0..nk {
        let x = (ik as f64 + 0.5) * 3.0 / (nk as f64);
        let p = slice_p(x * k_star, 1.0, n_o, n_e);
        let ma = mat_mul(&rot4(d), &p);
        let mb = mat_mul(&rot4(-d), &p);
        let (l1, l2) = lyap2_seq(seq, &ma, &mb);
        s1 += l1;
        s2 += l2;
        if l1 < 0.002 { zr += 1; }
        else if l2 < 0.002 { r1 += 1; }
        else if (l1 - l2).abs() < 0.002 { lk += 1; }
        else { sp += 1; }
    }
    let nf = nk as f64;
    (s1 / nf, (s1 + s2) / nf, 100.0 * lk as f64 / nf, 100.0 * sp as f64 / nf, 100.0 * r1 as f64 / nf, 100.0 * zr as f64 / nf)
}

fn gen_rs(n: usize) -> Vec<u8> {
    (0..n).map(|i| {
        let mut x = i; let mut c = 0u32;
        while x > 0 { if (x & 3) == 3 { c += 1; } x >>= 1; }
        (c & 1) as u8
    }).collect()
}

fn gen_tm(n: usize) -> Vec<u8> { (0..n).map(|i| (i.count_ones() & 1) as u8).collect() }

fn gen_baum_sweet(n: usize) -> Vec<u8> {
    // 1 if binary expansion has no block of 0s of odd length
    (0..n).map(|i| {
        if i == 0 { return 1; }
        let mut x = i;
        let mut zeros = 0u32;
        while x > 0 {
            if (x & 1) == 0 { zeros += 1; }
            else { if (zeros & 1) == 1 { return 0; } zeros = 0; }
            x >>= 1;
        }
        1
    }).collect()
}

fn gen_golay_b(n: usize) -> Vec<u8> {
    // Classic Golay complementary pair (a, b): a' = a b, b' = a (-b)
    let mut a = vec![0u8];
    let mut b = vec![0u8];
    while a.len() < n {
        let mut na = a.clone();
        na.extend_from_slice(&b);
        let mut nb = a.clone();
        nb.extend(b.iter().map(|&x| 1 - x));
        a = na;
        b = nb;
    }
    a.truncate(n);
    a
}

fn gen_lfsr_mseq(n: usize) -> Vec<u8> {
    // Maximal-length 13-bit LFSR (period 8191, flat autocorrelation = -1/8191!)
    // Poly x^13 + x^4 + x^3 + x + 1
    let mut reg = 0x1ACEu32;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        out.push((reg & 1) as u8);
        let bit = ((reg >> 0) ^ (reg >> 1) ^ (reg >> 3) ^ (reg >> 4)) & 1;
        reg = (reg >> 1) | (bit << 12);
    }
    out
}

fn gen_legendre(n: usize, p: usize) -> Vec<u8> {
    // Quadratic residue mod prime p (flat power spectrum!)
    let mut is_qr = vec![0u8; p];
    for x in 1..p {
        is_qr[(x * x) % p] = 1;
    }
    (0..n).map(|i| is_qr[i % p]).collect()
}

fn gen_cantor(n: usize) -> Vec<u8> {
    // 1 if base-3 expansion contains no 1
    (0..n).map(|mut x| {
        while x > 0 { if x % 3 == 1 { return 0; } x /= 3; }
        1
    }).collect()
}

fn gen_debruijn_like_shuffle(src: &[u8], seed: u64) -> Vec<u8> {
    let mut v = src.to_vec();
    let mut rng = seed;
    for i in (1..v.len()).rev() {
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
        let j = (rng as usize) % (i + 1);
        v.swap(i, j);
    }
    v
}

fn gen_block_shuffle(src: &[u8], blk: usize, seed: u64) -> Vec<u8> {
    // Shuffle blocks of length `blk` — preserves ALL local k-grams inside each block!
    let nb = src.len() / blk;
    let mut order: Vec<usize> = (0..nb).collect();
    let mut rng = seed;
    for i in (1..nb).rev() {
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
        let j = (rng as usize) % (i + 1);
        order.swap(i, j);
    }
    let mut out = Vec::with_capacity(src.len());
    for &idx in &order {
        out.extend_from_slice(&src[idx * blk..(idx + 1) * blk]);
    }
    out
}

fn gen_rs_prefix_rule(n: usize, mask_bits: usize, parity_pattern: u32) -> Vec<u8> {
    // Generalized "Walsh/Boolean-run" sequence: count occurrences of 2-bit pattern `parity_pattern` (0..3) mod 2!
    let pat = parity_pattern as usize;
    (0..n).map(|i| {
        let mut x = i;
        let mut cnt = 0u32;
        while x > 0 || mask_bits > 0 {
            if (x & 3) == pat { cnt += 1; }
            x >>= 1;
            if x == 0 { break; }
        }
        (cnt & 1) as u8
    }).collect()
}

fn gen_rs_3bit(n: usize, pat: usize) -> Vec<u8> {
    (0..n).map(|i| {
        let mut x = i;
        let mut cnt = 0u32;
        while x >= 4 {
            if (x & 7) == pat { cnt += 1; }
            x >>= 1;
        }
        (cnt & 1) as u8
    }).collect()
}

fn gen_rs_nonoverlap_complement(n: usize) -> Vec<u8> {
    // Bit-reversed RS (i.e. evaluate RS on MSB->LSB? No, RS count is symmetric! Test complement of odd positions = alternating RS!)
    let rs = gen_rs(n);
    rs.iter().enumerate().map(|(i, &b)| b ^ ((i & 1) as u8)).collect()
}

fn gen_rs_xor_tm(n: usize) -> Vec<u8> {
    let rs = gen_rs(n);
    let tm = gen_tm(n);
    rs.iter().zip(tm.iter()).map(|(&a, &b)| a ^ b).collect()
}

fn experiment_1_controls_and_zoo() {
    let n = 8192usize;
    let nk = 600usize;
    let rs = gen_rs(n);
    let zoo: Vec<(&str, Vec<u8>)> = vec![
        ("Rudin-Shapiro (orig)", rs.clone()),
        ("RS ^ Alternating (0101)", gen_rs_nonoverlap_complement(n)),
        ("RS ^ Thue-Morse", gen_rs_xor_tm(n)),
        ("RS block-shuffle (blk=64)", gen_block_shuffle(&rs, 64, 0xABC123456789)),
        ("RS block-shuffle (blk=16)", gen_block_shuffle(&rs, 16, 0xABC123456789)),
        ("RS block-shuffle (blk=4)", gen_block_shuffle(&rs, 4, 0xABC123456789)),
        ("RS full-shuffle (blk=1)", gen_debruijn_like_shuffle(&rs, 0xABC123456789)),
        ("Golay (a_n)", gen_golay_b(n)),
        ("Baum-Sweet", gen_baum_sweet(n)),
        ("Cantor (no 1 in base3)", gen_cantor(n)),
        ("LFSR m-seq (p=8191)", gen_lfsr_mseq(n)),
        ("Legendre (mod 101)", gen_legendre(n, 101)),
        ("Legendre (mod 1031)", gen_legendre(n, 1031)),
        ("RS-2bit pat=01", gen_rs_prefix_rule(n, 0, 1)),
        ("RS-2bit pat=10", gen_rs_prefix_rule(n, 0, 2)),
        ("RS-3bit pat=111", gen_rs_3bit(n, 7)),
        ("RS-3bit pat=101", gen_rs_3bit(n, 5)),
        ("RS-3bit pat=110", gen_rs_3bit(n, 6)),
        ("Thue-Morse", gen_tm(n)),
        ("TM block-shuffle (blk=16)", gen_block_shuffle(&gen_tm(n), 16, 0xDEAD123456)),
        ("Random", gen_debruijn_like_shuffle(&vec![0u8; n/2].into_iter().chain(vec![1u8; n/2]).collect::<Vec<_>>(), 0xFEEDFACECAFE)),
    ];

    println!("==========================================================================================");
    println!("  EXP 1: CRACKING THE RUDIN-SHAPIRO ANOMALY (rho=2.0, delta=22.5°, N=8192, nk=600)");
    println!("==========================================================================================");
    println!("  Sequence                    |  <l1>   | <l1+l2> | locked% | split%  | rank1%  | zero%");
    for (name, seq) in &zoo {
        let (m1, ms, lk, sp, r1, zr) = spectrum_stats(seq, 22.5, nk);
        println!(
            "  {:27} | {:7.5} | {:7.5} | {:6.2}% | {:6.2}% | {:6.2}% | {:6.2}%",
            name, m1, ms, lk, sp, r1, zr
        );
    }
}

fn experiment_2_rs_exact_rg_flow() {
    // EXACT 4-STATE RUDIN-SHAPIRO RENORMALIZATION GROUP (zero approximation!)
    //   A_{m+1} = B_m A_m  (state A -> AB)
    //   B_{m+1} = C_m A_m  (state B -> AC)
    //   C_{m+1} = B_m D_m  (state C -> DB)
    //   D_{m+1} = C_m D_m  (state D -> DC)
    //   output: A,B -> +delta (ma); C,D -> -delta (mb)
    // Track Broucke discriminant disc = a^2 - 4b + 8 and exact (l1, l2) of A_m, B_m, C_m, D_m!
    println!("\n==========================================================================================");
    println!("  EXP 2: EXACT 4-STATE RUDIN-SHAPIRO RG FLOW AT x = 1.125 (delta=22.5°, rho=2.0)");
    println!("==========================================================================================");
    let n_o = 1.50f64; let n_e = 3.00f64;
    let k_star = 2.0 * PI / (1.0 / n_o + 1.0 / n_e);
    let d = 22.5f64.to_radians();
    for &x in &[0.43f64, 0.77, 1.125] {
        println!("\n  --- x = {:.3} ---", x);
        let p = slice_p(x * k_star, 1.0, n_o, n_e);
        let ma = mat_mul(&rot4(d), &p);
        let mb = mat_mul(&rot4(-d), &p);
        let (mut a, mut b, mut c, mut dm) = (ma, ma, mb, mb);
        for m in 1..=14 {
            let len = 1usize << m;
            // Apply reverse order since transfer matrix acts on the left: M(XY) = M(Y) M(X)!
            let na = mat_mul(&b, &a);
            let nb = mat_mul(&c, &a);
            let nc = mat_mul(&b, &dm);
            let nd = mat_mul(&c, &dm);
            a = na; b = nb; c = nc; dm = nd;
            // Compute exact normalized log-eigenvalues + sign of Broucke disc for A_m and D_m
            let (da, la1, la2, phia) = analyze_mat_log(&a, len as f64);
            let (dd, ld1, ld2, phid) = analyze_mat_log(&dm, len as f64);
            if m <= 12 {
                println!(
                    "    m={:2} (L={:4}) | A: disc_sign={:+} l=({:.5},{:.5}) phi={:6.2}° | D: disc_sign={:+} l=({:.5},{:.5}) phi={:6.2}°",
                    m, len, if da < 0.0 { -1 } else { 1 }, la1, la2, phia,
                    if dd < 0.0 { -1 } else { 1 }, ld1, ld2, phid
                );
            }
            // Check exact matrix identity between A_m and D_m (e.g. trace/disc/eigenvalues)!
            if m == 6 {
                let tra = a[0][0] + a[1][1] + a[2][2] + a[3][3];
                let trd = dm[0][0] + dm[1][1] + dm[2][2] + dm[3][3];
                let trb = b[0][0] + b[1][1] + b[2][2] + b[3][3];
                let trc = c[0][0] + c[1][1] + c[2][2] + c[3][3];
                println!("    [m=6 TRACES] tr(A)={:+.4e}, tr(B)={:+.4e}, tr(C)={:+.4e}, tr(D)={:+.4e}", tra, trb, trc, trd);
            }
        }
    }
}

fn analyze_mat_log(m: &Mat4, len: f64) -> (f64, f64, f64, f64) {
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
        let (mx, phi) = if m1 >= m2 { (m1, l1i.atan2(l1r).abs()) } else { (m2, l2i.atan2(l2r).abs()) };
        let g = mx.ln().max(0.0) / len;
        (disc, g, g, phi.to_degrees())
    } else {
        let sq = disc.sqrt();
        let s1 = 0.5 * (a + sq);
        let s2 = 0.5 * (a - sq);
        let g1 = if s1.abs() > 2.0 { (0.5 * s1.abs()).acosh() / len } else { 0.0 };
        let g2 = if s2.abs() > 2.0 { (0.5 * s2.abs()).acosh() / len } else { 0.0 };
        (disc, g1.max(g2), g1.min(g2), 0.0)
    }
}

fn experiment_3_all_2bit_4state_automata() {
    // HUNT FOR THE GLOBAL RECORD "MAX KREIN-LOCKED %" ACROSS:
    //   All 2-state 2-uniform substitutions (4^2 = 16) + 400 random 4-state 2-uniform deterministic automata!
    let t0 = Instant::now();
    let n = 4096usize;
    let nk = 200usize;
    let n_o = 1.50f64; let n_e = 3.00f64;
    let k_star = 2.0 * PI / (1.0 / n_o + 1.0 / n_e);
    let d = 22.5f64.to_radians();

    // Generate 1,000 random 4-state 2-uniform morphisms (state -> (s0, s1), output: 0 for {0,1}, 1 for {2,3})
    // Compute locked%, split%, mean_l1, zero%!
    let res = Arc::new(Mutex::new(Vec::new()));
    let n_cand = 600usize;
    let next = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let mut hs = Vec::new();
    for _ in 0..12 {
        let res = Arc::clone(&res);
        let next = Arc::clone(&next);
        hs.push(thread::spawn(move || {
            loop {
                let id = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if id >= n_cand { break; }
                let mut rng = 0x5A5A_A5A5_0000_0001u64 ^ ((id as u64).wrapping_mul(0x9E3779B97F4A7C15));
                let mut trans = [(0u8, 0u8); 4];
                for st in 0..4 {
                    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
                    let t0 = (rng & 3) as u8;
                    let t1 = ((rng >> 2) & 3) as u8;
                    trans[st] = (t0, t1);
                }
                // Generate sequence from state 0 by iterative substitution
                let mut s = vec![0u8];
                while s.len() < n {
                    let mut ns = Vec::with_capacity(s.len() * 2);
                    for &st in &s {
                        let (a, b) = trans[st as usize];
                        ns.push(a); ns.push(b);
                    }
                    s = ns;
                }
                s.truncate(n);
                let out_seq: Vec<u8> = s.iter().map(|&st| if st < 2 { 0 } else { 1 }).collect();
                let ones: usize = out_seq.iter().map(|&b| b as usize).sum();
                if ones < n / 4 || ones > 3 * n / 4 { continue; } // skip trivial biased/constant!

                // Evaluate spectrum
                let mut lk = 0usize; let mut sp = 0usize; let mut r1 = 0usize; let mut zr = 0usize;
                let mut m1 = 0.0; let mut ms = 0.0;
                for ik in 0..nk {
                    let x = (ik as f64 + 0.5) * 3.0 / (nk as f64);
                    let p = slice_p(x * k_star, 1.0, n_o, n_e);
                    let ma = mat_mul(&rot4(d), &p);
                    let mb = mat_mul(&rot4(-d), &p);
                    let (l1, l2) = lyap2_seq(&out_seq, &ma, &mb);
                    m1 += l1; ms += l1 + l2;
                    if l1 < 0.002 { zr += 1; }
                    else if l2 < 0.002 { r1 += 1; }
                    else if (l1 - l2).abs() < 0.002 { lk += 1; }
                    else { sp += 1; }
                }
                let nf = nk as f64;
                res.lock().unwrap().push((
                    100.0 * lk as f64 / nf,
                    100.0 * sp as f64 / nf,
                    100.0 * r1 as f64 / nf,
                    100.0 * zr as f64 / nf,
                    m1 / nf,
                    ms / nf,
                    trans,
                ));
            }
        }));
    }
    for h in hs { h.join().unwrap(); }
    let mut v = res.lock().unwrap().clone();
    v.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());

    let mut w = BufWriter::new(File::create("results/automata_4state_sweep.csv").unwrap());
    writeln!(w, "locked_pct,split_pct,rank1_pct,zero_pct,mean_l1,mean_sum,trans").unwrap();
    for r in &v {
        writeln!(w, "{:.2},{:.2},{:.2},{:.2},{:.5},{:.5},\"{:?}\"", r.0, r.1, r.2, r.3, r.4, r.5, r.6).unwrap();
    }

    println!("\n==========================================================================================");
    println!("  EXP 3: 600 RANDOM 4-STATE 2-UNIFORM AUTOMATA SWEEP ({} balanced kept, {:.2}s)", v.len(), t0.elapsed().as_secs_f64());
    println!("==========================================================================================");
    println!("  TOP 10 KREIN-LOCKED CHAMPIONS:");
    for (i, r) in v.iter().take(10).enumerate() {
        println!(
            "    #{:2}: locked={:5.1}% | split={:5.1}% | rank1={:5.1}% | zero={:5.1}% | <l1+l2>={:.5} | {:?}",
            i + 1, r.0, r.1, r.2, r.3, r.5, r.6
        );
    }
    println!("\n  TOP 5 RANK-2 SPLIT CHAMPIONS:");
    v.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    for (i, r) in v.iter().take(5).enumerate() {
        println!(
            "    #{:2}: split={:5.1}% | locked={:5.1}% | rank1={:5.1}% | zero={:5.1}% | <l1+l2>={:.5} | {:?}",
            i + 1, r.1, r.0, r.2, r.3, r.5, r.6
        );
    }
    println!("\n  (Compare: Rudin-Shapiro locked=47.0%, Random locked=0.8%, Random split=92.3%!)");
}

fn main() {
    experiment_1_controls_and_zoo();
    experiment_2_rs_exact_rg_flow();
    experiment_3_all_2bit_4state_automata();
}
