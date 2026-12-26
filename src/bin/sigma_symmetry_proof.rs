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

#[inline]
fn eval_stats(seq: &[u8], nk: usize) -> (f64, f64, f64, f64, f64) {
    // Returns (locked%, split%, rank1%, zero%, mean_l1)
    let n_o = 1.50f64; let n_e = 3.00f64;
    let k_star = 2.0 * PI / (1.0 / n_o + 1.0 / n_e);
    let d = 22.5f64.to_radians();
    let mut lk = 0; let mut sp = 0; let mut r1 = 0; let mut zr = 0; let mut m1 = 0.0;
    for ik in 0..nk {
        let x = (ik as f64 + 0.5) * 3.0 / (nk as f64);
        let p = slice_p(x * k_star, 1.0, n_o, n_e);
        let ma = mat_mul(&rot4(d), &p);
        let mb = mat_mul(&rot4(-d), &p);
        let (l1, l2) = lyap2_seq(seq, &ma, &mb);
        m1 += l1;
        if l1 < 0.002 { zr += 1; }
        else if l2 < 0.002 { r1 += 1; }
        else if (l1 - l2).abs() < 0.002 { lk += 1; }
        else { sp += 1; }
    }
    let nf = nk as f64;
    (100.0 * lk as f64 / nf, 100.0 * sp as f64 / nf, 100.0 * r1 as f64 / nf, 100.0 * zr as f64 / nf, m1 / nf)
}

fn gen_sigma_4state(rule_a: (u8, u8), rule_b: (u8, u8), n: usize) -> Vec<u8> {
    // EXACT chiral-mirror Sigma-symmetric 4-state morphism!
    // Dual states: dual(0)=3, dual(1)=2, dual(2)=1, dual(3)=0 (so A<->D, B<->C)!
    // Output: 0,1 -> 0 (+delta), 2,3 -> 1 (-delta).
    let trans = [
        rule_a,
        rule_b,
        (3 - rule_b.0, 3 - rule_b.1),
        (3 - rule_a.0, 3 - rule_a.1),
    ];
    let mut s = vec![0u8];
    while s.len() < n {
        let mut ns = Vec::with_capacity(s.len() * 2);
        for &st in &s {
            let (x, y) = trans[st as usize];
            ns.push(x); ns.push(y);
        }
        s = ns;
    }
    s.truncate(n);
    s.into_iter().map(|st| if st < 2 { 0 } else { 1 }).collect()
}

fn main() {
    // EXHAUSTIVE CHECK OF ALL 16 x 16 = 256 CHIRAL-MIRROR SIGMA-SYMMETRIC 4-STATE MORPHISMS!
    // (Every single one satisfies D = Sigma A Sigma, C = Sigma B Sigma!)
    // Filter out trivial periodic/biased ones (keep all non-trivial balanced sequences).
    let n = 4096usize;
    let nk = 240usize;
    let mut results = Vec::new();
    let mut seen_prefixes = std::collections::HashSet::new();

    for a0 in 0..4u8 {
        for a1 in 0..4u8 {
            for b0 in 0..4u8 {
                for b1 in 0..4u8 {
                    let seq = gen_sigma_4state((a0, a1), (b0, b1), n);
                    let ones: usize = seq.iter().map(|&x| x as usize).sum();
                    if ones < n / 4 || ones > 3 * n / 4 { continue; }
                    // Deduplicate identical sequences
                    let sig: Vec<u8> = seq[..64].to_vec();
                    if !seen_prefixes.insert(sig) { continue; }
                    // Skip simple periodic (period <= 8)
                    let mut periodic = false;
                    for p in 1..=8usize {
                        if (p..256).all(|i| seq[i] == seq[i - p]) { periodic = true; break; }
                    }
                    if periodic { continue; }
                    let (lk, sp, r1, zr, m1) = eval_stats(&seq, nk);
                    results.push((lk, sp, r1, zr, m1, (a0, a1), (b0, b1), seq[..16].to_vec()));
                }
            }
        }
    }

    results.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    let mean_lk: f64 = results.iter().map(|r| r.0).sum::<f64>() / results.len() as f64;
    let mean_sp: f64 = results.iter().map(|r| r.1).sum::<f64>() / results.len() as f64;
    let over_40 = results.iter().filter(|r| r.0 >= 40.0).count();
    let over_50 = results.iter().filter(|r| r.0 >= 50.0).count();
    let over_60 = results.iter().filter(|r| r.0 >= 60.0).count();

    println!("==========================================================================================");
    println!("  EXHAUSTIVE SIGMA-SYMMETRIC 4-STATE MORPHISM CENSUS ({} unique non-periodic rules)", results.len());
    println!("==========================================================================================");
    println!("  Population mean: locked = {:.2}% | split = {:.2}%", mean_lk, mean_sp);
    println!("  Count with locked >= 40%: {} | >= 50%: {} | >= 60%: {}", over_40, over_50, over_60);
    println!("\n  TOP 20 CHIRAL KREIN-LOCKED CHAMPIONS:");
    for (i, r) in results.iter().take(20).enumerate() {
        let word: String = r.7.iter().map(|&b| if b == 0 { '+' } else { '-' }).collect();
        println!(
            "    #{:2}: locked={:5.1}% | split={:5.1}% | rank1={:5.1}% | zero={:5.1}% | <l1>={:.5} | A->{:?} B->{:?} | {}",
            i + 1, r.0, r.1, r.2, r.3, r.4, r.5, r.6, word
        );
    }

    // ALSO check if the TOP champion beats RS even at 65,536 steps!
    if let Some(top) = results.first() {
        let n_big = 16_384usize;
        let seq_top = gen_sigma_4state(top.5, top.6, n_big);
        let (lk, sp, r1, zr, m1) = eval_stats(&seq_top, 600);
        println!("\n  HIGH-RES CHECK (16,384 steps, nk=600) OF #1 CHAMPION A->{:?} B->{:?}:", top.5, top.6);
        println!("    locked={:.2}% | split={:.2}% | rank1={:.2}% | zero={:.2}% | <l1>={:.5}", lk, sp, r1, zr, m1);

        // Compare directly against Golay/RS rule: A->(0,1), B->(0,2)
        let seq_rs = gen_sigma_4state((0, 1), (0, 2), n_big);
        let (lk_r, sp_r, r1_r, zr_r, m1_r) = eval_stats(&seq_rs, 600);
        println!("  HIGH-RES CHECK OF RUDIN-SHAPIRO A->(0,1) B->(0,2):");
        println!("    locked={:.2}% | split={:.2}% | rank1={:.2}% | zero={:.2}% | <l1>={:.5}", lk_r, sp_r, r1_r, zr_r, m1_r);
    }

    // Save CSV of full census
    let mut w = BufWriter::new(File::create("results/sigma_4state_census.csv").unwrap());
    writeln!(w, "locked_pct,split_pct,rank1_pct,zero_pct,mean_l1,a0,a1,b0,b1").unwrap();
    for r in &results {
        writeln!(w, "{:.2},{:.2},{:.2},{:.2},{:.5},{},{},{},{}",
            r.0, r.1, r.2, r.3, r.4, r.5.0, r.5.1, r.6.0, r.6.1).unwrap();
    }
}
