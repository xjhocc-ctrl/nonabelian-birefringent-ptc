use std::f64::consts::PI;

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
        u = nu; v = nv;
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

fn gen_golay_from_seed(a0: &[u8], b0: &[u8], target: usize) -> Vec<u8> {
    let mut a = a0.to_vec();
    let mut b = b0.to_vec();
    while a.len() < target {
        let mut na = a.clone(); na.extend_from_slice(&b);
        let mut nb = a.clone(); nb.extend(b.iter().map(|&x| 1 - x));
        a = na; b = nb;
    }
    a.truncate(target);
    a
}

fn eval_rho_delta(seq: &[u8], rho: f64, delta_deg: f64, nk: usize, x_max: f64) -> (f64, f64, f64, f64) {
    let n_o = 1.0f64; let n_e = rho;
    let k_star = 2.0 * PI / (1.0 / n_o + 1.0 / n_e);
    let d = delta_deg.to_radians();
    let tol = 0.0005f64.max(0.05 * (1.0 + ((rho - 1.0).powi(2) / (4.0 * rho)) * d.sin().powi(2)).ln());
    let mut lk = 0; let mut sp = 0; let mut r1 = 0; let mut zr = 0;
    for ik in 0..nk {
        let x = (ik as f64 + 0.5) * x_max / (nk as f64);
        let p = slice_p(x * k_star, 1.0, n_o, n_e);
        let ma = mat_mul(&rot4(d), &p);
        let mb = mat_mul(&rot4(-d), &p);
        let (l1, l2) = lyap2_seq(seq, &ma, &mb);
        if l1 < tol { zr += 1; }
        else if l2 < tol { r1 += 1; }
        else if (l1 - l2).abs() < tol { lk += 1; }
        else { sp += 1; }
    }
    let nf = nk as f64;
    (100.0 * lk as f64 / nf, 100.0 * sp as f64 / nf, 100.0 * r1 as f64 / nf, 100.0 * zr as f64 / nf)
}

fn main() {
    let n = 8192usize;
    let rs = gen_golay_from_seed(&[0], &[0], n); // Standard Golay-2 = Rudin-Shapiro!
    // Canonical Golay-10 pair (verified autocorrelation sum == 20 delta_0):
    let g10_a = [0, 0, 1, 0, 1, 0, 1, 1, 0, 0]; // + + - + - + - - + +
    let g10_b = [0, 0, 1, 0, 0, 0, 0, 0, 1, 1]; // wait verify autocorrelation first!
    let mut ac_ok = true;
    for lag in 1..10 {
        let mut s = 0i32;
        for i in 0..(10 - lag) {
            let va = if g10_a[i] == g10_a[i+lag] { 1 } else { -1 };
            let vb = if g10_b[i] == g10_b[i+lag] { 1 } else { -1 };
            s += va + vb;
        }
        if s != 0 { ac_ok = false; }
    }
    println!("Golay-10 seed check: valid={}", ac_ok);
    // Known exact Golay-10 pair:
    //   A = + + - + - + - - + +
    //   B = + + - + + + + + - -   -> actually compute it cleanly:
    //   Standard Golay-10 (0/1):
    //     A = 0,0,1,0,1,0,0,0,1,1
    //     B = 0,0,1,0,0,0,1,1,0,0  (Wait: test exact!)
    let mut found_g10: Option<(Vec<u8>, Vec<u8>)> = None;
    for ma in 0..1024u32 {
        let a: Vec<u8> = (0..10).map(|i| ((ma >> i) & 1) as u8).collect();
        if a[0] != 0 { continue; }
        for mb in 0..1024u32 {
            let b: Vec<u8> = (0..10).map(|i| ((mb >> i) & 1) as u8).collect();
            if b[0] != 0 { continue; }
            let mut ok = true;
            for lag in 1..10 {
                let mut s = 0i32;
                for i in 0..(10 - lag) {
                    s += if a[i] == a[i+lag] { 1 } else { -1 };
                    s += if b[i] == b[i+lag] { 1 } else { -1 };
                }
                if s != 0 { ok = false; break; }
            }
            if ok { found_g10 = Some((a, b)); break; }
        }
        if found_g10.is_some() { break; }
    }
    let (ga10, gb10) = found_g10.unwrap();
    let golay10 = gen_golay_from_seed(&ga10, &gb10, n);
    let mut rng = 0x123456789ABCDEFu64;
    let rnd: Vec<u8> = (0..n).map(|_| { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; (rng & 1) as u8 }).collect();

    println!("Found exact Golay-10 pair:\n  A={:?}\n  B={:?}", ga10, gb10);

    // 1. Compare RS (Golay-2) vs Golay-10 vs Random across (rho, delta)!
    println!("\n=== 1. GOLAY COMPLEMENTARY UNIVERSALITY: RS(G2) vs GOLAY-10 vs RANDOM (N=8192) ===");
    println!("   rho  | delta | G2(RS) lock/split   | Golay-10 lock/split | Random lock/split");
    for &(rho, d, xm) in &[
        (1.05f64, 15.0f64, 10.0f64),
        (1.20, 15.0, 10.0),
        (1.20, 22.5, 10.0),
        (1.50, 15.0, 5.0),
        (1.50, 22.5, 5.0),
        (2.00, 10.0, 3.0),
        (2.00, 15.0, 3.0),
        (2.00, 22.5, 3.0),
        (2.00, 30.0, 3.0),
        (3.00, 22.5, 4.0),
    ] {
        let r2 = eval_rho_delta(&rs, rho, d, 300, xm);
        let r10 = eval_rho_delta(&golay10, rho, d, 300, xm);
        let rr = eval_rho_delta(&rnd, rho, d, 300, xm);
        println!(
            "  {:5.2} | {:4.1}° | {:5.1}% / {:5.1}%     | {:5.1}% / {:5.1}%     | {:5.1}% / {:5.1}%",
            rho, d, r2.0, r2.1, r10.0, r10.1, rr.0, rr.1
        );
    }

    // 2. TEST THE EXACT "PERIOD-2 RG" HYPOTHESIS ON RS: disc(A_{2m}) < 0!
    // What fraction of ALL x in (0, 3) has disc(A_m) < 0 at m = 4, 6, 8, 10, 12, 14?!
    println!("\n=== 2. EXACT FRACTION OF x IN (0,3) WITH disc(A_m) < 0 (PURE KREIN QUARTET!) IN RS RG ===");
    let n_o = 1.50f64; let n_e = 3.00f64;
    let k_star = 2.0 * PI / (1.0 / n_o + 1.0 / n_e);
    let d = 22.5f64.to_radians();
    let nk = 1200usize;
    let mut neg_cnt = vec![0usize; 13];
    let mut neg_even_odd = vec![0usize; 13];
    for ik in 0..nk {
        let x = (ik as f64 + 0.5) * 3.0 / (nk as f64);
        let p = slice_p(x * k_star, 1.0, n_o, n_e);
        let ma = mat_mul(&rot4(d), &p);
        let mb = mat_mul(&rot4(-d), &p);
        let (mut a, mut b, mut c, mut dm) = (ma, ma, mb, mb);
        for m in 1..=12 {
            let na = mat_mul(&b, &a);
            let nb = mat_mul(&c, &a);
            let nc = mat_mul(&b, &dm);
            let nd = mat_mul(&c, &dm);
            a = na; b = nb; c = nc; dm = nd;
            let tr = a[0][0] + a[1][1] + a[2][2] + a[3][3];
            let a2 = mat_mul(&a, &a);
            let tr2 = a2[0][0] + a2[1][1] + a2[2][2] + a2[3][3];
            let bb = 0.5 * (tr * tr - tr2);
            let disc = tr * tr - 4.0 * bb + 8.0;
            if disc < 0.0 {
                neg_cnt[m] += 1;
                if m % 2 == 0 { neg_even_odd[m] += 1; }
            }
        }
    }
    for m in 1..=12 {
        println!("  m={:2} (L={:4}): disc(A_m) < 0 at {:5.1}% of the entire spectrum!", m, 1usize << m, 100.0 * neg_cnt[m] as f64 / nk as f64);
    }
}
