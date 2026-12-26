use std::f64::consts::PI;

type Mat4 = [[f64; 4]; 4];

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
fn slice_p4_scaled(k: f64, n_o: f64, n_e: f64) -> Mat4 {
    let wo = k / n_o; let we = k / n_e;
    let (so, co) = wo.sin_cos();
    let (se, ce) = we.sin_cos();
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
    let p = slice_p4_scaled(k, n_o, n_e);
    let mut u = [1.0f64, 0.0, 0.0, 0.0];
    let mut v = [0.0f64, 1.0, 0.0, 0.0];
    let mut s1 = 0.0; let mut s2 = 0.0;
    for j in 0..n_steps {
        let th = PI * ((alpha_slope * (j as f64)).fract());
        let (st, ct) = th.sin_cos();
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

fn exact_word_sp4(alpha_q: usize, k: f64, n_o: f64, n_e: f64) -> (f64, f64, f64) {
    // Exact eigenvalues of M_q = prod_{j=0}^{q-1} R(pi*j/q) P(k)! Returns (l1, l2, disc_sign)
    let p = slice_p4_scaled(k, n_o, n_e);
    let mut m: Mat4 = [[1.,0.,0.,0.],[0.,1.,0.,0.],[0.,0.,1.,0.],[0.,0.,0.,1.]];
    for j in 0..alpha_q {
        let step = mat4_mul(&rot4(PI * (j as f64) / (alpha_q as f64)), &p);
        m = mat4_mul(&step, &m);
    }
    let a = m[0][0]+m[1][1]+m[2][2]+m[3][3];
    let m2 = mat4_mul(&m, &m);
    let tr2 = m2[0][0]+m2[1][1]+m2[2][2]+m2[3][3];
    let b = 0.5*(a*a - tr2);
    let disc = a*a - 4.0*b + 8.0;
    let qf = alpha_q as f64;
    if disc < 0.0 {
        let u = 0.5*a; let v = 0.5*(-disc).sqrt();
        let sr = u*u - v*v - 4.0; let si = 2.0*u*v;
        let mag = (sr*sr + si*si).sqrt();
        let rr = (0.5*(mag+sr)).max(0.0).sqrt(); let ri = (0.5*(mag-sr)).max(0.0).sqrt().copysign(si);
        let l1 = ((0.5*(u+rr)).powi(2)+(0.5*(v+ri)).powi(2)).sqrt();
        let l2 = ((0.5*(u-rr)).powi(2)+(0.5*(v-ri)).powi(2)).sqrt();
        let g = l1.max(l2).ln().max(0.0) / qf;
        (g, g, -1.0)
    } else {
        let sq = disc.sqrt();
        let s1 = 0.5*(a+sq); let s2 = 0.5*(a-sq);
        let g1 = if s1.abs()>2.0 { (0.5*s1.abs()).acosh()/qf } else { 0.0 };
        let g2 = if s2.abs()>2.0 { (0.5*s2.abs()).acosh()/qf } else { 0.0 };
        (g1.max(g2), g1.min(g2), 1.0)
    }
}

fn main() {
    println!("===========================================================================================");
    println!("  TEST 1: EXACT EVEN vs ODD q FOR alpha = 1/q (rho=2.0, 1000 exact pts in x in (0, 3))");
    println!("===========================================================================================");
    let n_o = 1.50f64; let n_e = 3.00f64;
    let k_star = 2.0 * PI / (1.0 / n_o + 1.0 / n_e);
    for q in 2..=16usize {
        let (mut lk, mut sp, mut r1, mut zr) = (0usize, 0usize, 0usize, 0usize);
        let mut mx_gap = 0.0f64;
        for ik in 0..1000 {
            let x = (ik as f64 + 0.5) * 3.0 / 1000.0;
            let (l1, l2, ds) = exact_word_sp4(q, x * k_star, n_o, n_e);
            let gap = (l1 - l2).abs();
            if gap > mx_gap { mx_gap = gap; }
            if l1 < 1e-12 { zr += 1; }
            else if ds < 0.0 { lk += 1; }
            else if l2 < 1e-12 { r1 += 1; }
            else { sp += 1; }
        }
        println!(
            "  q={:2} ({:4}) | Krein(disc<0)={:5.1}% | split={:5.1}% | rank1={:5.1}% | zero={:5.1}% | max|l1-l2|={:.5}",
            q, if q % 2 == 0 { "EVEN" } else { "ODD" },
            lk as f64/10.0, sp as f64/10.0, r1 as f64/10.0, zr as f64/10.0, mx_gap
        );
    }

    println!("\n===========================================================================================");
    println!("  TEST 2: EXACT CRITICAL BIREFRINGENCE rho_c WHERE GOLDEN SKEW-SHIFT BREAKS l1 == l2!");
    println!("===========================================================================================");
    let phi = 0.5 * (5.0f64.sqrt() - 1.0);
    for &rho in &[2.50f64, 2.80, 3.00, 3.10, 3.20, 3.30, 3.50, 3.70, 3.90, 4.20, 5.00] {
        let ks = 2.0 * PI / (1.0 + 1.0 / rho);
        let mut mx_gap = 0.0f64;
        let mut sp_cnt = 0usize;
        let mut lk_cnt = 0usize;
        let mut best_pt = (0.0, 0.0, 0.0);
        for ik in 0..300 {
            let x = (ik as f64 + 0.5) * 2.0 / 300.0;
            let (l1, l2) = lyap2_skew(16_384, phi, x * ks, 1.0, rho);
            let g = (l1 - l2).abs();
            if g > mx_gap { mx_gap = g; best_pt = (x, l1, l2); }
            if l1 > 0.002 && g > 0.002 { sp_cnt += 1; }
            else if l1 > 0.002 { lk_cnt += 1; }
        }
        println!(
            "  rho={:4.2} | locked={:5.1}% | split={:5.1}% | max|l1-l2|={:.5} @ x={:.3} ({:.4}, {:.4})",
            rho, lk_cnt as f64/3.0, sp_cnt as f64/3.0, mx_gap, best_pt.0, best_pt.1, best_pt.2
        );
    }

    println!("\n===========================================================================================");
    println!("  TEST 3: CHECKING ALGEBRAIC SOURCE OF EVEN-q EXACT l1 == l2 AT q=2, 4, 6, 8 (rho=2.0 vs 4.0)");
    println!("===========================================================================================");
    // WAIT: In M_q = prod_{j=0}^{q-1} R(pi*j/q) P(k), when q is EVEN, test disc(M_q) across rho=1.5, 2.0, 3.0, 4.0, 6.0!
    for &rho in &[1.5f64, 2.0, 3.0, 3.5, 4.0, 6.0] {
        let ks = 2.0 * PI / (1.0 + 1.0 / rho);
        let mut mx_gap_q4 = 0.0f64; let mut sp_q4 = 0usize;
        let mut mx_gap_q8 = 0.0f64; let mut sp_q8 = 0usize;
        for ik in 0..1000 {
            let x = (ik as f64 + 0.5) * 3.0 / 1000.0;
            let (a1, a2, da) = exact_word_sp4(4, x * ks, 1.0, rho);
            let (b1, b2, db) = exact_word_sp4(8, x * ks, 1.0, rho);
            if da > 0.0 && a1 > 1e-12 { mx_gap_q4 = mx_gap_q4.max(a1 - a2); sp_q4 += 1; }
            if db > 0.0 && b1 > 1e-12 { mx_gap_q8 = mx_gap_q8.max(b1 - b2); sp_q8 += 1; }
        }
        println!("  rho={:4.2} | q=4: real_unstable={:5.1}% max_gap={:.5} | q=8: real_unstable={:5.1}% max_gap={:.5}",
            rho, sp_q4 as f64/10.0, mx_gap_q4, sp_q8 as f64/10.0, mx_gap_q8);
    }
}
