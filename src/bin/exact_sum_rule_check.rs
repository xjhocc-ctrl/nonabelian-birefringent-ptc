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
fn l1_plus_l2_of_mat(m: &Mat4) -> f64 {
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
        2.0 * m1.max(m2).ln().max(0.0)
    } else {
        let sq = disc.sqrt();
        let s1 = 0.5 * (a + sq);
        let s2 = 0.5 * (a - sq);
        let g1 = if s1.abs() > 2.0 { (0.5 * s1.abs()).acosh() } else { 0.0 };
        let g2 = if s2.abs() > 2.0 { (0.5 * s2.abs()).acosh() } else { 0.0 };
        g1 + g2
    }
}

fn exact_integral_word(angles_deg: &[f64], taus: &[f64], n_o: f64, n_e: f64, x_period: f64, nk: usize) -> f64 {
    let k_star = 2.0 * PI / (1.0 / n_o + 1.0 / n_e);
    let len = angles_deg.len();
    let mut sum = 0.0;
    for ik in 0..nk {
        let k = ((ik as f64 + 0.5) * x_period / (nk as f64)) * k_star;
        let mut m: Mat4 = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        for j in 0..len {
            let s = mat_mul(&rot4(angles_deg[j].to_radians()), &slice_p(k, taus[j], n_o, n_e));
            m = mat_mul(&s, &m);
        }
        sum += l1_plus_l2_of_mat(&m) / (len as f64);
    }
    sum / (nk as f64)
}

fn main() {
    // 1. EXACT MACHINE-PRECISION CHECK OF ADDITIVITY ON PERIODIC WORDS!
    //    For rho = 2/1, exact period in x is 3.0 (when taus are integers).
    //    Using nk = 12000 midpoint rule, compare exact word integral vs arithmetic mean of I(delta_j)!
    let n_o = 1.50f64;
    let n_e = 3.00f64;
    let nk = 16000usize;
    let i_single = |d: f64| exact_integral_word(&[d], &[1.0], n_o, n_e, 3.0, nk);

    println!("==================================================================================");
    println!("  EXACTNESS TEST OF ADDITIVE SUM RULE: <l1+l2>_word == mean_j I(delta_j, rho)");
    println!("  (Exact periodic eigenvalues, nk = 16,000 over full period x in [0, 3])");
    println!("==================================================================================");

    let i15 = i_single(15.0);
    let i22 = i_single(22.5);
    let i30 = i_single(30.0);
    let i45 = i_single(45.0);
    let i60 = i_single(60.0);
    let i73 = i_single(73.0);
    let i90 = i_single(90.0);
    println!("  Single-slice basis:");
    println!("    I(15°)={:.8}, I(22.5°)={:.8}, I(30°)={:.8}, I(45°)={:.8}, I(60°)={:.8}, I(73°)={:.8}, I(90°)={:.8}",
        i15, i22, i30, i45, i60, i73, i90);

    let tests: Vec<(&str, Vec<f64>, Vec<f64>, f64)> = vec![
        ("2-word [30, -30]", vec![30.0, -30.0], vec![1.0, 1.0], i30),
        ("4-word [30, 30, -30, -30]", vec![30.0, 30.0, -30.0, -30.0], vec![1.0; 4], i30),
        ("5-word [30, 30, 30, 30, -30]", vec![30.0, 30.0, 30.0, 30.0, -30.0], vec![1.0; 5], i30),
        ("2-word [15, 45]", vec![15.0, 45.0], vec![1.0, 1.0], 0.5 * (i15 + i45)),
        ("2-word [15, -45]", vec![15.0, -45.0], vec![1.0, 1.0], 0.5 * (i15 + i45)),
        ("3-word [15, -45, 73]", vec![15.0, -45.0, 73.0], vec![1.0; 3], (i15 + i45 + i73) / 3.0),
        ("4-word [0, 45, 0, -45]", vec![0.0, 45.0, 0.0, -45.0], vec![1.0; 4], 0.5 * i45),
        ("4-word [22.5, 60, -90, 15]", vec![22.5, 60.0, -90.0, 15.0], vec![1.0; 4], 0.25 * (i22 + i60 + i90 + i15)),
        ("5-word [73, -30, 0, 60, -15]", vec![73.0, -30.0, 0.0, 60.0, -15.0], vec![1.0; 5], 0.2 * (i73 + i30 + i60 + i15)),
        ("NON-UNIFORM tau=[1, 2] [30, 30]", vec![30.0, 30.0], vec![1.0, 2.0], i30),
        ("NON-UNIFORM tau=[1, 2, 3] [15,-45,73]", vec![15.0, -45.0, 73.0], vec![1.0, 2.0, 3.0], (i15 + i45 + i73) / 3.0),
        ("NON-UNIFORM tau=[1, 3] [0, 90]", vec![0.0, 90.0], vec![1.0, 3.0], 0.5 * i90),
    ];

    for (label, angs, taus, pred) in &tests {
        let got = exact_integral_word(angs, taus, n_o, n_e, 3.0, nk);
        let diff = got - pred;
        println!(
            "  {:38} | got={:.8} | pred={:.8} | diff={:+.2e}",
            label, got, pred, diff
        );
    }

    // 2. TEST WHETHER I(delta, rho) IS EQUAL TO AN EXACT CLOSED-FORM EXPRESSION!
    // Check I(90°, rho) vs rho = 1.05, 1.2, 1.5, 2.0, 3.0, 4.0, 5.0!
    println!("\n=== CHECKING I(90°, rho) vs rho (candidate: exact closed-form integral!) ===");
    for &rho in &[1.05f64, 1.20, 1.50, 2.00, 3.00, 4.00, 5.00] {
        let i90 = exact_integral_word(&[90.0], &[1.0], 1.0, rho, 20.0, 20000);
        // For delta = 90°, Q^2 is block diagonal! Each 2x2 block is P(we) * P(wo)!!
        // Wait: 1D scalar PTC with n1=1, n2=rho, equal tau=1:
        //   tr/2 = cos(a)*cos(b) - 0.5*(rho + 1/rho)*sin(a)*sin(b)
        // Average of max(0, arcosh(|tr/2|)) over (a,b) in [0, 2pi]^2!!
        // Check: does I(90, rho) equal 2 * (rho - 1)^2 / ... OR ln((1+rho)^2 / (4*rho)) = 2*ln(cosh(0.5*ln(rho)))?!
        let log_cosh = 2.0 * (0.5 * rho.ln()).cosh().ln();
        let sinh2 = (0.5 * rho.ln()).sinh().powi(2);
        let ln_1_plus = (1.0 + sinh2).ln();
        println!(
            "  rho={:4.2} | I(90°)={:.7} | 2 ln cosh(u/2)={:.7} | ratio={:.6} | sinh={:.6} | I/sinh={:.6}",
            rho, i90, log_cosh, i90 / log_cosh, (0.5 * rho.ln()).sinh(), i90 / (0.5 * rho.ln()).sinh()
        );
    }

    // 3. CRITICAL: TEST NON-INTEGER PERIODIC WORDS WITH *RATIONAL* rho = 3/2 (x_period = 5)!
    println!("\n=== CHECKING EXACTNESS ON rho = 3/2 (p+q = 5, x_period = 5.0) ===");
    let i30_b = exact_integral_word(&[30.0], &[1.0], 1.0, 1.5, 5.0, nk);
    let i60_b = exact_integral_word(&[60.0], &[1.0], 1.0, 1.5, 5.0, nk);
    let got_b = exact_integral_word(&[30.0, -60.0, 30.0], &[1.0, 1.0, 1.0], 1.0, 1.5, 5.0, nk);
    let pred_b = (2.0 * i30_b + i60_b) / 3.0;
    println!("  [30, -60, 30] @ rho=3/2 | got={:.8} | pred={:.8} | diff={:+.2e}", got_b, pred_b, got_b - pred_b);

    // 4. BREAK-TEST!! What about TWO DIFFERENT RHOs in the same word?! (e.g. slice 1 has rho=1.5, slice 2 has rho=2.5!)
    println!("\n=== BREAK-TEST: MIXED BIREFRINGENCE (rho1=1.5, rho2=2.5) ===");
    // Wait: P1 has n_o=1.5, n_e=2.25; P2 has n_o=1.5, n_e=3.75
    let g1 = exact_integral_word(&[45.0], &[1.0], 1.5, 2.25, 30.0, 20000);
    let g2 = exact_integral_word(&[45.0], &[1.0], 1.5, 3.75, 30.0, 20000);
    let mut sum_m = 0.0;
    let k_s = 2.0 * PI / (1.0 / 1.5 + 1.0 / 2.25);
    for ik in 0..20000 {
        let k = ((ik as f64 + 0.5) * 30.0 / 20000.0) * k_s;
        let m1 = mat_mul(&rot4(45f64.to_radians()), &slice_p(k, 1.0, 1.5, 2.25));
        let m2 = mat_mul(&rot4(-30f64.to_radians()), &slice_p(k, 1.0, 1.5, 3.75));
        sum_m += l1_plus_l2_of_mat(&mat_mul(&m2, &m1)) / 2.0;
    }
    let g1b = exact_integral_word(&[30.0], &[1.0], 1.5, 3.75, 30.0, 20000);
    println!("  [45°@rho1.5, -30°@rho2.5] | got={:.6} | 0.5*(I(45,1.5)+I(30,2.5))={:.6} | diff={:+.2e}",
        sum_m / 20000.0, 0.5 * (g1 + g1b), sum_m / 20000.0 - 0.5 * (g1 + g1b));
    println!("  (ref I(45,2.5)={:.6})", g2);

    // 5. BREAK-TEST!! What about 2-slice word with NON-ZERO initial angle shift:
    //    delta_1 = +30°, delta_2 = -30° is ALWAYS covered. What about ADDING AN ISOTROPIC SLICE (rho = 1.0) in between?!
    println!("\n=== CHECKING ZERO-BIREFRINGENCE / ISOTROPIC SPACER [45°@rho=2, 0°@rho=1] ===");
    let mut sum_iso = 0.0;
    let k_s2 = 2.0 * PI / (1.0 / 1.5 + 1.0 / 3.0);
    for ik in 0..nk {
        let k = ((ik as f64 + 0.5) * 6.0 / nk as f64) * k_s2;
        let m1 = mat_mul(&rot4(45f64.to_radians()), &slice_p(k, 1.0, 1.5, 3.0));
        let m2 = mat_mul(&rot4(30f64.to_radians()), &slice_p(k, 1.0, 1.5, 1.5));
        sum_iso += l1_plus_l2_of_mat(&mat_mul(&m2, &m1)) / 2.0;
    }
    println!("  [45°@rho=2, 30°@iso] | got={:.6} | 0.5*I(45,2)={:.6} | diff={:+.2e}",
        sum_iso / nk as f64, 0.5 * i45, sum_iso / nk as f64 - 0.5 * i45);
}
