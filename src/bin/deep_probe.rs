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
fn slice_propagator(k: f64, tau: f64, theta: f64, n_o: f64, n_e: f64) -> Mat4 {
    let wo = k / n_o;
    let we = k / n_e;
    let (so, co) = (wo * tau).sin_cos();
    let (se, ce) = (we * tau).sin_cos();
    let s_wo = if wo.abs() > 1e-12 { so / wo } else { tau };
    let s_we = if we.abs() > 1e-12 { se / we } else { tau };
    let (st, ct) = theta.sin_cos();
    let cc = ct * ct;
    let ss = st * st;
    let sc = st * ct;

    let d11 = co * cc + ce * ss;
    let d12 = (co - ce) * sc;
    let d22 = co * ss + ce * cc;

    let b11 = s_wo * cc + s_we * ss;
    let b12 = (s_wo - s_we) * sc;
    let b22 = s_wo * ss + s_we * cc;

    let c11 = -wo * so * cc - we * se * ss;
    let c12 = (-wo * so + we * se) * sc;
    let c22 = -wo * so * ss - we * se * cc;

    [
        [d11, d12, b11, b12],
        [d12, d22, b12, b22],
        [c11, c12, d11, d12],
        [c12, c22, d12, d22],
    ]
}

#[derive(Clone, Copy)]
struct Broucke {
    a: f64,
    b: f64,
    disc: f64,
    kind: u8,
    gain: f64,
    phi_deg: f64,
}

#[inline]
fn analyze(m: &Mat4) -> Broucke {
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
        let (max_m, phi) = if m1 >= m2 {
            (m1, l1i.atan2(l1r).abs())
        } else {
            (m2, l2i.atan2(l2r).abs())
        };
        Broucke {
            a,
            b,
            disc,
            kind: 3,
            gain: max_m.ln().max(0.0),
            phi_deg: phi.to_degrees(),
        }
    } else {
        let sq = disc.sqrt();
        let s1 = 0.5 * (a + sq);
        let s2 = 0.5 * (a - sq);
        let out1 = s1.abs() > 2.0;
        let out2 = s2.abs() > 2.0;
        let kind = match (out1, out2) {
            (false, false) => 0,
            (true, true) => 2,
            _ => 1,
        };
        let mut g = 0.0f64;
        if out1 {
            g = g.max((0.5 * s1.abs()).acosh());
        }
        if out2 {
            g = g.max((0.5 * s2.abs()).acosh());
        }
        Broucke {
            a,
            b,
            disc,
            kind,
            gain: g,
            phi_deg: 0.0,
        }
    }
}

fn check_weak_birefringence_first_band() {
    // Check EXACT weak birefringence scaling (eps = rho - 1 from 0.005 to 0.50)
    // Focus on TRUE Krein (5° < phi < 175°) vs near-real Krein vs pure Real(I/II)!
    println!("=== 1. WEAK-BIREFRINGENCE EXACT FIRST-BAND PROBE (tau=0.5/0.5, no=1.50, k in [0, 30]) ===");
    println!("    eps |  K_all% | K_deep% | RealI% | DblII% | bestK(k,th,g,phi)            | bestDeepK(k,th,g,phi)        | bestR(k,th,g)");
    for &eps in &[0.005f64, 0.01, 0.02, 0.05, 0.10, 0.20, 0.35, 0.50, 1.00] {
        let n_o = 1.50;
        let n_e = n_o * (1.0 + eps);
        let nk = 1500usize;
        let nt = 181usize;
        let mut c = [0usize; 5]; // 0,1,2,3=allK,4=deepK (5<phi<175)
        let mut bk = (0.0, 0.0, 0.0, 0.0);
        let mut bdk = (0.0, 0.0, 0.0, 0.0);
        let mut br = (0.0, 0.0, 0.0);
        for ik in 0..nk {
            let k = ((ik + 1) as f64) * 30.0 / (nk as f64);
            let p1 = slice_propagator(k, 0.5, 0.0, n_o, n_e);
            for it in 0..nt {
                let th_deg = (it as f64) * 90.0 / ((nt - 1) as f64);
                let p2 = slice_propagator(k, 0.5, th_deg.to_radians(), n_o, n_e);
                let res = analyze(&mat_mul(&p2, &p1));
                c[res.kind as usize] += 1;
                if res.kind == 3 {
                    if res.gain > bk.2 {
                        bk = (k, th_deg, res.gain, res.phi_deg);
                    }
                    if res.phi_deg > 5.0 && res.phi_deg < 175.0 {
                        c[4] += 1;
                        if res.gain > bdk.2 {
                            bdk = (k, th_deg, res.gain, res.phi_deg);
                        }
                    }
                } else if res.kind == 1 && res.gain > br.2 {
                    br = (k, th_deg, res.gain);
                }
            }
        }
        let tot = (nk * nt) as f64;
        println!(
            "  {:5.3} | {:6.2}% | {:6.2}% | {:5.2}% | {:5.2}% | ({:5.2},{:4.1}°,g={:.4},{:5.1}°) | ({:5.2},{:4.1}°,g={:.4},{:5.1}°) | ({:5.2},{:4.1}°,g={:.4})",
            eps,
            100.0 * c[3] as f64 / tot,
            100.0 * c[4] as f64 / tot,
            100.0 * c[1] as f64 / tot,
            100.0 * c[2] as f64 / tot,
            bk.0, bk.1, bk.2, bk.3,
            bdk.0, bdk.1, bdk.2, bdk.3,
            br.0, br.1, br.2
        );
    }
}

fn check_n_phase_rotating_motor() {
    // Compare N = 2, 3, 4, 5, 6, 8, 12, 24 discrete rotating optical axis!
    // Total period T = 1.0, each slice duration = 1/N, angles = j * (pi / N) (since nematic/optical axis is pi-periodic!)
    // ALSO test chirality: full revolution 2*pi/N vs half revolution pi/N!
    println!("\n=== 2. N-PHASE ROTATING OPTICAL AXIS MOTOR (T=1.0, angle_j = j*pi/N, no=1.50, ne=3.00) ===");
    println!("   N | Stable% | RealI% | DblII% | KREIN% | DeepK% | maxGain(k, kind, phi)              | k_max_gain | energy_per_T");
    for &n in &[2usize, 3, 4, 5, 6, 8, 12, 24] {
        let tau = 1.0 / (n as f64);
        let nk = 3000usize;
        let k_max = 60.0;
        let mut cnt = [0usize; 5];
        let mut best = (0.0, 0u8, 0.0, 0.0);
        let mut best_deep = (0.0, 0.0, 0.0);
        for ik in 0..nk {
            let k = ((ik + 1) as f64) * k_max / (nk as f64);
            let mut m = slice_propagator(k, tau, 0.0, 1.50, 3.00);
            for j in 1..n {
                let th = (j as f64) * std::f64::consts::PI / (n as f64);
                m = mat_mul(&slice_propagator(k, tau, th, 1.50, 3.00), &m);
            }
            let res = analyze(&m);
            cnt[res.kind as usize] += 1;
            if res.kind == 3 && res.phi_deg > 5.0 && res.phi_deg < 175.0 {
                cnt[4] += 1;
                if res.gain > best_deep.1 {
                    best_deep = (k, res.gain, res.phi_deg);
                }
            }
            if res.gain > best.2 {
                best = (k, res.kind, res.gain, res.phi_deg);
            }
        }
        let tot = nk as f64;
        println!(
            "  {:2} |  {:5.2}% | {:5.2}% | {:5.2}% | {:5.2}% | {:5.2}% | k={:5.2} kind={} g={:.4} phi={:5.1}° | deepK g={:.4} | {:6.2}x",
            n,
            100.0 * cnt[0] as f64 / tot,
            100.0 * cnt[1] as f64 / tot,
            100.0 * cnt[2] as f64 / tot,
            100.0 * cnt[3] as f64 / tot,
            100.0 * cnt[4] as f64 / tot,
            best.0, best.1, best.2, best.3,
            best_deep.1,
            (2.0 * best.2).exp()
        );
    }

    // ALSO check N=2,3,4,5,6 with angle_j = j * 2*pi/N AND test ALL fixed step angles dth in [0, 180°] for N=3!
    println!("\n=== 3. EXACT 3-PHASE CHIRAL RESONANCE PEAK SCAN (N=3, angle = 0, dth, 2*dth, no=1.50, ne=3.00) ===");
    let mut best_all = (0.0, 0.0, 0.0, 0.0, 0u8);
    let mut best_k_at_120 = Vec::new();
    for id in 0..=180 {
        let dth = id as f64;
        let mut best_d = (0.0, 0.0, 0.0, 0u8);
        for ik in 1..=2000 {
            let k = (ik as f64) * 30.0 / 2000.0;
            let p0 = slice_propagator(k, 1.0 / 3.0, 0.0, 1.50, 3.00);
            let p1 = slice_propagator(k, 1.0 / 3.0, dth.to_radians(), 1.50, 3.00);
            let p2 = slice_propagator(k, 1.0 / 3.0, (2.0 * dth).to_radians(), 1.50, 3.00);
            let res = analyze(&mat_mul(&p2, &mat_mul(&p1, &p0)));
            if res.gain > best_d.1 {
                best_d = (k, res.gain, res.phi_deg, res.kind);
            }
            if id == 120 && res.gain > 0.5 && (res.kind == 3) {
                best_k_at_120.push((k, res.gain, res.phi_deg));
            }
        }
        if best_d.1 > best_all.2 {
            best_all = (dth, best_d.0, best_d.1, best_d.2, best_d.3);
        }
    }
    println!(
        "  GLOBAL PEAK over all dth in [0°,180°], k in [0,30]: dth={:.1}°, k={:.4}, g={:.5} (energy={:.2}x/T), kind={}, phi={:.2}°",
        best_all.0, best_all.1, best_all.2, (2.0 * best_all.2).exp(), best_all.4, best_all.3
    );
    // Print top 5 peaks at dth=120° (which is equivalent to 60° mod 180°? Wait: 2*120=240=60 mod 180, so 0->120->60!)
    println!("  NOTE: dth=120° means axes (0°, 120°, 60°)! Compare dth=60°: (0°, 60°, 120°) — EXACTLY TIME-REVERSED CHIRALITY!");
    let mut best60 = (0.0, 0.0, 0.0, 0u8);
    let mut best120 = (0.0, 0.0, 0.0, 0u8);
    for ik in 1..=2000 {
        let k = (ik as f64) * 30.0 / 2000.0;
        let p0 = slice_propagator(k, 1.0 / 3.0, 0.0, 1.50, 3.00);
        let p60 = slice_propagator(k, 1.0 / 3.0, 60f64.to_radians(), 1.50, 3.00);
        let p120 = slice_propagator(k, 1.0 / 3.0, 120f64.to_radians(), 1.50, 3.00);
        let r60 = analyze(&mat_mul(&p120, &mat_mul(&p60, &p0)));
        let r120 = analyze(&mat_mul(&p60, &mat_mul(&p120, &p0)));
        if r60.gain > best60.1 { best60 = (k, r60.gain, r60.phi_deg, r60.kind); }
        if r120.gain > best120.1 { best120 = (k, r120.gain, r120.phi_deg, r120.kind); }
    }
    println!("  dth=60°  (0->60->120): peak k={:.4}, g={:.6}, kind={}, phi={:.2}°", best60.0, best60.1, best60.3, best60.2);
    println!("  dth=120° (0->120->60): peak k={:.4}, g={:.6}, kind={}, phi={:.2}°", best120.0, best120.1, best120.3, best120.2);
}

fn check_pure_krein_spectrum_at_3phase() {
    // Save the exact k-spectrum of 3-phase (0->60°->120°) vs 2-phase (0->90°) vs 2-phase (0->45°)
    // at fixed everyday birefringence (no=1.50, ne=3.00) AND weak (no=1.50, ne=1.65)!
    let mut w = BufWriter::new(File::create("results/spectrum_compare.csv").unwrap());
    writeln!(w, "k,g_2ph90,k_2ph90,g_2ph45,k_2ph45,g_3ph60,k_3ph60,phi_3ph60,g_4ph45,k_4ph45,phi_4ph45").unwrap();
    for ik in 1..=2000 {
        let k = (ik as f64) * 30.0 / 2000.0;
        // 2-phase 0->90 (scalar PTC baseline!)
        let m2_90 = mat_mul(
            &slice_propagator(k, 0.5, 90f64.to_radians(), 1.50, 3.00),
            &slice_propagator(k, 0.5, 0.0, 1.50, 3.00),
        );
        let r2_90 = analyze(&m2_90);
        // 2-phase 0->45
        let m2_45 = mat_mul(
            &slice_propagator(k, 0.5, 45f64.to_radians(), 1.50, 3.00),
            &slice_propagator(k, 0.5, 0.0, 1.50, 3.00),
        );
        let r2_45 = analyze(&m2_45);
        // 3-phase 0->60->120 (chiral motor!)
        let m3 = mat_mul(
            &slice_propagator(k, 1.0 / 3.0, 120f64.to_radians(), 1.50, 3.00),
            &mat_mul(
                &slice_propagator(k, 1.0 / 3.0, 60f64.to_radians(), 1.50, 3.00),
                &slice_propagator(k, 1.0 / 3.0, 0.0, 1.50, 3.00),
            ),
        );
        let r3 = analyze(&m3);
        // 4-phase 0->45->90->135
        let mut m4 = slice_propagator(k, 0.25, 0.0, 1.50, 3.00);
        for j in 1..4 {
            m4 = mat_mul(&slice_propagator(k, 0.25, (j as f64 * 45.0).to_radians(), 1.50, 3.00), &m4);
        }
        let r4 = analyze(&m4);
        writeln!(
            w,
            "{:.5},{:.6},{},{:.6},{},{:.6},{},{:.2},{:.6},{},{:.2}",
            k, r2_90.gain, r2_90.kind, r2_45.gain, r2_45.kind,
            r3.gain, r3.kind, r3.phi_deg, r4.gain, r4.kind, r4.phi_deg
        ).unwrap();
    }

    // ALSO check the EXACT comparison to CONTINUOUS ROTATION theta(t) = pi*t/T (N=256)!
    println!("\n=== 4. CONTINUOUS-ROTATION LIMIT (N=256, theta = j*pi/256, T=1.0, no=1.50, ne=3.00, k in [0,30]) ===");
    let mut best_c = (0.0, 0.0, 0.0, 0u8);
    let mut cnt_c = [0usize; 4];
    for ik in 1..=1000 {
        let k = (ik as f64) * 30.0 / 1000.0;
        let tau = 1.0 / 256.0;
        let mut m = slice_propagator(k, tau, 0.0, 1.50, 3.00);
        for j in 1..256 {
            let th = (j as f64) * std::f64::consts::PI / 256.0;
            m = mat_mul(&slice_propagator(k, tau, th, 1.50, 3.00), &m);
        }
        let r = analyze(&m);
        cnt_c[r.kind as usize] += 1;
        if r.gain > best_c.1 {
            best_c = (k, r.gain, r.phi_deg, r.kind);
        }
    }
    println!(
        "  Stable: {:.1}% | RealI: {:.1}% | DblII: {:.1}% | KREIN: {:.1}% | Peak: k={:.4}, g={:.5} ({:.2}x energy/T), kind={}, phi={:.2}°",
        cnt_c[0] as f64 / 10.0, cnt_c[1] as f64 / 10.0, cnt_c[2] as f64 / 10.0, cnt_c[3] as f64 / 10.0,
        best_c.0, best_c.1, (2.0 * best_c.1).exp(), best_c.3, best_c.2
    );

    // CHECK: Does N=3 have a HUGE gain peak at k ~ 18.9 even while N=256 (continuous) has ZERO gain there?!
    let k_test = 18.900;
    println!("\n=== 5. CHIRAL DISCRETE-MOTOR CHECK AT k = {:.3} (no=1.50, ne=3.00) ===", k_test);
    for &n in &[2usize, 3, 4, 5, 6, 8, 12, 32, 256] {
        let tau = 1.0 / (n as f64);
        let mut m = slice_propagator(k_test, tau, 0.0, 1.50, 3.00);
        for j in 1..n {
            m = mat_mul(&slice_propagator(k_test, tau, (j as f64) * std::f64::consts::PI / (n as f64), 1.50, 3.00), &m);
        }
        let r = analyze(&m);
        println!("  N={:3}: kind={} | g={:.5} | energy/T={:6.2}x | phi={:.2}°", n, r.kind, r.gain, (2.0 * r.gain).exp(), r.phi_deg);
    }
}

fn check_2phase_exact_ep4_and_chiral_spin() {
    // Check the EXACT 2-slice chiral gain vs angle & k at k=18.9 and weak birefringence!
    println!("\n=== 6. CHECKING NON-COMMUTATIVE 2-SLICE CHIRAL-POLARIZATION LOCKING (no=1.50, ne=1.575, eps=0.05) ===");
    let n_o = 1.50;
    let n_e = 1.575;
    // Where is the SINGLE strongest peak in k in [0, 12], th in [0, 90]?
    let mut top = (0.0, 0.0, 0.0, 0.0, 0u8);
    let mut top_real = (0.0, 0.0, 0.0);
    for ik in 1..=2000 {
        let k = (ik as f64) * 12.0 / 2000.0;
        let p1 = slice_propagator(k, 0.5, 0.0, n_o, n_e);
        for it in 0..=180 {
            let th = (it as f64) * 0.5;
            let p2 = slice_propagator(k, 0.5, th.to_radians(), n_o, n_e);
            let r = analyze(&mat_mul(&p2, &p1));
            if r.gain > top.2 {
                top = (k, th, r.gain, r.phi_deg, r.kind);
            }
            if r.kind == 1 && r.gain > top_real.2 {
                top_real = (k, th, r.gain);
            }
        }
    }
    println!(
        "  Overall peak: k={:.4}, th={:.1}°, g={:.5}, kind={}, phi={:.2}°",
        top.0, top.1, top.2, top.4, top.3
    );
    println!(
        "  Strongest RealI: k={:.4}, th={:.1}°, g={:.5}",
        top_real.0, top_real.1, top_real.2
    );
}

fn main() {
    check_weak_birefringence_first_band();
    check_n_phase_rotating_motor();
    check_pure_krein_spectrum_at_3phase();
    check_2phase_exact_ep4_and_chiral_spin();
}
