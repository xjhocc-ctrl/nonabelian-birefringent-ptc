use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

/// Exact zero-approximation 4x4 symplectic transfer matrix in Sp(4, R)
/// for Maxwell's equations in a lossless anisotropic time-varying medium:
///   d^2 D / dt^2 + k^2 * eta(t) * D = 0,   D = (Dx, Dy)
/// where eta(t) = R(theta(t)) * diag(1/no^2, 1/ne^2) * R(-theta(t)).
/// State vector: (Dx, Dy, Vx, Vy) with V = dD/dt = i*k*(z_hat x B).
/// Both D and B (hence V) are strictly continuous across instantaneous jumps in theta(t).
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
    // P = R * diag_block * R^T, where R = diag(rot2(theta), rot2(theta)).
    // Notice each 2x2 block M_ab = rot2(theta) * diag(a, b) * rot2(-theta):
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

#[inline]
fn symp_err(m: &Mat4) -> f64 {
    // J = [[0, I], [-I, 0]]. Check max |M^T J M - J|.
    let j: Mat4 = [
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0, 0.0],
        [0.0, -1.0, 0.0, 0.0],
    ];
    let mut mt = [[0.0f64; 4]; 4];
    for i in 0..4 {
        for k in 0..4 {
            mt[i][k] = m[k][i];
        }
    }
    let mtjm = mat_mul(&mat_mul(&mt, &j), m);
    let mut err = 0.0f64;
    for i in 0..4 {
        for k in 0..4 {
            err = err.max((mtjm[i][k] - j[i][k]).abs());
        }
    }
    err
}

#[derive(Clone, Copy, Debug)]
struct Broucke {
    a: f64,
    b: f64,
    disc: f64,
    /// 0 = Stable (unit circle)
    /// 1 = Type I Real-Axis Parametric Gap (one pair off +-1)
    /// 2 = Type II Double Parametric Gap (both pairs off +-1)
    /// 3 = Type III Pure Krein Quartet (complex conjugate quartet off unit circle!)
    kind: u8,
    /// Growth exponent per period g = max ln |lambda|
    gain: f64,
    /// Oscillation phase of Krein quartet (0 if not Krein)
    krein_phi: f64,
}

#[inline]
fn analyze_sp4(m: &Mat4) -> Broucke {
    let a = m[0][0] + m[1][1] + m[2][2] + m[3][3];
    let m2 = mat_mul(m, m);
    let tr2 = m2[0][0] + m2[1][1] + m2[2][2] + m2[3][3];
    let b = 0.5 * (a * a - tr2);
    let disc = a * a - 4.0 * b + 8.0;

    if disc < 0.0 {
        // Complex roots s = u +- i v
        let u = 0.5 * a;
        let v = 0.5 * (-disc).sqrt();
        // Solve lambda^2 - s lambda + 1 = 0 => lambda = (s +- sqrt(s^2 - 4)) / 2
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
            krein_phi: phi,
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
            krein_phi: 0.0,
        }
    }
}

fn scan_2slice_phase_map(
    name: &str,
    n_o: f64,
    n_e: f64,
    tau1: f64,
    tau2: f64,
    nk: usize,
    k_max: f64,
    nt: usize,
    csv_path: Option<&str>,
) {
    let t0 = Instant::now();
    // Exact symplecticity check at a nontrivial point
    let test = mat_mul(
        &slice_propagator(3.7, tau2, 0.63, n_o, n_e),
        &slice_propagator(3.7, tau1, 0.0, n_o, n_e),
    );
    let serr = symp_err(&test);

    let mut counts = [0usize; 4];
    let mut max_krein_gain = 0.0f64;
    let mut best_krein = (0.0, 0.0, 0.0, 0.0, 0.0); // k, th_deg, gain, phi_deg, disc
    let mut max_real_gain = 0.0f64;
    let mut best_real = (0.0, 0.0, 0.0);
    let mut max_dbl_gain = 0.0f64;
    let mut best_dbl = (0.0, 0.0, 0.0);
    let mut best_ep4_dist = f64::INFINITY;
    let mut best_ep4 = (0.0, 0.0, 0.0, 0.0); // k, th_deg, a, b

    // Track "paradoxical stabilization" count: k values unstable at some theta0 yet stable at larger theta!
    let mut k_unstable_at_small = vec![false; nk];
    let mut k_restabilized = vec![false; nk];
    let mut k_ever_krein = vec![false; nk];

    // Optional CSV downsampled
    let mut writer = csv_path.map(|p| {
        let mut w = BufWriter::new(File::create(p).unwrap());
        writeln!(w, "k,theta_deg,kind,gain,krein_phi_deg,a,b,disc").unwrap();
        w
    });

    for ik in 0..nk {
        let k = ((ik + 1) as f64) * k_max / (nk as f64);
        let p1 = slice_propagator(k, tau1, 0.0, n_o, n_e);
        let mut seen_unstable_small = false;
        let mut seen_stable_after = false;

        for it in 0..nt {
            let th_deg = (it as f64) * 90.0 / ((nt - 1) as f64);
            let th = th_deg.to_radians();
            let p2 = slice_propagator(k, tau2, th, n_o, n_e);
            let m = mat_mul(&p2, &p1);
            let br = analyze_sp4(&m);
            counts[br.kind as usize] += 1;

            if th_deg > 0.5 && th_deg < 30.0 && br.kind != 0 {
                seen_unstable_small = true;
            }
            if seen_unstable_small && th_deg > 30.0 && br.kind == 0 {
                seen_stable_after = true;
            }
            if br.kind == 3 {
                k_ever_krein[ik] = true;
                if br.gain > max_krein_gain {
                    max_krein_gain = br.gain;
                    best_krein = (k, th_deg, br.gain, br.krein_phi.to_degrees(), br.disc);
                }
            } else if br.kind == 1 && br.gain > max_real_gain {
                max_real_gain = br.gain;
                best_real = (k, th_deg, br.gain);
            } else if br.kind == 2 && br.gain > max_dbl_gain {
                max_dbl_gain = br.gain;
                best_dbl = (k, th_deg, br.gain);
            }

            let d_ep4 = ((br.a.abs() - 4.0).powi(2) + (br.b - 6.0).powi(2)).sqrt();
            if d_ep4 < best_ep4_dist {
                best_ep4_dist = d_ep4;
                best_ep4 = (k, th_deg, br.a, br.b);
            }

            if let Some(ref mut w) = writer {
                writeln!(
                    w,
                    "{:.5},{:.3},{},{:.6},{:.3},{:.6},{:.6},{:.6}",
                    k,
                    th_deg,
                    br.kind,
                    br.gain,
                    br.krein_phi.to_degrees(),
                    br.a,
                    br.b,
                    br.disc
                )
                .unwrap();
            }
        }
        k_unstable_at_small[ik] = seen_unstable_small;
        k_restabilized[ik] = seen_stable_after;
    }

    let total = (nk * nt) as f64;
    let restab_count = k_restabilized.iter().filter(|&&x| x).count();
    let krein_k_count = k_ever_krein.iter().filter(|&&x| x).count();
    println!(
        "\n=== {} | no={:.2}, ne={:.2}, tau=({:.2},{:.2}) | symp_err={:.2e} | {:.2}s ===",
        name,
        n_o,
        n_e,
        tau1,
        tau2,
        serr,
        t0.elapsed().as_secs_f64()
    );
    println!(
        "  Stable:   {:7} ({:5.2}%) | Real-Gap(I): {:7} ({:5.2}%) | Dbl-Gap(II): {:7} ({:5.2}%) | KREIN(III): {:7} ({:5.2}%)",
        counts[0],
        100.0 * counts[0] as f64 / total,
        counts[1],
        100.0 * counts[1] as f64 / total,
        counts[2],
        100.0 * counts[2] as f64 / total,
        counts[3],
        100.0 * counts[3] as f64 / total
    );
    println!(
        "  Best KREIN : k={:.4}, th={:.2}°, g={:.5} (e^g={:.3}x/period), phi={:.2}°, disc={:.4}",
        best_krein.0,
        best_krein.1,
        best_krein.2,
        best_krein.2.exp(),
        best_krein.3,
        best_krein.4
    );
    println!(
        "  Best REAL  : k={:.4}, th={:.2}°, g={:.5} (e^g={:.3}x/period)",
        best_real.0,
        best_real.1,
        best_real.2,
        best_real.2.exp()
    );
    println!(
        "  Best DBL   : k={:.4}, th={:.2}°, g={:.5} (e^g={:.3}x/period)",
        best_dbl.0,
        best_dbl.1,
        best_dbl.2,
        best_dbl.2.exp()
    );
    println!(
        "  Nearest EP4: k={:.4}, th={:.2}°, (a,b)=({:.5}, {:.5}), dist={:.3e}",
        best_ep4.0, best_ep4.1, best_ep4.2, best_ep4.3, best_ep4_dist
    );
    println!(
        "  Paradoxical restabilization (unstable<30° -> stable>30°): {}/{} k-values | Krein-accessible k: {}/{}",
        restab_count, nk, krein_k_count, nk
    );
}

fn scan_3slice_chiral_atlas(n_o: f64, n_e: f64) {
    // 3-slice uniform discrete rotating-axis waveplate: 0 -> theta -> 2*theta (each duration 1/3)!
    // Mimics a continuous rotating optical axis / rotating-field microwave metasurface!
    let t0 = Instant::now();
    let nk = 1000usize;
    let nt = 361usize; // 0..180 deg in 0.5 deg steps
    let k_max = 30.0;
    let mut counts = [0usize; 4];
    let mut max_krein = (0.0, 0.0, 0.0, 0.0); // k, th, g, phi
    let mut best_ep4 = (f64::INFINITY, 0.0, 0.0, 0.0, 0.0);

    for ik in 0..nk {
        let k = ((ik + 1) as f64) * k_max / (nk as f64);
        let p0 = slice_propagator(k, 1.0 / 3.0, 0.0, n_o, n_e);
        for it in 0..nt {
            let th_deg = (it as f64) * 180.0 / ((nt - 1) as f64);
            let th = th_deg.to_radians();
            let p1 = slice_propagator(k, 1.0 / 3.0, th, n_o, n_e);
            let p2 = slice_propagator(k, 1.0 / 3.0, 2.0 * th, n_o, n_e);
            let m = mat_mul(&p2, &mat_mul(&p1, &p0));
            let br = analyze_sp4(&m);
            counts[br.kind as usize] += 1;
            if br.kind == 3 && br.gain > max_krein.2 {
                max_krein = (k, th_deg, br.gain, br.krein_phi.to_degrees());
            }
            let d_ep4 = ((br.a.abs() - 4.0).powi(2) + (br.b - 6.0).powi(2)).sqrt();
            if d_ep4 < best_ep4.0 {
                best_ep4 = (d_ep4, k, th_deg, br.a, br.b);
            }
        }
    }
    let total = (nk * nt) as f64;
    println!(
        "\n=== 3-SLICE ROTATING AXIS (0 -> th -> 2th) | no={:.2}, ne={:.2} | {:.2}s ===",
        n_o,
        n_e,
        t0.elapsed().as_secs_f64()
    );
    println!(
        "  Stable: {:6} ({:5.2}%) | Real(I): {:6} ({:5.2}%) | Dbl(II): {:6} ({:5.2}%) | KREIN(III): {:6} ({:5.2}%)",
        counts[0],
        100.0 * counts[0] as f64 / total,
        counts[1],
        100.0 * counts[1] as f64 / total,
        counts[2],
        100.0 * counts[2] as f64 / total,
        counts[3],
        100.0 * counts[3] as f64 / total
    );
    println!(
        "  Best KREIN : k={:.4}, th={:.2}°, g={:.5} ({:.3}x/period), phi={:.2}°",
        max_krein.0,
        max_krein.1,
        max_krein.2,
        max_krein.2.exp(),
        max_krein.3
    );
    println!(
        "  Nearest EP4: k={:.4}, th={:.2}°, (a,b)=({:.5}, {:.5}), dist={:.3e}",
        best_ep4.1, best_ep4.2, best_ep4.3, best_ep4.4, best_ep4.0
    );
}

fn scan_theta_gain_profile_for_fixed_k(n_o: f64, n_e: f64) {
    // HUNT: For EVERY k, compare gain at theta=90° (pure scalar PTC!) vs optimal intermediate theta!
    // Can NON-ABELIAN switching beat the MAXIMUM scalar PTC gain, OR create a gap where theta=0° AND theta=90° are BOTH 100% transparent?!
    let nk = 4000usize;
    let nt = 181usize; // 0..90 deg every 0.5 deg
    let k_max = 40.0;
    let mut pure_nonabelian_gaps = 0usize; // stable at 0° AND 90°, UNSTABLE at some 0°<theta<90°!
    let mut max_pure_na = (0.0, 0.0, 0.0, 0u8, 0.0); // k, th, g, kind, phi
    let mut nonabelian_beats_90 = 0usize;
    let mut max_beat_ratio = (0.0f64, 0.0f64, 0.0f64, 0.0f64); // k, th, g_opt, g_90

    for ik in 0..nk {
        let k = ((ik + 1) as f64) * k_max / (nk as f64);
        let p1 = slice_propagator(k, 0.5, 0.0, n_o, n_e);
        let br0 = analyze_sp4(&mat_mul(&p1, &p1));
        let p90 = slice_propagator(k, 0.5, std::f64::consts::FRAC_PI_2, n_o, n_e);
        let br90 = analyze_sp4(&mat_mul(&p90, &p1));

        let mut best_g = 0.0f64;
        let mut best_th = 0.0f64;
        let mut best_kind = 0u8;
        let mut best_phi = 0.0f64;
        for it in 1..(nt - 1) {
            let th_deg = (it as f64) * 90.0 / ((nt - 1) as f64);
            let p2 = slice_propagator(k, 0.5, th_deg.to_radians(), n_o, n_e);
            let br = analyze_sp4(&mat_mul(&p2, &p1));
            if br.gain > best_g {
                best_g = br.gain;
                best_th = th_deg;
                best_kind = br.kind;
                best_phi = br.krein_phi.to_degrees();
            }
        }

        if br0.kind == 0 && br90.kind == 0 && best_g > 1e-4 {
            pure_nonabelian_gaps += 1;
            if best_g > max_pure_na.2 {
                max_pure_na = (k, best_th, best_g, best_kind, best_phi);
            }
        }
        if br90.kind != 0 && best_g > br90.gain + 1e-4 {
            nonabelian_beats_90 += 1;
            let ratio = best_g / br90.gain.max(1e-9);
            if ratio > max_beat_ratio.2 / max_beat_ratio.3.max(1e-9) {
                max_beat_ratio = (k, best_th, best_g, br90.gain);
            }
        }
    }

    println!(
        "\n=== NON-ABELIAN SUPREMACY TEST (tau=0.5/0.5, no={:.2}, ne={:.2}) ===",
        n_o, n_e
    );
    println!(
        "  PURE non-Abelian gaps (0° & 90° BOTH transparent, 0°<th<90° AMPLIFIES!): {}/{} k",
        pure_nonabelian_gaps, nk
    );
    println!(
        "    Strongest pure NA gap: k={:.4}, th={:.2}°, kind={}, g={:.5} ({:.3}x/period), phi={:.2}°",
        max_pure_na.0,
        max_pure_na.1,
        max_pure_na.3,
        max_pure_na.2,
        max_pure_na.2.exp(),
        max_pure_na.4
    );
    println!(
        "  Intermediate th BEATS th=90° scalar max: {}/{} k",
        nonabelian_beats_90, nk
    );
    println!(
        "    Largest advantage: k={:.4}, th={:.2}°, g_opt={:.5} vs g_90={:.5} ({:.2}x faster!)",
        max_beat_ratio.0,
        max_beat_ratio.1,
        max_beat_ratio.2,
        max_beat_ratio.3,
        max_beat_ratio.2 / max_beat_ratio.3.max(1e-9)
    );
}

fn scan_angle_sweep_parallel_anisotropy() {
    // Sweep birefringence ratio rho = ne/no from 1.05 (weak, everyday quartz/LC!) to 3.0 (varactor/metasurface!)
    // Find exact Krein fraction, Real fraction, and threshold where Krein appears!
    let rhos: Vec<f64> = vec![
        1.05, 1.10, 1.20, 1.35, 1.50, 1.75, 2.00, 2.50, 3.00, 4.00,
    ];
    let results = Arc::new(Mutex::new(Vec::new()));
    let mut hs = Vec::new();
    for rho in rhos {
        let res = Arc::clone(&results);
        hs.push(thread::spawn(move || {
            let n_o = 1.5;
            let n_e = n_o * rho;
            let nk = 1000usize;
            let nt = 181usize;
            let k_max = 30.0;
            let mut cnt = [0usize; 4];
            let mut max_kg = 0.0f64;
            let mut max_rg = 0.0f64;
            for ik in 0..nk {
                let k = ((ik + 1) as f64) * k_max / (nk as f64);
                let p1 = slice_propagator(k, 0.5, 0.0, n_o, n_e);
                for it in 0..nt {
                    let th = ((it as f64) * 90.0 / ((nt - 1) as f64)).to_radians();
                    let p2 = slice_propagator(k, 0.5, th, n_o, n_e);
                    let br = analyze_sp4(&mat_mul(&p2, &p1));
                    cnt[br.kind as usize] += 1;
                    if br.kind == 3 && br.gain > max_kg {
                        max_kg = br.gain;
                    }
                    if br.kind == 1 && br.gain > max_rg {
                        max_rg = br.gain;
                    }
                }
            }
            let tot = (nk * nt) as f64;
            res.lock().unwrap().push((
                rho,
                100.0 * cnt[0] as f64 / tot,
                100.0 * cnt[1] as f64 / tot,
                100.0 * cnt[2] as f64 / tot,
                100.0 * cnt[3] as f64 / tot,
                max_kg,
                max_rg,
            ));
        }));
    }
    for h in hs {
        h.join().unwrap();
    }
    let mut v = results.lock().unwrap();
    v.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    println!("\n=== BIREFRINGENCE RATIO SWEEP (no=1.50, ne=no*rho, tau=0.5/0.5, k in [0,30], th in [0,90°]) ===");
    println!("   rho | Stable% |  RealI% |   DblII% |  KREIN% | maxKreinG | maxRealG | K/R ratio");
    for (rho, s, r1, r2, kr, mkg, mrg) in v.iter() {
        println!(
            "  {:4.2} |  {:6.2} |  {:6.2} |   {:6.2} |  {:6.2} |   {:7.4} |  {:7.4} |   {:5.2}x",
            rho,
            s,
            r1,
            r2,
            kr,
            mkg,
            mrg,
            mkg / mrg.max(1e-9)
        );
    }
}

fn main() {
    fs::create_dir_all("results").unwrap();
    println!("=========================================================================");
    println!("  DiscoveryLab :: NON-ABELIAN BIREFRINGENT PHOTONIC TIME CRYSTALS Sp(4,R)");
    println!("=========================================================================");

    // 1. Everyday weak-birefringence (LC / LiNbO3-like) vs strong (varactor PCB metasurface!)
    scan_2slice_phase_map(
        "2-SLICE LC/OPTICAL (rho=1.33)",
        1.50,
        2.00,
        0.5,
        0.5,
        1200,
        30.0,
        361,
        None,
    );
    scan_2slice_phase_map(
        "2-SLICE METASURFACE (rho=2.00)",
        1.50,
        3.00,
        0.5,
        0.5,
        1200,
        30.0,
        361,
        Some("results/phase_2slice_rho2.csv"),
    );
    scan_2slice_phase_map(
        "2-SLICE ASYMMETRIC (tau=0.35/0.65, rho=2.00)",
        1.50,
        3.00,
        0.35,
        0.65,
        1200,
        30.0,
        361,
        None,
    );

    // 2. Non-Abelian supremacy test
    scan_theta_gain_profile_for_fixed_k(1.50, 2.00);
    scan_theta_gain_profile_for_fixed_k(1.50, 3.00);

    // 3. 3-slice rotating optical axis
    scan_3slice_chiral_atlas(1.50, 2.00);
    scan_3slice_chiral_atlas(1.50, 3.00);

    // 4. Parallel birefringence ratio sweep
    scan_angle_sweep_parallel_anisotropy();
}
