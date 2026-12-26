use std::f64::consts::PI;
use std::fs::File;
use std::io::{BufWriter, Write};

/// Completely INDEPENDENT numerical verification using a 1D Vector Maxwell Yee-grid FDTD!
/// Solves curl-curl Maxwell directly in (z, t) with NO transfer matrices at all:
///   dDx/dt = -dHy/dz
///   dDy/dt = +dHx/dz
///   dHx/dt = +dEy/dz
///   dEy/dt = ... wait: dBy/dt = -dEx/dz, dBx/dt = +dEy/dz  (c = mu0 = eps0 = 1)
///   E = eta(z, t) * D,  where inside slab z in [z0, z1]:
///       eta(t) = R(theta(t)) * diag(1/no^2, 1/ne^2) * R(-theta(t))
///   Outside slab: isotropic vacuum n = 1 (or host n_H = 2.0 to isolate pure temporal boundary!).
/// Launches a Gaussian wavepacket centered at:
///   1) k* (resonance m=1 of N=8 rotating axis)
///   2) 3*k* (exact stealth harmonic m=3 for rho=2/1 -> predicts 0% reflection, 100% transparency!)
///   3) smooth continuous rotation at k* (predicts collapse to ~1.0x gain!)
///   4) FINITE-THICKNESS spatial slab in vacuum (real spatial + temporal boundaries!)
fn run_fdtd_experiment(
    label: &str,
    k0: f64,
    n_cells: usize,
    dz: f64,
    slab_lo: usize,
    slab_hi: usize,
    n_bg: f64,
    n_o: f64,
    n_e: f64,
    n_phases: usize,
    t_mod_start: f64,
    t_mod_end: f64,
    t_rot: f64,
    smooth: bool,
    save_csv: Option<&str>,
) -> (f64, f64, f64) {
    // Courant number CFL = 0.5 in fastest medium (n_min = min(n_bg, n_o))
    let n_min = n_bg.min(n_o);
    let dt = 0.5 * dz * n_min;
    let total_steps = ((t_mod_end + 3.0) / dt).ceil() as usize;

    let mut dx = vec![0.0f64; n_cells];
    let mut dy = vec![0.0f64; n_cells];
    let mut bx = vec![0.0f64; n_cells]; // staggered at i + 1/2
    let mut by = vec![0.0f64; n_cells];
    let mut ex = vec![0.0f64; n_cells];
    let mut ey = vec![0.0f64; n_cells];

    // Initialize pure +z-propagating Gaussian pulse centered well inside slab (for pure-temporal test)
    // or left of slab (for finite spatial slab test)!
    let is_infinite_like = slab_lo == 0 && slab_hi == n_cells;
    let z_center = if is_infinite_like {
        (n_cells as f64) * dz * 0.5
    } else {
        (slab_lo as f64) * dz - 12.0
    };
    let sigma = 2.8; // broad enough in z to resolve resonance peak clearly (dk ~ 1/sigma ~ 0.36 << BW=4.44!)
    for i in 0..n_cells {
        let z = (i as f64) * dz;
        let env = (-(z - z_center).powi(2) / (2.0 * sigma * sigma)).exp();
        dx[i] = env * (k0 * (z - z_center)).cos();
        // Forward wave in isotropic n_bg: By = +Ex / n_bg = Dx / n_bg^3 ... wait:
        // dDx/dt = -dHy/dz, dHy/dt = -dEx/dz => for f(z - v*t) with v = 1/n_bg:
        //   -v Dx' = -Hy' => Hy = v * Dx = Dx / n_bg!
        // Staggered at z + dz/2, t + dt/2:
        let zb = z + 0.5 * dz;
        let tb = 0.5 * dt;
        let v = 1.0 / n_bg;
        let arg = zb - z_center - v * tb;
        let envb = (-arg * arg / (2.0 * sigma * sigma)).exp();
        // Wait: Dx = D, By = (1/n_bg) * D (since B = H, E = D/n^2, By = Ex/v = n_bg*Ex = D/n_bg!)
        by[i] = (1.0 / n_bg) * envb * (k0 * arg).cos();
    }

    let calc_energy = |dx: &[f64], dy: &[f64], bx: &[f64], by: &[f64], t_now: f64| -> (f64, f64, f64) {
        let active = t_now >= t_mod_start && t_now < t_mod_end;
        let th = if active {
            let phase = (t_now - t_mod_start) / t_rot;
            if smooth {
                PI * phase
            } else {
                let idx = (phase * (n_phases as f64)).floor();
                idx * PI / (n_phases as f64)
            }
        } else {
            0.0
        };
        let (st, ct) = th.sin_cos();
        let inv_no2 = 1.0 / (n_o * n_o);
        let inv_ne2 = 1.0 / (n_e * n_e);
        let inv_bg2 = 1.0 / (n_bg * n_bg);
        let mut u_tot = 0.0;
        let mut u_x = 0.0;
        let mut u_y = 0.0;
        for i in 0..n_cells {
            let (e_xi, e_yi) = if i >= slab_lo && i < slab_hi {
                let d1 = ct * dx[i] + st * dy[i];
                let d2 = -st * dx[i] + ct * dy[i];
                let e1 = d1 * inv_no2;
                let e2 = d2 * inv_ne2;
                (ct * e1 - st * e2, st * e1 + ct * e2)
            } else {
                (dx[i] * inv_bg2, dy[i] * inv_bg2)
            };
            let ux = 0.5 * (dx[i] * e_xi + by[i] * by[i]);
            let uy = 0.5 * (dy[i] * e_yi + bx[i] * bx[i]);
            u_x += ux;
            u_y += uy;
            u_tot += ux + uy;
        }
        (u_tot * dz, u_x * dz, u_y * dz)
    };

    let (u0, _, _) = calc_energy(&dx, &dy, &bx, &by, 0.0);
    let mut csv = save_csv.map(|p| {
        let mut w = BufWriter::new(File::create(p).unwrap());
        writeln!(w, "t,u_ratio,ux_ratio,uy_ratio").unwrap();
        w
    });

    let c_dt_dz = dt / dz;
    let inv_no2 = 1.0 / (n_o * n_o);
    let inv_ne2 = 1.0 / (n_e * n_e);
    let inv_bg2 = 1.0 / (n_bg * n_bg);

    for step in 0..total_steps {
        let _t_now = (step as f64) * dt;
        // Standard Yee LEAPFROG (symplectic second-order!):
        // 1) Update D(t + dt) from B(t + dt/2)
        for i in 1..n_cells - 1 {
            dx[i] -= c_dt_dz * (by[i] - by[i - 1]);
            dy[i] += c_dt_dz * (bx[i] - bx[i - 1]);
        }

        // 2) Update E(t + dt) from UPDATED D(t + dt) using constitutive tensor eta(z, t + dt)
        let t_next = _t_now + dt;
        let act_next = t_next >= t_mod_start && t_next < t_mod_end;
        let th_next = if act_next {
            let phase = (t_next - t_mod_start) / t_rot;
            if smooth {
                PI * phase
            } else {
                let idx = (phase * (n_phases as f64)).floor();
                idx * PI / (n_phases as f64)
            }
        } else {
            0.0
        };
        let (st2, ct2) = th_next.sin_cos();
        for i in 0..n_cells {
            if i >= slab_lo && i < slab_hi {
                let d1 = ct2 * dx[i] + st2 * dy[i];
                let d2 = -st2 * dx[i] + ct2 * dy[i];
                let e1 = d1 * inv_no2;
                let e2 = d2 * inv_ne2;
                ex[i] = ct2 * e1 - st2 * e2;
                ey[i] = st2 * e1 + ct2 * e2;
            } else {
                ex[i] = dx[i] * inv_bg2;
                ey[i] = dy[i] * inv_bg2;
            }
        }

        // 3) Update B(t + 3dt/2) from UPDATED E(t + dt)
        for i in 0..n_cells - 1 {
            bx[i] += c_dt_dz * (ey[i + 1] - ey[i]);
            by[i] -= c_dt_dz * (ex[i + 1] - ex[i]);
        }

        if let Some(ref mut w) = csv {
            if step % 40 == 0 {
                let (u, ux, uy) = calc_energy(&dx, &dy, &bx, &by, t_next);
                writeln!(w, "{:.4},{:.6},{:.6},{:.6}", t_next, u / u0, ux / u0, uy / u0).unwrap();
            }
        }
    }

    let t_end = (total_steps as f64) * dt;
    let (u_end, _ux_end, uy_end) = calc_energy(&dx, &dy, &bx, &by, t_end);
    let gain_x = u_end / u0;
    let gain_db = 10.0 * gain_x.log10();
    let pol_y_frac = uy_end / u_end.max(1e-30);
    println!(
        "  {:40} | U_end/U_0 = {:10.3}x ({:+6.2} dB) | Y-pol frac = {:5.1}% | dz={:.4}, dt={:.4}, steps={}",
        label, gain_x, gain_db, 100.0 * pol_y_frac, dz, dt, total_steps
    );
    (gain_x, gain_db, pol_y_frac)
}

fn main() {
    println!("===========================================================================================");
    println!("  INDEPENDENT 1D VECTOR MAXWELL YEE-GRID FDTD VERIFICATION (ZERO TRANSFER MATRICES!)");
    println!("===========================================================================================");
    let n_o = 1.50f64;
    let n_e = 3.00f64;
    let n_h = 2.00f64;
    let n_phases = 8usize;
    let t_rot = 1.0f64;
    let k_star = 2.0 * PI * (n_phases as f64) / (t_rot * (1.0 / n_o + 1.0 / n_e)); // 50.2655

    // Note: resolve k* = 50.2655 (lambda = 0.125) and 3*k* = 150.796 (lambda = 0.0417) with ~20 cells/lambda!
    // Use dz = 0.0020 (20.8 cells/lambda even at m=3!!), domain = 60.0 -> 30,000 cells!
    // Wait: 4 full rotations -> pulse travels 4.0 / 2.0 = 2.0 units (plus 6 units margin each side -> 28 units is huge!).
    // Use domain 40.0 -> 20,000 cells, super fast in Rust!
    let n_cells = 20_000usize;
    let dz = 0.0020f64;
    println!("  Domain = {:.1} units ({} cells, dz={:.4}, {:.1} cells/lambda @ m=1, {:.1} @ m=3)",
        (n_cells as f64) * dz, n_cells, dz, (2.0 * PI / k_star) / dz, (2.0 * PI / (3.0 * k_star)) / dz);

    // 1. PURE TEMPORAL N=8 MOTOR (4 rotations, t in [1.0, 5.0])
    println!("\n  --- A. Pure Temporal Modulation (4 rotations, host n_H = 2.00) ---");
    run_fdtd_experiment(
        "FDTD N=8 RESONANCE m=1 (k*=50.27)",
        k_star, n_cells, dz, 0, n_cells, n_h, n_o, n_e, n_phases, 1.0, 5.0, t_rot, false,
        Some("results/fdtd_resonance_m1.csv"),
    );
    run_fdtd_experiment(
        "FDTD N=8 SMOOTH ROTATION (k*=50.27)",
        k_star, n_cells, dz, 0, n_cells, n_h, n_o, n_e, n_phases, 1.0, 5.0, t_rot, true,
        Some("results/fdtd_smooth_collapse.csv"),
    );
    run_fdtd_experiment(
        "FDTD N=8 OFF-RESONANCE (1.15*k*)",
        1.15 * k_star, n_cells, dz, 0, n_cells, n_h, n_o, n_e, n_phases, 1.0, 5.0, t_rot, false,
        None,
    );
    run_fdtd_experiment(
        "FDTD N=8 STEALTH m=3 (3*k*=150.80)",
        3.0 * k_star, n_cells, dz, 0, n_cells, n_h, n_o, n_e, n_phases, 1.0, 5.0, t_rot, false,
        None,
    );

    // 2. FINITE-THICKNESS SPATIAL SLAB IN VACUUM (n_bg = 1.0, slab thickness = 6.0 units!)
    //    Pulse enters from left vacuum, hits the rotating-axis slab (thickness = 48 wavelengths!),
    //    and exits right vacuum! (Wait: adjust domain to 60 units so z_center=-12 fits cleanly.)
    println!("\n  --- B. Finite-Thickness Spatial Slab in VACUUM (n_bg=1.0, L_slab=16.0, pulse enters & gets pumped!) ---");
    let n_c2 = 24_000usize;
    let dz2 = 0.0025f64; // domain = 60.0 units!
    let s_lo = (22.0 / dz2) as usize;
    let s_hi = (38.0 / dz2) as usize; // slab in z in [22, 38], L=16.0
    // z_center = 10.0; arrives at slab_lo=22 at t=12.0; travels inside slab at v~0.5-0.67 (center at z=30 around t=24)
    // Turn rotation ON for 4 full cycles (t in [18.0, 22.0])? Better: k_slab = k_star, so in vacuum k_vac = k_star!
    // Wait: k is conserved ONLY across temporal boundaries, NOT spatial boundaries!
    // Across the air->slab boundary, OMEGA (frequency) is conserved: omega = k_vac / 1.0!
    // Inside the slab at th=0, our x-polarized pulse sees n_o=1.50, so k_slab = n_o * omega = n_o * k_vac!
    // To hit k_slab = k_star inside the slab, launch k_vac = k_star / n_o = 33.5103!
    let k_vac_match = k_star / n_o;
    run_fdtd_experiment(
        "SLAB VACUUM: N=8 RESONANCE (k_vac=k*/no)",
        k_vac_match, n_c2, dz2, s_lo, s_hi, 1.0, n_o, n_e, n_phases, 22.0, 26.0, t_rot, false,
        Some("results/fdtd_vacuum_slab_res.csv"),
    );
    run_fdtd_experiment(
        "SLAB VACUUM: N=8 SMOOTH    (k_vac=k*/no)",
        k_vac_match, n_c2, dz2, s_lo, s_hi, 1.0, n_o, n_e, n_phases, 22.0, 26.0, t_rot, true,
        None,
    );
    run_fdtd_experiment(
        "SLAB VACUUM: N=8 OFF-RES (1.15*k*/no)",
        1.15 * k_vac_match, n_c2, dz2, s_lo, s_hi, 1.0, n_o, n_e, n_phases, 22.0, 26.0, t_rot, false,
        None,
    );
}
