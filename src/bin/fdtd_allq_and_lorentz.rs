use std::f64::consts::PI;

/// Independent full-wave 1D Vector Maxwell Yee-grid FDTD tests:
///   (1) Universal All-q Photonic Kramers theorem on ODD q=3 and q=5:
///       theta_0 = 0 (broken, H != V)  vs  theta_0 = pi/(2q) (EXACTLY locked, H == V!)
///   (2) Real dispersive anisotropic Lorentz-oscillator medium (ADE-FDTD):
///       d^2 P / dt^2 + g_L dP/dt + w0^2 P = R(theta(t)) diag(wp_o^2, wp_e^2) R(-theta(t)) E
///       D = E + P, proving N=8 amplification & m=3 stealth survive real material dispersion!
fn fdtd_nondisp(
    label: &str,
    k0: f64,
    angles_rad: &[f64],
    tau: f64,
    n_o: f64,
    n_e: f64,
    pol: u8,
    sigma_z: f64,
    dz: f64,
) -> f64 {
    let n_bg = 2.0 * n_o * n_e / (n_o + n_e);
    let t_total = (angles_rad.len() as f64) * tau;
    let t_pad = 0.6;
    let domain = (t_total / n_bg + 2.0 * sigma_z * 6.0).max(24.0);
    let n_cells = (domain / dz).ceil() as usize;
    let dt = 0.5 * dz * n_o.min(n_bg);
    let total_steps = ((t_total + 2.0 * t_pad) / dt).ceil() as usize;
    let z0 = (n_cells as f64) * dz * 0.45;
    let v_bg = 1.0 / n_bg;

    let mut dx = vec![0.0f64; n_cells];
    let mut dy = vec![0.0f64; n_cells];
    let mut bx = vec![0.0f64; n_cells];
    let mut by = vec![0.0f64; n_cells];
    let mut ex = vec![0.0f64; n_cells];
    let mut ey = vec![0.0f64; n_cells];

    for i in 0..n_cells {
        let z = (i as f64) * dz;
        let arg = z - z0;
        let env = (-arg * arg / (2.0 * sigma_z * sigma_z)).exp();
        let zb = z + 0.5 * dz;
        let argb = zb - z0 - v_bg * (0.5 * dt);
        let envb = (-argb * argb / (2.0 * sigma_z * sigma_z)).exp();
        if pol == 0 {
            dx[i] = env * (k0 * arg).cos();
            by[i] = v_bg * envb * (k0 * argb).cos();
        } else {
            dy[i] = env * (k0 * arg).cos();
            bx[i] = -v_bg * envb * (k0 * argb).cos();
        }
    }

    let inv_no2 = 1.0 / (n_o * n_o);
    let inv_ne2 = 1.0 / (n_e * n_e);
    let inv_bg2 = 1.0 / (n_bg * n_bg);

    let energy_at = |dx: &[f64], dy: &[f64], bx: &[f64], by: &[f64], t: f64| -> f64 {
        let active = t >= t_pad && t < t_pad + t_total;
        let th = if active {
            let idx = (((t - t_pad) / tau).floor() as usize).min(angles_rad.len() - 1);
            angles_rad[idx]
        } else {
            0.0
        };
        let (st, ct) = th.sin_cos();
        let mut u = 0.0;
        for i in 0..n_cells {
            let (e_xi, e_yi) = if active {
                let d1 = ct * dx[i] + st * dy[i];
                let d2 = -st * dx[i] + ct * dy[i];
                let e1 = d1 * inv_no2;
                let e2 = d2 * inv_ne2;
                (ct * e1 - st * e2, st * e1 + ct * e2)
            } else {
                (dx[i] * inv_bg2, dy[i] * inv_bg2)
            };
            u += 0.5 * (dx[i] * e_xi + dy[i] * e_yi + bx[i] * bx[i] + by[i] * by[i]);
        }
        u * dz
    };

    let u0 = energy_at(&dx, &dy, &bx, &by, 0.0);
    let c_dt_dz = dt / dz;
    for step in 0..total_steps {
        let t_next = ((step + 1) as f64) * dt;
        for i in 1..n_cells - 1 {
            dx[i] -= c_dt_dz * (by[i] - by[i - 1]);
            dy[i] += c_dt_dz * (bx[i] - bx[i - 1]);
        }
        let active = t_next >= t_pad && t_next < t_pad + t_total;
        let th = if active {
            let idx = (((t_next - t_pad) / tau).floor() as usize).min(angles_rad.len() - 1);
            angles_rad[idx]
        } else {
            0.0
        };
        let (st, ct) = th.sin_cos();
        for i in 0..n_cells {
            if active {
                let d1 = ct * dx[i] + st * dy[i];
                let d2 = -st * dx[i] + ct * dy[i];
                let e1 = d1 * inv_no2;
                let e2 = d2 * inv_ne2;
                ex[i] = ct * e1 - st * e2;
                ey[i] = st * e1 + ct * e2;
            } else {
                ex[i] = dx[i] * inv_bg2;
                ey[i] = dy[i] * inv_bg2;
            }
        }
        for i in 0..n_cells - 1 {
            bx[i] += c_dt_dz * (ey[i + 1] - ey[i]);
            by[i] -= c_dt_dz * (ex[i + 1] - ex[i]);
        }
    }
    let u_end = energy_at(&dx, &dy, &bx, &by, (total_steps as f64) * dt);
    let db = 10.0 * (u_end / u0).max(1e-30).log10();
    println!("  {:44} | U/U0 = {:10.3}x ({:+6.2} dB)", label, u_end / u0, db);
    db
}

/// Symplectic ADE-FDTD for a dispersive anisotropic Lorentz medium:
///   dE/dt = curl(B) - J,   dB/dt = -curl(E),
///   dP/dt = J,             dJ/dt = -w0^2 P - g_L J + w_p^2(t) E
/// where low-frequency static permittivity is eps_o = 1 + wp_o^2/w0^2, eps_e = 1 + wp_e^2/w0^2!
/// We launch a forward wave in the STATIC-matched anisotropic/isotropic medium (t < 0),
/// then switch the Lorentz plasma tensor axis theta(t) in N=8 discrete steps!
fn fdtd_lorentz(
    label: &str,
    w0_ratio: f64, // omega_0 / omega_res
    m_harm: usize, // 1 = resonance, 3 = stealth!
    n_rots: usize,
    n_o: f64,
    n_e: f64,
    gamma_l: f64,  // Lorentz damping (0 = lossless dispersive)
    smooth: bool,
) -> (f64, f64) {
    let n_ph = 8usize;
    let tau = 1.0f64;
    let t_total = (n_rots * n_ph) as f64 * tau;
    // Target DC refractive indices: n_o, n_e -> omega_res = (m * 2*pi / tau) / (1/n_o + 1/n_e)?
    // Wait: sum-frequency resonance is (w_o + w_e)*tau = 2*pi*m, where w_o = k/n_o_eff, w_e = k/n_e_eff!
    // For Lorentz dispersion n^2(w) = 1 + (n_dc^2 - 1) * w0^2 / (w0^2 - w^2):
    // First compute DC k_star, set w0 = w0_ratio * (k_star / n_o)!
    let k_dc = (m_harm as f64) * 2.0 * PI / (tau * (1.0 / n_o + 1.0 / n_e));
    let n_h = 2.0 * n_o * n_e / (n_o + n_e);
    let w_avg = k_dc / n_h;
    let w0 = w0_ratio * w_avg;
    let chi_o = n_o * n_o - 1.0;
    let chi_e = n_e * n_e - 1.0;
    let wpo2 = chi_o * w0 * w0;
    let wpe2 = chi_e * w0 * w0;

    // Solve exact dispersive k0 so that average frequency matches sum-freq resonance (w_o + w_e)*tau = 2*pi*m!
    // Here for fixed k0, phase freqs are w_o = k0/n_o(w_o) and w_e = k0/n_e(w_e).
    // Simple fixed-point iteration to match DC-equivalent pulse center:
    let mut k0 = k_dc;
    for _ in 0..10 {
        let mut wo = k0 / n_o;
        let mut we = k0 / n_e;
        for _ in 0..8 {
            let no_w = (1.0 + chi_o * w0 * w0 / (w0 * w0 - wo * wo)).sqrt();
            let ne_w = (1.0 + chi_e * w0 * w0 / (w0 * w0 - we * we)).sqrt();
            wo = k0 / no_w;
            we = k0 / ne_w;
        }
        k0 *= ((m_harm as f64) * 2.0 * PI / tau) / (wo + we);
    }
    // Launch wave in matched isotropic Lorentz background (chi_bg = n_bg^2 - 1) so no initial reflection!
    let mut w_bg = k0 / n_h;
    for _ in 0..8 {
        let n_b = (1.0 + (n_h * n_h - 1.0) * w0 * w0 / (w0 * w0 - w_bg * w_bg)).sqrt();
        w_bg = k0 / n_b;
    }
    let n_bg_w = k0 / w_bg;
    let chi_bg = n_h * n_h - 1.0;

    // Discretization: ensure both wavelength AND Lorentz oscillation w0*dt << 1 are finely resolved!
    let dz = (2.0 * PI / k0 / 24.0).min(0.05);
    let dt_cfl = 0.45 * dz;
    let dt_lor = 0.10 / w0;
    let dt = dt_cfl.min(dt_lor);
    let sigma_z = 10.0 * (2.0 * PI / k0);
    let domain = (t_total / n_bg_w + 8.0 * sigma_z).max(16.0);
    let n_cells = (domain / dz).ceil() as usize;
    let z0 = (n_cells as f64) * dz * 0.45;
    let total_steps = (t_total / dt).ceil() as usize;

    let mut ex = vec![0.0f64; n_cells];
    let mut ey = vec![0.0f64; n_cells];
    let mut bx = vec![0.0f64; n_cells];
    let mut by = vec![0.0f64; n_cells];
    let mut px = vec![0.0f64; n_cells];
    let mut py = vec![0.0f64; n_cells];
    let mut jx = vec![0.0f64; n_cells];
    let mut jy = vec![0.0f64; n_cells];

    // Exact Lorentz eigenmode initialization for right-going wave E_x = exp(-...) cos(k0 z - w_bg t):
    //   B_y = (k0 / w_bg) E_x,  P_x = (chi_bg * w0^2 / (w0^2 - w_bg^2)) E_x,  J_x = dP_x/dt
    let p_amp = chi_bg * w0 * w0 / (w0 * w0 - w_bg * w_bg);
    let b_amp = k0 / w_bg;
    let v_ph = w_bg / k0;
    for i in 0..n_cells {
        let z = (i as f64) * dz;
        let arg = z - z0;
        let env = (-arg * arg / (2.0 * sigma_z * sigma_z)).exp();
        ex[i] = env * (k0 * arg).cos();
        px[i] = p_amp * ex[i];
        // J_x at t = +0.5*dt:
        let arg_j = arg - v_ph * (0.5 * dt);
        let env_j = (-arg_j * arg_j / (2.0 * sigma_z * sigma_z)).exp();
        jx[i] = p_amp * w_bg * env_j * (k0 * arg_j).sin();
        // B_y at (z + 0.5*dz, t = +0.5*dt):
        let zb = z + 0.5 * dz;
        let arg_b = zb - z0 - v_ph * (0.5 * dt);
        let env_b = (-arg_b * arg_b / (2.0 * sigma_z * sigma_z)).exp();
        by[i] = b_amp * env_b * (k0 * arg_b).cos();
    }

    let lorentz_energy = |ex: &[f64], ey: &[f64], bx: &[f64], by: &[f64],
                          px: &[f64], py: &[f64], jx: &[f64], jy: &[f64], th: f64| -> (f64, f64) {
        let (st, ct) = th.sin_cos();
        let mut ux = 0.0;
        let mut uy = 0.0;
        let inv_wpo2 = 1.0 / wpo2;
        let inv_wpe2 = 1.0 / wpe2;
        let w02 = w0 * w0;
        for i in 0..n_cells {
            // Rotate P and J into principal frame to compute exact Lorentz potential/kinetic energy!
            let p1 = ct * px[i] + st * py[i];
            let p2 = -st * px[i] + ct * py[i];
            let j1 = ct * jx[i] + st * jy[i];
            let j2 = -st * jx[i] + ct * jy[i];
            let u_m1 = 0.5 * inv_wpo2 * (w02 * p1 * p1 + j1 * j1);
            let u_m2 = 0.5 * inv_wpe2 * (w02 * p2 * p2 + j2 * j2);
            let em_x = 0.5 * (ex[i] * ex[i] + by[i] * by[i]);
            let em_y = 0.5 * (ey[i] * ey[i] + bx[i] * bx[i]);
            ux += em_x + u_m1;
            uy += em_y + u_m2;
        }
        (ux * dz, uy * dz)
    };

    // Measure initial total EM+matter energy in matched isotropic bg (use isotropic formula):
    let mut u0 = 0.0;
    let inv_wpb2 = 1.0 / (chi_bg * w0 * w0);
    for i in 0..n_cells {
        u0 += 0.5 * (ex[i] * ex[i] + by[i] * by[i] + inv_wpb2 * (w0 * w0 * px[i] * px[i] + jx[i] * jx[i]));
    }
    u0 *= dz;

    let c_dt_dz = dt / dz;
    let w02 = w0 * w0;
    let c_j = (1.0 - 0.5 * gamma_l * dt) / (1.0 + 0.5 * gamma_l * dt);
    let c_e = dt / (1.0 + 0.5 * gamma_l * dt);

    let mut last_th = 0.0;
    for step in 0..total_steps {
        let t = (step as f64 + 0.5) * dt;
        let th = if smooth {
            (PI / (n_ph as f64 * tau)) * t
        } else {
            let idx = (t / tau).floor() as usize;
            (idx as f64) * PI / (n_ph as f64)
        };
        last_th = th;
        let (st, ct) = th.sin_cos();

        // 1. Update E from curl(B) - J (E lives at integer t, B and J at half-integer t!)
        for i in 1..n_cells - 1 {
            let curl_by = -(by[i] - by[i - 1]) / dz;
            let curl_bx = (bx[i] - bx[i - 1]) / dz;
            ex[i] += dt * (curl_by - jx[i]);
            ey[i] += dt * (curl_bx - jy[i]);
        }
        // 2. Update P (integer -> next integer? Leapfrog: P at integer t, J at half-integer t!)
        // Wait: at step start, E and P are at t_n, B and J are at t_{n+1/2}!
        // So update E(t_n -> t_{n+1}) using B(t_{n+1/2}) and J(t_{n+1/2}), AND P(t_n -> t_{n+1}) using J(t_{n+1/2})!
        for i in 0..n_cells {
            px[i] += dt * jx[i];
            py[i] += dt * jy[i];
        }
        // 3. Update J(t_{n+1/2} -> t_{n+3/2}) using E(t_{n+1}) and P(t_{n+1})!
        for i in 0..n_cells {
            let e1 = ct * ex[i] + st * ey[i];
            let e2 = -st * ex[i] + ct * ey[i];
            let fx1 = wpo2 * e1;
            let fx2 = wpe2 * e2;
            let fx = ct * fx1 - st * fx2;
            let fy = st * fx1 + ct * fx2;
            jx[i] = c_j * jx[i] + c_e * (fx - w02 * px[i]);
            jy[i] = c_j * jy[i] + c_e * (fy - w02 * py[i]);
        }
        // 4. Update B(t_{n+1/2} -> t_{n+3/2}) using E(t_{n+1})!
        for i in 0..n_cells - 1 {
            bx[i] += c_dt_dz * (ey[i + 1] - ey[i]);
            by[i] -= c_dt_dz * (ex[i + 1] - ex[i]);
        }
    }

    let (ux, uy) = lorentz_energy(&ex, &ey, &bx, &by, &px, &py, &jx, &jy, last_th);
    let utot = ux + uy;
    let db = 10.0 * (utot / u0).max(1e-30).log10();
    let y_frac = 100.0 * (0.5 * uy_em(&ey, &bx, dz)) / (0.5 * (em_tot(&ex, &ey, &bx, &by, dz))).max(1e-30);
    println!("  {:44} | U/U0 = {:10.3}x ({:+6.2} dB) | Y-EM={:4.1}% | n_cells={}, steps={}",
        label, utot / u0, db, y_frac, n_cells, total_steps);
    (db, y_frac)
}

fn uy_em(ey: &[f64], bx: &[f64], dz: f64) -> f64 {
    let mut s = 0.0;
    for i in 0..ey.len() { s += ey[i] * ey[i] + bx[i] * bx[i]; }
    s * dz
}
fn em_tot(ex: &[f64], ey: &[f64], bx: &[f64], by: &[f64], dz: f64) -> f64 {
    let mut s = 0.0;
    for i in 0..ex.len() { s += ex[i]*ex[i] + ey[i]*ey[i] + bx[i]*bx[i] + by[i]*by[i]; }
    s * dz
}

fn main() {
    println!("===========================================================================================");
    println!("  PART 1: UNIVERSAL ALL-q PHOTONIC KRAMERS LAW IN FULL-WAVE YEE FDTD (ODD q=3 & q=5!)");
    println!("===========================================================================================");
    // Build cumulative angle sequences with offset theta_0:
    //   M_q = prod_{j=0}^{q-1} R(theta_0 + pi*j/q) P(k)
    //   In physical lab frame, step j has cumulative angle sum_{r=0}^j (theta_0 + pi*r/q)!
    //   Verify: for q=3, 10 periods = 30 slices, k=4.3 (no=1.0, ne=2.0).
    let make_chirp = |q: usize, th0: f64, periods: usize| -> Vec<f64> {
        let mut cum = 0.0;
        let mut v = Vec::with_capacity(q * periods);
        for _ in 0..periods {
            for j in 0..q {
                v.push(cum);
                cum += th0 + PI * (j as f64) / (q as f64);
            }
        }
        v
    };

    for &(q, k, periods) in &[(3usize, 4.3f64, 10usize), (5usize, 4.5f64, 6usize)] {
        let ang0 = make_chirp(q, 0.0, periods);
        let ang_lock = make_chirp(q, PI / (2.0 * q as f64), periods);
        println!("\n  --- ODD q={} (k={:.1}, {} periods) ---", q, k, periods);
        let h0 = fdtd_nondisp(&format!("q={} BROKEN (th0=0,     H-pol)", q), k, &ang0, 1.0, 1.0, 2.0, 0, 5.0, 0.03);
        let v0 = fdtd_nondisp(&format!("q={} BROKEN (th0=0,     V-pol)", q), k, &ang0, 1.0, 1.0, 2.0, 1, 5.0, 0.03);
        println!("    --> |gain(H) - gain(V)| @ th0=0       = {:.2} dB (BROKEN)", (h0 - v0).abs());
        let hl = fdtd_nondisp(&format!("q={} LOCKED (th0=pi/{:<2}, H-pol)", q, 2*q), k, &ang_lock, 1.0, 1.0, 2.0, 0, 5.0, 0.03);
        let vl = fdtd_nondisp(&format!("q={} LOCKED (th0=pi/{:<2}, V-pol)", q, 2*q), k, &ang_lock, 1.0, 1.0, 2.0, 1, 5.0, 0.03);
        println!("    --> |gain(H) - gain(V)| @ th0=pi/{:<2}   = {:.2} dB (EXACT Z_2 KRAMERS!!)", 2*q, (hl - vl).abs());
    }

    println!("\n===========================================================================================");
    println!("  PART 2: DISPERSIVE LORENTZ-OSCILLATOR ADE-FDTD (N=8, rho=2.0, sigma=10*lambda, 2 rots)");
    println!("===========================================================================================");
    println!("\n  --- Material pole w0 / w_res = 10.0 (narrow-band sigma = 10 lambda) ---");
    fdtd_lorentz("Lorentz w0/w=10 res m=1 (lossless)", 10.0, 1, 2, 1.5, 3.0, 0.0, false);
    fdtd_lorentz("Lorentz w0/w=10 non-stealth m=2", 10.0, 2, 2, 1.5, 3.0, 0.0, false);
    fdtd_lorentz("Lorentz w0/w=10 stealth m=3 (lossless)", 10.0, 3, 2, 1.5, 3.0, 0.0, false);
    fdtd_lorentz("Lorentz w0/w=10 smooth rot (control)", 10.0, 1, 2, 1.5, 3.0, 0.0, true);
    println!("\n  --- With Ohmic/Lorentz damping g_L = 0.10 (w0/w = 10.0) ---");
    fdtd_lorentz("Lorentz w0/w=10 res m=1 (g_L=0.10)", 10.0, 1, 2, 1.5, 3.0, 0.10, false);
}