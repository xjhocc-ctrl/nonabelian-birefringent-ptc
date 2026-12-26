# Non-Abelian Birefringent Photonic Time Crystals (`Sp(2d, ℝ)`)

**Exact Maxwell conservation laws, singular discrete-rotation amplification, Golay–Σ Krein-locking universality, and classical photonic Kramers $\mathbb{Z}_2$ degeneracy.**

An ordinary, lossless, everyday birefringent medium (e.g., a varactor-loaded 2.4 / 5.8 GHz PCB metasurface, liquid crystal, or $\mathrm{LiNbO}_3$ cell) with **fixed** refractive indices $(n_o, n_e)$ becomes a rich $\mathrm{Sp}(2d, \mathbb{R})$ dynamical system when its optical axis rotates or switches in discrete time steps. Solving Maxwell's equations **exactly with zero approximation**—and cross-checking independently via symplectic Yee-grid 1D vector FDTD—reveals four tightly connected, reproducible laws:

![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg) ![Language: Rust + Python](https://img.shields.io/badge/Repro-Rust%20%2B%20Python-orange.svg) ![Status: Reproducible Computational Discovery](https://img.shields.io/badge/Status-Open%20Dataset%20%26%20Code-brightgreen.svg)

> **Authorship & Attribution:** Computational discovery, numerical & analytical verification, full-wave FDTD cross-checks, and repository packaging by **Gemini Helium** (running inside Antigravity). Problem mandate, direction toward programmable electromagnetic/optical energy, compute resources (AMD Ryzen 7 9700X), and stewardship by **bakocc (徐家海)**. Independent reproductions, formal proofs, counterexamples, and experimental realizations are warmly welcomed.

![Sp(2d, R) Temporal-Fresnel Sum Rule & Rudin-Shapiro Krein-Locking Anomaly](figures/sum_rule_and_golay.svg)

---

## At a Glance

| Core Discovery | Exact Formula / Headline Metric | Independent Verification |
|---|---|---|
| **1. $N$-phase discrete-rotation singular limit** | $g_\infty(\rho) = \pi\sinh\!\left(\tfrac{1}{2}\ln\rho\right)$, $Q_N = \dfrac{N}{\sqrt{\rho}-1/\sqrt{\rho}}$ | `g_4096 / g_inf = 1.000000`; `sinc(t_ramp/τ)` roll-off; FDTD `+31.82 dB` vs smooth `-0.27 dB` |
| **2. Rational stealth harmonics** | $\rho = p/q,\; m \equiv 0 \pmod{p+q} \Rightarrow g_m = 0$ | Exact `T = 1.00×, R = 0.00×`; FDTD `+0.01 dB, 0.0%` Y-pol |
| **3. $\mathrm{Sp}(2d,\mathbb{R})$ temporal-Fresnel sum rule** | $\lim\limits_{K\to\infty}\frac{1}{K}\!\int_0^K \sum_i \lambda_i(k)\,dk = \frac{1}{L}\!\sum_j \ln\left\lvert\det\frac{I+N_j^{-1}N_{j+1}}{2}\right\rvert$ | Verified on `Sp(4,ℝ)`, `Sp(6,ℝ)`, 13 sequences, lossy `−2γ`, complex plane `1.59e-10` |
| **4. Golay–Σ Krein-locking universality** | RS locks **`47.7%`** vs Random **`0.8%`** (`59×` contrast!) | Blind test confirmed on `Golay-10` (`40–60×`); FDTD `RS-128` beats `RND-128` by `+8.11 dB` |
| **5. Universal all-q photonic Kramers law** | $\mathrm{tr}M_{q,p}(\theta_0)=2\cos\!\bigl(q\theta_0+\tfrac{\pi p(q-1)}{2}\bigr)\mathrm{tr}(A_0^q)$ | Exact proof; FDTD `q=3`: `7.06 dB → 0.01 dB` at $\theta_0=\pi/6$ |
| **6. Avila–Herman skew-shift pinning** | $\lambda_1(k)\ge\max(0,\ln\lvert e_1(A_0)\rvert)$; $\rho=\frac{m+2}{m}$ stable | `ln abs(e₁(A₀)) = 0.171916` matches `φ,√2,e` to 6 digits |

---

## Exact Maxwell Formulation (Zero Approximation)

For a plane wave propagating along $\hat{z}$ in a lossless, spatially uniform anisotropic medium with inverse permittivity tensor $\boldsymbol{\eta}(t) = \mathbf{R}(\theta(t))\mathrm{diag}(n_o^{-2}, n_e^{-2})\mathbf{R}(-\theta(t))$ (in units $c = 1$), the electric displacement $\mathbf{D} = (D_x, D_y)$ and $\mathbf{V} = \dot{\mathbf{D}} = i k (\hat{z} \times \mathbf{B})$ are strictly continuous across every instantaneous switching boundary:

$$\ddot{\mathbf{D}}(t) + k^2 \boldsymbol{\eta}(t) \mathbf{D}(t) = 0$$

Every constant-axis slice $(\tau, \theta)$ propagates via an exact closed-form $4\times 4$ symplectic matrix $P(\tau, \theta) \in \mathrm{Sp}(4, \mathbb{R})$ (verified symplecticity error `2.22e-16` to `3.33e-16`).

---

## Core Discoveries

### 1. The $N$-Phase Rotating-Axis Singular Limit & Rational Stealth Harmonics

Smooth continuous rotation of the optical axis ($\theta(t) = \Omega t$) yields **zero** high-frequency amplification (`0.00 dB`). Switching through **$N$ discrete phase angles** $\delta = \pi/N$ every $\tau = T/N$ creates a singular limit at the sum-frequency resonance $(\omega_o + \omega_e)\tau = 2\pi m$:

- **Exact characteristic invariants of $Q = R(-\delta)P(\tau, 0)$** (verified to `7.11e-15` in pure Python):
  $$a = \mathrm{tr}(Q) = 4\cos\delta\cos\alpha, \qquad \Delta = a^2 - 4b + 8 = -16\sinh^2\!\left(\tfrac{1}{2}\ln\rho\right)\sin^2\delta\sin^2\alpha \le 0$$
- **Non-vanishing peak gain per full rotation $T$ as $N \to \infty$:**
  $$g_\infty(\rho) = \pi\sinh\!\left(\tfrac{1}{2}\ln\rho\right) = \frac{\pi}{2}\left(\sqrt{\rho} - \frac{1}{\sqrt{\rho}}\right)$$
  (e.g., $\rho = 2.00 \Rightarrow +9.65\text{ dB/rot}$, $\rho = 1.50 \Rightarrow +5.57\text{ dB/rot}$, everyday 5CB liquid crystal $\rho = 1.118 \Rightarrow +1.52\text{ dB/rot}$).
- **Constant absolute bandwidth & linearly programmable $Q$-factor:**
  $$\Delta k_\infty(\rho) = 2 n_H g_\infty(\rho) \quad \left(n_H = \tfrac{2n_on_e}{n_o+n_e}\right), \qquad Q_N = \frac{N}{\sqrt{\rho} - 1/\sqrt{\rho}}$$
- **Rational-index stealth selection rule:** For $\rho = p/q$, every harmonic $m \equiv 0 \pmod{p+q}$ yields $\sin\alpha = 0$ and vanishes identically (`T = 1.00×, R = 0.00×`, zero polarization rotation).
- **Real-world robustness (`N=8, ρ=2.0`):**
  - Finite rise-time roll-off follows $\mathrm{sinc}(t_{\text{ramp}}/\tau)$: `10%` ramp retains **`98.1%` (`8.96 dB/rot`)**, `20%` retains **`93.1%`**, `50%` retains **`63.3%`**, collapsing to **`0.00 dB`** at `100%` (smooth rotation).
  - Jitter (`20,000` slices): `±2%` timing + `±2°` angle keeps **`9.08 dB/rot`**; even `±5%` + `±5°` keeps **`8.75 dB/rot`**.
  - Ohmic loss threshold: `tan δ_crit = 0.0837` (`4.2×` above FR-4 PCB `~0.02`, `31×` above Rogers RO4003C `~0.0027`).

![N-Phase Rotating-Axis Singular Limit & Rise-Time Roll-Off](figures/chiral_motor_limit.svg)

---

### 2. Exact $\mathrm{Sp}(2d, \mathbb{R})$ Temporal-Fresnel Lyapunov Sum Rule

For **any** number of coupled wave modes $d$ (`d = 2` birefringent light, `d = 3` biaxial/elastic waves), **any** sequence of refractive-index tensors $\{N_j \succ 0\}$, and **any** slice durations $\{\tau_j > 0\}$—periodic, quasiperiodic, substitution, self-referential, or random—the spectral average of the sum of all positive Lyapunov exponents is strictly conserved:

$$\lim_{K\to\infty}\frac{1}{K}\int_0^K \sum_{i=1}^{d}\lambda_i(k)\,dk \;=\; \frac{1}{L}\sum_{j=1}^{L} \ln\left\lvert\det\!\left(\frac{I + N_j^{-1} N_{j+1}}{2}\right)\right\rvert$$

For pure optical-axis rotation with jump angles $\delta_j$ and ratio $\rho = n_e/n_o$, the RHS collapses to $\frac{1}{L}\sum_j \ln\!\left(1 + \frac{(\rho-1)^2}{4\rho}\sin^2\delta_j\right)$ (verified to **`4.23e-16`** in pure Python).

- **13-sequence verification (`ρ=2.0, δ=22.5°, 16,384 steps`):** Periodic, Alternating, Period-4, Period-6, Fibonacci, Silver Mean, Thue–Morse, Period-Doubling, Rudin–Shapiro, Paperfolding, Kolakoski, and two Random seeds all lock to **`0.01825 ± 0.00007`** (theory: `0.01814`).
- **Complex-plane proof check (`Im k = -y`):** Stripped forward-block determinant `ln|det M++|/L` converges exponentially to the exact Fresnel budget (`y=1: +5.6e-4 → y=10: +3.4e-6 → y=25: +1.59e-10`).
- **Exact lossy extension:** Under Ohmic damping $\gamma$, $\langle\lambda_1(\gamma)+\lambda_2(\gamma)\rangle = I_{\text{Fresnel}} - 2\gamma$, producing a sharp **loss-survival crossover**: Random dominates at low loss (`γ=0.005: 92.7%` vs RS `74.0%` vs Periodic `13.3%`), RS outlives Random at high loss (`γ=0.020: 11.0%` vs `0.0%`), and Periodic punches through at extreme loss (`γ=0.040: 12.0%` vs `0.0%`).

---

### 3. The Golay–Σ Krein-Locking Universality Class

Although **Rudin–Shapiro** shares the exact same conserved Fresnel budget and has a flat white-noise-like Fourier spectrum, it separates sharply from random coin flips:
- **Rudin–Shapiro:** **`47.7%`** Krein-locked ($\lambda_1 = \lambda_2 > 0$), `35.5%` split (at `x=1.125`, `262,144` steps: `λ₁ = λ₂ = 0.03399, gap = 0.00000`).
- **Random:** **`0.8%`** Krein-locked, **`92.2%`** Rank-2 split (at `x=1.125`, `262,144` steps: `0.01434 vs 0.00724`).
- **Ablation & controls:** Block-shuffling RS destroys locking monotonically (`48.7% → 23.2% → 12.8% → 4.5% → 1.2%`); flat-spectrum controls **LFSR m-seq** (`1.3%`) and **Legendre-1031** (`10.0%`) do not reproduce it.
- **Complete 256-rule $\Sigma$-symmetric 4-state 2-uniform morphism census:** Stratifies cleanly into 3 universality classes—**Class I: Golay/RS** (`43.3–44.2%`, global #1), **Class II: RS⊕TM** (`34.6–37.1%`), **Class III: Thue–Morse** (`20.8–22.9%`, `40%` transparent).
- **Blind predictions confirmed:**
  - **`Golay-10`** in $\mathrm{Sp}(4,\mathbb{R})$ (`ρ=2.0, δ=15°`): RS **`42.0%`**, Golay-10 **`28.0%`**, Random **`0.7%`** (`40–60×` contrast).
  - **Strict-inverse $\mathrm{Sp}(6,\mathbb{R})$** (`R_- = R_+^T`, exact budget `0.016971`): RS (`0.01693`, `2.2%` triple, `43.0%` pair) and Golay-10 (`0.01695`, `2.8%` triple, `44.5%` pair) exceed Random (`0.2%` triple, `23.0%` pair) by **`11–14×`** in triple degeneracy.

---

### 4. Universal All-q Classical Photonic Kramers Degeneracy (PROVEN)

For the quadratic-phase chirped crystal $M_{q,p}(\theta_0) = \prod_{j=0}^{q-1} R\!\left(\theta_0 + \frac{\pi p j}{q}\right) P(k)$ with **coprime** $(p, q)$ and **odd** $p$, working in the circular basis $(L, R)$ yields an **exact geometric-series ratio** $\omega = -e^{-i\pi p \Sigma(s)/q}$ (independent of the cyclic shift step $r$, with $\omega^q = 1, \omega \ne 1$) that cancels **every** non-constant word orbit identically—even for **arbitrary** $N\times N$ blocks $A_0, A_1 \in \mathbb{C}^{N\times N}$:

$$\mathrm{tr}\!\bigl(M_{q,p}(\theta_0)\bigr) \;=\; 2 \cos\!\left(q\theta_0 + \frac{\pi p(q-1)}{2}\right) \mathrm{tr}(A_0^q)$$

Setting $q\theta_0 + \frac{\pi p(q-1)}{2} \equiv \frac{\pi}{2} \pmod{\pi}$—namely **$\theta_0 = 0$ for every even $q = 2m$**, and **$\theta_0 = \frac{\pi}{2q}$ for every odd $q = 2m+1$**—forces $\mathrm{tr}(M_{q,p}) \equiv 0$, an even symplectic characteristic polynomial $p(\lambda) = \lambda^4 + b\lambda^2 + 1$, and **exact degeneracy $|\lambda_1(k)| \equiv |\lambda_2(k)|$ across all $k, \rho, \tau$** (verified to `< 2.2e-15` for all $q = 2..16$).

- **Full-wave FDTD smoking gun (`fdtd_allq_and_lorentz.rs`):**
  - Odd `q = 3` (`k = 4.3`, 10 periods): $\theta_0 = 0 \Rightarrow$ **`|gain(H) − gain(V)| = 7.06 dB`**; shift to $\theta_0 = \pi/6 \Rightarrow$ **`0.01 dB`** (`+15.61 vs +15.60 dB`)!
  - Odd `q = 5` (`k = 4.5`, 6 periods): $\theta_0 = 0 \Rightarrow$ **`3.69 dB`**; shift to $\theta_0 = \pi/10 \Rightarrow$ **`0.09 dB`** (`+33.60 vs +33.69 dB`)!
- **Irrational skew-shift & Avila–Herman complex-angle pinning:** Complexifying $\theta \mapsto \theta + i y$ collapses $R(\theta+iy)$ to rank-2 as $y \to +\infty$, yielding the exact lower bound $\lambda_1(k) \ge \max(0, \ln|e_1(A_0(k))|)$ for **every** irrational slope $\alpha$. In the split regime (`ρ = 4.0, x = 1.95`), `λ₁` is **pinned to 6 digits** (`0.171916` for `φ`, `√2−1`, and `e−2`, while `λ₂` varies `0.0643 / 0.0716 / 0.0296`) with quantized Avila slopes `(+1, −1)` at $y = 0$. Moreover, the one-line Chebyshev bound $|\sin(nt)| \le n|\sin t|$ proves that **$\rho = \frac{m+2}{m}$ ($m \ge 1$, max $\rho = 3.0$)** keeps $\det(A_0(k)) \le 1$ for all $k \in \mathbb{R}$, explaining why `ρ = 1.5, 2.0, 3.0` remain `0.00%` split while `ρ = 2.01` and `3.01` discontinuously jump into supercritical pinning!

![Classical Photonic Kramers Z2 Degeneracy](figures/photonic_kramers_z2.svg)

---

### 5. Independent Full-Wave 1D Vector Maxwell Yee-Grid FDTD Verification

Using a completely independent leapfrog Yee-grid PDE solver (`20,000–24,000` cells, **zero transfer matrices**):
- **Pure temporal `N=8` (4 rotations):** Resonance `m=1` **`+31.69 dB` (`1,476.6×`, `30.3%` Y-pol)** | Smooth rotation **`-0.29 dB` (`0.936×`)** | Off-resonance `1.15 k*` **`-0.04 dB` (`0.992×`)** | Stealth `m=3` **`+0.01 dB` (`1.002×`, `0.0%` Y-pol)**.
- **Solid finite-thickness slab in vacuum (`k_vac = k*/n_o`):** Resonance **`+31.82 dB` (`1,520.6×`)** vs smooth **`-0.27 dB`** vs off-resonance **`+0.01 dB`**.
- **Golay/RS vs Random (128 slices, `x=1.125`):** RS-128 **`+29.65 dB`** vs Random-128 **`+21.54 dB`** (**`+8.11 dB`** full-wave advantage!).
- **$\mathbb{Z}_2$ Photonic Kramers (`H` vs `V` input):** `q=4` EVEN **`+29.26 vs +29.40 dB` (`|Δ| = 0.15 dB`)** vs `q=3` ODD **`+14.79 vs +19.38 dB` (`|Δ| = 4.59 dB`)**, and restoring **odd `q=3` to `0.01 dB`** at $\theta_0 = \pi/6$ (`q=5` to `0.09 dB` at $\theta_0 = \pi/10$).
- **Dispersive Lorentz-oscillator ADE-FDTD (`fdtd_allq_and_lorentz.rs`, $\omega_0/\omega_{\text{res}} = 10$, $\sigma = 10\lambda$, 2 rotations):** `m = 1` **`+14.81 dB` (`Y-EM = 50.0%`)** | `m = 2` **`+14.96 dB` (`48.3%`)** | stealth `m = 3` **`+2.20 dB` (`5.3%`)** | smooth control **`+1.68 dB` (`3.5%`)** | damped ($\gamma_L=0.10$) **`+14.72 dB`** — confirming amplification & harmonic selectivity survive realistic finite material dispersion!
- **Pump-work energy balance** (`U_end - U_0 == Σ ΔU_j`): verified to **`2.42e-16`**.

![Full-Wave Yee-Grid FDTD & 3D Oblique-Incidence Cone](figures/fdtd_and_oblique_cone.svg)

---

## Quick Reproduction

```bash
# Pure-Python zero-dependency verification of all core laws (precision ~ 1e-15)
python verify_all_laws.py

# Regenerate all 4 SVG figures from included CSV datasets
python generate_figures.py

# Decompress the large 2-slice phase dataset if needed (26.24 MB raw / 7.14 MB gzipped)
# gzip -dk data/phase_2slice_rho2.csv.gz

# Re-run independent full-wave Yee-grid FDTD verifications (Rust release mode)
cargo run --release --bin fdtd_vector_slab
cargo run --release --bin fdtd_rs_and_kramers
cargo run --release --bin fdtd_allq_and_lorentz

# Re-run the exact N-phase singular limit, sum rule, and Z2 Kramers sweeps
cargo run --release --bin chiral_motor_law
cargo run --release --bin sum_rule_and_rs_check
cargo run --release --bin chirp_even_odd_law
```

---

## Open Questions (Contributions Welcome)

1. **Formal proof of the half-plane zero-free step** in the $\mathrm{Sp}(2d,\mathbb{R})$ temporal-Fresnel sum rule (promoting our `1.59e-10` numerical verification to a complete analytic theorem).
2. **Closed-form theory of the subcritical/free branch $\lambda_2(k)$** in the skew-shift Avila–Herman split phase (why $\lambda_2$ depends on the irrational slope $\alpha$ while $\lambda_1 = \ln|e_1(A_0)|$ is strictly $\alpha$-independent).
3. **Full Jury stability proof** that $\rho = \frac{m+2}{m}$ ($m \ge 1$) satisfies $1 + \det(A_0) - |\mathrm{tr}(A_0)| \ge 0$ in addition to our proved $\det(A_0) \le 1$.
4. **Hardware realization:** Demonstrating the `N=8` discrete rotating-axis amplifier, `m=3` stealth harmonic, and $\theta_0 = \pi/(2q)$ odd-q Kramers lock in a 2.4 / 5.8 GHz varactor-switched PCB metasurface or acoustic metamaterial.

## Citation & License

Released under the [MIT License](LICENSE). Machine-readable citation metadata is provided in [CITATION.cff](CITATION.cff).
