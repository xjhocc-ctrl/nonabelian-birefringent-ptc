"""Pure-Python stdlib SVG figure generator for nonabelian-birefringent-ptc."""
import csv
import math
from pathlib import Path

ROOT = Path(__file__).parent
DATA = ROOT / "data"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)


def load_csv(name):
    with open(DATA / name, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def svg_header(w, h, title, subtitle):
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">',
        f'<rect width="{w}" height="{h}" fill="#070c18"/>',
        f'<text x="36" y="40" fill="#f1f5f9" font-family="ui-sans-serif, system-ui, sans-serif" font-size="21" font-weight="bold">{title}</text>',
        f'<text x="36" y="64" fill="#94a3b8" font-family="ui-monospace, monospace" font-size="12.5">{subtitle}</text>',
    ]


def poly(pts, color, sw=2.2, dash=None, opacity=1.0):
    d = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    da = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<polyline points="{d}" fill="none" stroke="{color}" stroke-width="{sw}" opacity="{opacity}"{da} stroke-linejoin="round" stroke-linecap="round"/>'


def fig1_chiral_motor_limit():
    W, H = 980, 420
    parts = svg_header(
        W, H,
        "N-Phase Rotating-Axis Photonic Time Crystal: Singular Limit &amp; sinc Rise-Time Law",
        "Exact Sp(4, R) Maxwell (n_o=1.50, n_e=3.00, rho=2.00) | g_inf = pi * sinh(0.5 ln rho) = 1.11072 (+9.65 dB/rot)",
    )
    # Left panel: chiral_q_collapse.csv (g_N vs k/N)
    rows = load_csv("chiral_q_collapse.csv")
    by_n = {}
    for r in rows:
        n = int(r["N"])
        by_n.setdefault(n, []).append((float(r["x"]), float(r["g_N"])))

    px, py, pw, ph = 58, 92, 430, 270
    parts.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="8" fill="#0f172a" stroke="#1e293b" stroke-width="1.5"/>')
    parts.append(f'<text x="{px+12}" y="{py+22}" fill="#e2e8f0" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13.5" font-weight="bold">A. Constant Bandwidth &amp; Q_N ~ N (x = k / N)</text>')

    def gx(x): return px + 18 + (x - 5.0) / 2.5 * (pw - 36)
    def gy(g): return py + ph - 30 - (g / 1.25) * (ph - 62)

    for gv in (0.0, 0.3, 0.6, 0.9, 1.11):
        yy = gy(gv)
        col = "#38bdf8" if abs(gv - 1.11) < 0.01 else "#1e293b"
        da = ' stroke-dasharray="5,4"' if abs(gv - 1.11) < 0.01 else ""
        parts.append(f'<line x1="{px+18}" y1="{yy:.1f}" x2="{px+pw-18}" y2="{yy:.1f}" stroke="{col}" stroke-width="1"{da}/>')
        parts.append(f'<text x="{px-6}" y="{yy+4:.1f}" text-anchor="end" fill="{ "#38bdf8" if abs(gv-1.11)<0.01 else "#64748b" }" font-family="ui-monospace, monospace" font-size="10.5">{gv:.2f}</text>')
    for xv in (5.0, 5.5, 6.0, 6.5, 7.0, 7.5):
        xx = gx(xv)
        parts.append(f'<text x="{xx:.1f}" y="{py+ph-11}" text-anchor="middle" fill="#94a3b8" font-family="ui-monospace, monospace" font-size="10.5">{xv:.1f}</text>')

    palette = [(3, "#94a3b8"), (4, "#a78bfa"), (6, "#34d399"), (8, "#f59e0b"), (16, "#fb7185"), (64, "#38bdf8")]
    for idx, (n, col) in enumerate(palette):
        pts = [(gx(x), gy(g)) for x, g in by_n.get(n, [])]
        if pts:
            parts.append(poly(pts, col, 2.0 if n in (3, 64) else 1.5, opacity=0.92))
        lx = px + 26 + (idx % 3) * 130
        ly = py + 44 + (idx // 3) * 16
        parts.append(f'<line x1="{lx}" y1="{ly-4}" x2="{lx+16}" y2="{ly-4}" stroke="{col}" stroke-width="2.2"/>')
        parts.append(f'<text x="{lx+22}" y="{ly}" fill="#cbd5e1" font-family="ui-monospace, monospace" font-size="10.5">N={n}</text>')

    # Right panel: risetime_robustness.csv (retention vs sinc(r_frac))
    rrows = load_csv("risetime_robustness.csv")
    rx, ry, rw, rh = 524, 92, 420, 270
    parts.append(f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="8" fill="#0f172a" stroke="#1e293b" stroke-width="1.5"/>')
    parts.append(f'<text x="{rx+12}" y="{ry+22}" fill="#e2e8f0" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13.5" font-weight="bold">B. Finite Rise-Time Roll-Off (N=8, rho=2.0)</text>')

    def rgx(f): return rx + 26 + f * (rw - 46)
    def rgy(p): return ry + rh - 30 - (p / 108.0) * (rh - 62)

    for pv in (0, 25, 50, 75, 100):
        yy = rgy(pv)
        parts.append(f'<line x1="{rx+26}" y1="{yy:.1f}" x2="{rx+rw-20}" y2="{yy:.1f}" stroke="#1e293b" stroke-width="1"/>')
        parts.append(f'<text x="{rx+20}" y="{yy+4:.1f}" text-anchor="end" fill="#64748b" font-family="ui-monospace, monospace" font-size="10.5">{pv}%</text>')
    for fv in (0.0, 0.25, 0.5, 0.75, 1.0):
        xx = rgx(fv)
        parts.append(f'<text x="{xx:.1f}" y="{ry+rh-11}" text-anchor="middle" fill="#94a3b8" font-family="ui-monospace, monospace" font-size="10.5">{int(fv*100)}%</text>')

    # sinc curve
    sinc_pts = []
    for i in range(101):
        f = i / 100.0
        sv = 100.0 if f == 0 else 100.0 * math.sin(math.pi * f) / (math.pi * f)
        sinc_pts.append((rgx(f), rgy(sv)))
    parts.append(poly(sinc_pts, "#38bdf8", 1.8, dash="5,4", opacity=0.85))
    # measured dots + line
    mpts = [(rgx(float(r["r_frac"])), rgy(float(r["retention_pct"]))) for r in rrows]
    parts.append(poly(mpts, "#f43f5e", 2.4))
    for x, y in mpts:
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.6" fill="#f43f5e"/>')
    parts.append(f'<text x="{rx+220}" y="{ry+54}" fill="#f43f5e" font-family="ui-monospace, monospace" font-size="11">● Measured Maxwell</text>')
    parts.append(f'<text x="{rx+220}" y="{ry+70}" fill="#38bdf8" font-family="ui-monospace, monospace" font-size="11">-- sinc(t_ramp / tau)</text>')
    parts.append(f'<text x="{rx+rw-16}" y="{rgy(0)-10:.1f}" text-anchor="end" fill="#94a3b8" font-family="ui-monospace, monospace" font-size="10.5">Smooth=0 dB</text>')

    parts.append(f'<text x="36" y="395" fill="#64748b" font-family="ui-monospace, monospace" font-size="11.5">Peak gain stays fixed at g_inf as N -&gt; inf while Q_N grows linearly with N; switching rise-time follows sinc(t_ramp/tau) and collapses to 0 at smooth rotation.</text>')
    parts.append("</svg>")
    (FIG / "chiral_motor_limit.svg").write_text("\n".join(parts), encoding="utf-8")


def fig2_sum_rule_and_golay():
    W, H = 980, 620
    parts = svg_header(
        W, H,
        "Exact Sp(2d, R) Temporal-Fresnel Sum Rule &amp; Rudin-Shapiro Krein-Locking Anomaly",
        "13 sequences lock to ln(1+(rho-1)^2/(4*rho)*sin^2 d) = 0.01814 (rho=2.0, delta=22.5 deg), yet RS locks 47.7% vs Random 0.8%",
    )
    seqs = [
        ("Periodic",       0.01247, 0.00578,  5.67,  0.00,  7.67, 86.67),
        ("Alternating",    0.01247, 0.00578,  5.67,  0.00,  7.67, 86.67),
        ("Period-4",       0.01360, 0.00465,  7.00,  0.00, 13.33, 79.67),
        ("Period-6",       0.01257, 0.00561, 10.00,  0.83, 14.83, 74.33),
        ("Fibonacci",      0.01267, 0.00549, 13.50, 13.17, 31.08, 42.25),
        ("SilverMean",     0.01371, 0.00456, 21.50, 14.42, 31.75, 32.33),
        ("Thue-Morse",     0.01273, 0.00565, 19.25, 22.33, 14.00, 44.42),
        ("PeriodDoubling", 0.01434, 0.00390, 12.00, 12.50, 43.83, 31.67),
        ("Rudin-Shapiro",  0.01045, 0.00785, 47.00, 35.83,  5.50, 11.67),
        ("Paperfolding",   0.01404, 0.00430, 18.50, 26.25, 37.42, 17.83),
        ("Kolakoski",      0.01252, 0.00569,  5.33, 66.00, 16.67, 12.00),
        ("Random(s1)",     0.01202, 0.00622,  0.83, 92.25,  2.75,  4.17),
        ("Random(s2)",     0.01207, 0.00619,  1.08, 92.50,  1.92,  4.50),
    ]
    exact_b = math.log(1.0 + 0.125 * math.sin(math.radians(22.5)) ** 2)

    # Top-left: sum rule bars
    px, py, pw, ph = 36, 90, 440, 260
    parts.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="8" fill="#0f172a" stroke="#1e293b" stroke-width="1.5"/>')
    parts.append(f'<text x="{px+12}" y="{py+20}" fill="#e2e8f0" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" font-weight="bold">A. Conserved Budget &lt;l1 + l2&gt; (16,384 steps)</text>')
    lx0, lw, rh = px + 112, pw - 168, (ph - 48) / len(seqs)
    maxv = 0.022
    for i, (nm, l1, l2, *_) in enumerate(seqs):
        y = py + 30 + i * rh + 2
        bh = rh - 4
        w1 = l1 / maxv * lw
        w2 = l2 / maxv * lw
        parts.append(f'<rect x="{lx0:.1f}" y="{y:.1f}" width="{w1:.1f}" height="{bh:.1f}" fill="#38bdf8"/>')
        parts.append(f'<rect x="{lx0+w1:.1f}" y="{y:.1f}" width="{w2:.1f}" height="{bh:.1f}" fill="#f43f5e"/>')
        parts.append(f'<text x="{lx0-6}" y="{y+bh-2:.1f}" text-anchor="end" fill="#cbd5e1" font-family="ui-monospace, monospace" font-size="9.8">{nm}</text>')
        parts.append(f'<text x="{lx0+w1+w2+4:.1f}" y="{y+bh-2:.1f}" fill="#94a3b8" font-family="ui-monospace, monospace" font-size="9.2">{l1+l2:.5f}</text>')
    ex_x = lx0 + exact_b / maxv * lw
    parts.append(f'<line x1="{ex_x:.1f}" y1="{py+26}" x2="{ex_x:.1f}" y2="{py+ph-18}" stroke="#34d399" stroke-width="2" stroke-dasharray="4,3"/>')
    parts.append(f'<text x="{ex_x:.1f}" y="{py+ph-5}" text-anchor="middle" fill="#34d399" font-family="ui-monospace, monospace" font-size="10">EXACT {exact_b:.5f}</text>')

    # Top-right: stacked phase bars
    rx, ry, rw, rph = 504, 90, 440, 260
    parts.append(f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rph}" rx="8" fill="#0f172a" stroke="#1e293b" stroke-width="1.5"/>')
    parts.append(f'<text x="{rx+12}" y="{ry+20}" fill="#e2e8f0" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" font-weight="bold">B. Phase Redistribution (%): RS 47% Lock vs RND 92% Split</text>')
    bx0, bw = rx + 112, rw - 128
    for i, (nm, _l1, _l2, lk, sp, r1, zr) in enumerate(seqs):
        y = ry + 30 + i * rh + 2
        bh = rh - 4
        cx = bx0
        for val, col in ((lk, "#f43f5e"), (sp, "#a78bfa"), (r1, "#f59e0b"), (zr, "#334155")):
            seg = val / 100.0 * bw
            parts.append(f'<rect x="{cx:.1f}" y="{y:.1f}" width="{seg:.1f}" height="{bh:.1f}" fill="{col}"/>')
            cx += seg
        parts.append(f'<text x="{bx0-6}" y="{y+bh-2:.1f}" text-anchor="end" fill="#cbd5e1" font-family="ui-monospace, monospace" font-size="9.8">{nm}</text>')
    parts.append(f'<text x="{bx0}" y="{ry+rph-5}" fill="#f43f5e" font-family="ui-monospace, monospace" font-size="10">■ Krein-Lock</text>')
    parts.append(f'<text x="{bx0+88}" y="{ry+rph-5}" fill="#a78bfa" font-family="ui-monospace, monospace" font-size="10">■ Rank-2 Split</text>')
    parts.append(f'<text x="{bx0+188}" y="{ry+rph-5}" fill="#f59e0b" font-family="ui-monospace, monospace" font-size="10">■ Rank-1</text>')
    parts.append(f'<text x="{bx0+252}" y="{ry+rph-5}" fill="#64748b" font-family="ui-monospace, monospace" font-size="10">■ Zero</text>')

    # Bottom: RS vs Random real spectra side-by-side from rs_vs_random_22_5.csv
    srows = load_csv("rs_vs_random_22_5.csv")[::2]
    for panel_idx, (title, k1, k2, bx) in enumerate([
        ("C. Rudin-Shapiro (l1 solid, l2 dashed) — Tight Krein Locking", "rs_l1", "rs_l2", 36),
        ("D. Random Coin Flips (l1 solid, l2 dashed) — Wide Rank-2 Split", "rnd_l1", "rnd_l2", 504),
    ]):
        by, bpw, bph = 374, 440, 212
        parts.append(f'<rect x="{bx}" y="{by}" width="{bpw}" height="{bph}" rx="8" fill="#0f172a" stroke="#1e293b" stroke-width="1.5"/>')
        parts.append(f'<text x="{bx+12}" y="{by+20}" fill="#e2e8f0" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" font-weight="bold">{title}</text>')
        def sx(x): return bx + 42 + (x / 1.5) * (bpw - 56)
        def sy(v): return by + bph - 26 - (min(max(v, 0.0), 0.04) / 0.04) * (bph - 58)
        for v in (0.0, 0.01, 0.02, 0.03, 0.04):
            yy = sy(v)
            parts.append(f'<line x1="{bx+42}" y1="{yy:.1f}" x2="{bx+bpw-14}" y2="{yy:.1f}" stroke="#1e293b" stroke-width="1"/>')
            parts.append(f'<text x="{bx+36}" y="{yy+4:.1f}" text-anchor="end" fill="#64748b" font-family="ui-monospace, monospace" font-size="9.8">{v:.2f}</text>')
        for xv in (0.0, 0.5, 1.0, 1.5):
            parts.append(f'<text x="{sx(xv):.1f}" y="{by+bph-9}" text-anchor="middle" fill="#94a3b8" font-family="ui-monospace, monospace" font-size="10">x={xv:.1f}</text>')
        p1 = [(sx(float(r["x"])), sy(float(r[k1]))) for r in srows]
        p2 = [(sx(float(r["x"])), sy(float(r[k2]))) for r in srows]
        poly_fill = " ".join(f"{x:.1f},{y:.1f}" for x, y in p1 + list(reversed(p2)))
        parts.append(f'<polygon points="{poly_fill}" fill="#a78bfa" opacity="0.22"/>')
        parts.append(poly(p1, "#f43f5e", 1.8))
        parts.append(poly(p2, "#38bdf8", 1.5, dash="4,3"))

    parts.append("</svg>")
    (FIG / "sum_rule_and_golay.svg").write_text("\n".join(parts), encoding="utf-8")


def fig3_photonic_kramers_z2():
    W, H = 980, 410
    parts = svg_header(
        W, H,
        "Classical Photonic Kramers Z_2 Degeneracy: Even q Forces max|l1 - l2| = 0.00000",
        "Quadratic-phase chirped PTC M_q = prod_{j=0}^{q-1} R(pi*j/q) P(k) (rho=2.0) | Verified by exact cyclic-orbit cancellation &amp; FDTD",
    )
    # Exact data from chirp_even_odd_law.exe
    qdata = [
        (2, 0.00000, 0.0), (3, 0.19309, 25.6), (4, 0.00000, 0.0), (5, 0.15438, 18.0),
        (6, 0.00000, 0.0), (7, 0.12865, 19.6), (8, 0.00000, 0.0), (9, 0.09021, 15.2),
        (10, 0.00000, 0.0), (11, 0.09897, 12.6), (12, 0.00000, 0.0), (13, 0.07246, 13.6),
        (14, 0.00000, 0.0), (15, 0.07866, 10.6), (16, 0.00000, 0.0),
    ]
    px, py, pw, ph = 48, 92, 540, 268
    parts.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="8" fill="#0f172a" stroke="#1e293b" stroke-width="1.5"/>')
    parts.append(f'<text x="{px+12}" y="{py+22}" fill="#e2e8f0" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13.5" font-weight="bold">A. max |l1 - l2| by Period q (Even = EXACT 0, Odd &gt; 0)</text>')
    bw = (pw - 64) / len(qdata)
    for gv in (0.0, 0.05, 0.10, 0.15, 0.20):
        yy = py + ph - 32 - (gv / 0.22) * (ph - 68)
        parts.append(f'<line x1="{px+44}" y1="{yy:.1f}" x2="{px+pw-16}" y2="{yy:.1f}" stroke="#1e293b" stroke-width="1"/>')
        parts.append(f'<text x="{px+38}" y="{yy+4:.1f}" text-anchor="end" fill="#64748b" font-family="ui-monospace, monospace" font-size="10">{gv:.2f}</text>')
    for i, (q, gap, _r1) in enumerate(qdata):
        cx = px + 46 + i * bw + 3
        h = (gap / 0.22) * (ph - 68)
        y = py + ph - 32 - max(h, 3.0)
        col = "#34d399" if q % 2 == 0 else "#f43f5e"
        parts.append(f'<rect x="{cx:.1f}" y="{y:.1f}" width="{bw-6:.1f}" height="{max(h,3.0):.1f}" rx="2" fill="{col}"/>')
        parts.append(f'<text x="{cx+(bw-6)/2:.1f}" y="{py+ph-14}" text-anchor="middle" fill="{col}" font-family="ui-monospace, monospace" font-size="10.5">{q}</text>')
    parts.append(f'<text x="{px+pw-16}" y="{py+46}" text-anchor="end" fill="#34d399" font-family="ui-monospace, monospace" font-size="11">■ Even q: tr(M)=0, gap=0.00000</text>')
    parts.append(f'<text x="{px+pw-16}" y="{py+62}" text-anchor="end" fill="#f43f5e" font-family="ui-monospace, monospace" font-size="11">■ Odd q: Z_2 broken</text>')

    # Right panel: Golden skew-shift spectrum (rho=2.0)
    grows = load_csv("golden_skew_spectrum.csv")
    rx, ry, rw, rh = 612, 92, 332, 268
    parts.append(f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="8" fill="#0f172a" stroke="#1e293b" stroke-width="1.5"/>')
    parts.append(f'<text x="{rx+12}" y="{ry+22}" fill="#e2e8f0" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" font-weight="bold">B. Golden Skew-Shift (l1 = l2, 0% Split)</text>')
    def gx(x): return rx + 36 + (x / 3.0) * (rw - 50)
    def gy(v): return ry + rh - 32 - (min(max(v, 0.0), 0.16) / 0.16) * (rh - 68)
    for gv in (0.0, 0.04, 0.08, 0.12, 0.16):
        yy = gy(gv)
        parts.append(f'<line x1="{rx+36}" y1="{yy:.1f}" x2="{rx+rw-14}" y2="{yy:.1f}" stroke="#1e293b" stroke-width="1"/>')
        parts.append(f'<text x="{rx+30}" y="{yy+4:.1f}" text-anchor="end" fill="#64748b" font-family="ui-monospace, monospace" font-size="10">{gv:.2f}</text>')
    for xv in (0, 1, 2, 3):
        parts.append(f'<text x="{gx(xv):.1f}" y="{ry+rh-14}" text-anchor="middle" fill="#94a3b8" font-family="ui-monospace, monospace" font-size="10">{xv}</text>')
    gp1 = [(gx(float(r["x"])), gy(float(r["phi_l1"]))) for r in grows]
    gp2 = [(gx(float(r["x"])), gy(float(r["phi_l2"]))) for r in grows]
    parts.append(poly(gp1, "#38bdf8", 1.8))
    parts.append(poly(gp2, "#f43f5e", 1.4, dash="3,3"))
    parts.append(f'<text x="{rx+rw-16}" y="{ry+46}" text-anchor="end" fill="#94a3b8" font-family="ui-monospace, monospace" font-size="10">phi l1 == l2 (rho=2)</text>')

    parts.append(f'<text x="36" y="388" fill="#64748b" font-family="ui-monospace, monospace" font-size="11.5">FDTD Yee-grid check: q=4 EVEN H=+29.26 dB vs V=+29.40 dB (diff 0.15 dB) | q=3 ODD H=+14.79 dB vs V=+19.38 dB (diff 4.59 dB).</text>')
    parts.append("</svg>")
    (FIG / "photonic_kramers_z2.svg").write_text("\n".join(parts), encoding="utf-8")


def fig4_fdtd_and_oblique():
    W, H = 980, 420
    parts = svg_header(
        W, H,
        "Independent Full-Wave Yee-Grid FDTD Verification &amp; 3D Oblique-Incidence Cone",
        "Zero transfer matrices: 20k-24k cell curl-curl Maxwell PDE directly confirms +31.7 dB resonance, 0.0 dB stealth, &amp; RS vs Random",
    )
    # Left panel: FDTD resonance vs smooth + RS-128 vs Random-128 (dB curves)
    res_rows = load_csv("fdtd_resonance_m1.csv")
    sm_rows = load_csv("fdtd_smooth_collapse.csv")
    rs_rows = load_csv("fdtd_rs128.csv")
    rn_rows = load_csv("fdtd_rnd128.csv")

    px, py, pw, ph = 48, 92, 438, 270
    parts.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="8" fill="#0f172a" stroke="#1e293b" stroke-width="1.5"/>')
    parts.append(f'<text x="{px+12}" y="{py+22}" fill="#e2e8f0" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13.5" font-weight="bold">A. FDTD Energy Gain U(t)/U(0) (dB) — Zero Transfer Matrix</text>')
    def gx(t, tm): return px + 44 + (t / tm) * (pw - 60)
    def gy(db): return py + ph - 32 - ((max(-2.0, min(35.0, db)) + 2.0) / 37.0) * (ph - 66)
    for dbv in (0, 10, 20, 30):
        yy = gy(dbv)
        parts.append(f'<line x1="{px+44}" y1="{yy:.1f}" x2="{px+pw-16}" y2="{yy:.1f}" stroke="#1e293b" stroke-width="1"/>')
        parts.append(f'<text x="{px+38}" y="{yy+4:.1f}" text-anchor="end" fill="#64748b" font-family="ui-monospace, monospace" font-size="10">{dbv}</text>')
    for fv in (0.0, 0.25, 0.5, 0.75, 1.0):
        parts.append(f'<text x="{gx(fv,1.0):.1f}" y="{py+ph-13}" text-anchor="middle" fill="#94a3b8" font-family="ui-monospace, monospace" font-size="10">{int(fv*100)}%</text>')

    def plot_norm(rows, col, sw=2.1, dash=None, is_db=False):
        tm = float(rows[-1]["t"])
        pts = []
        for r in rows:
            t = float(r["t"])
            db = float(r["db"]) if is_db else 10.0 * math.log10(max(1e-30, float(r["u_ratio"])))
            pts.append((gx(t, tm), gy(db)))
        parts.append(poly(pts, col, sw, dash=dash))

    plot_norm(res_rows, "#f43f5e", 2.4)
    plot_norm(sm_rows, "#64748b", 1.8, dash="4,3")
    plot_norm(rs_rows, "#38bdf8", 2.2)
    plot_norm(rn_rows, "#f59e0b", 1.9)
    parts.append(f'<text x="{px+54}" y="{py+48}" fill="#f43f5e" font-family="ui-monospace, monospace" font-size="10.2">— N=8 Res (+31.7 dB)</text>')
    parts.append(f'<text x="{px+54}" y="{py+64}" fill="#38bdf8" font-family="ui-monospace, monospace" font-size="10.2">— RS-128 (+29.7 dB)</text>')
    parts.append(f'<text x="{px+54}" y="{py+80}" fill="#f59e0b" font-family="ui-monospace, monospace" font-size="10.2">— RND-128 (+21.5 dB)</text>')
    parts.append(f'<text x="{px+54}" y="{py+96}" fill="#94a3b8" font-family="ui-monospace, monospace" font-size="10.2">-- Smooth (-0.3 dB)</text>')

    # Right panel: oblique_fine_1deg.csv
    orows = load_csv("oblique_fine_1deg.csv")
    rx, ry, rw, rh = 514, 92, 430, 270
    parts.append(f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="8" fill="#0f172a" stroke="#1e293b" stroke-width="1.5"/>')
    parts.append(f'<text x="{rx+12}" y="{ry+22}" fill="#e2e8f0" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13.5" font-weight="bold">B. 3D Oblique Incidence Peak Gain (0°..88°, 1° step)</text>')
    dbs = [float(r["peak_db"]) for r in orows]
    dmin, dmax = min(dbs) - 0.5, max(dbs) + 0.5
    def ox(d): return rx + 42 + (d / 88.0) * (rw - 60)
    def oy(v): return ry + rh - 32 - ((v - dmin) / (dmax - dmin)) * (rh - 66)
    for k in range(5):
        val = dmin + (dmax - dmin) * k / 4.0
        yy = oy(val)
        parts.append(f'<line x1="{rx+42}" y1="{yy:.1f}" x2="{rx+rw-18}" y2="{yy:.1f}" stroke="#1e293b" stroke-width="1"/>')
        parts.append(f'<text x="{rx+36}" y="{yy+4:.1f}" text-anchor="end" fill="#64748b" font-family="ui-monospace, monospace" font-size="10">{val:.1f}</text>')
    for dv in (0, 20, 40, 60, 80):
        parts.append(f'<text x="{ox(dv):.1f}" y="{ry+rh-13}" text-anchor="middle" fill="#94a3b8" font-family="ui-monospace, monospace" font-size="10">{dv}°</text>')
    opts = [(ox(float(r["th_i_deg"])), oy(float(r["peak_db"]))) for r in orows]
    parts.append(poly(opts, "#a78bfa", 2.4))
    parts.append(f'<circle cx="{ox(70):.1f}" cy="{oy(float(orows[70]["peak_db"])):.1f}" r="4.5" fill="#f43f5e"/>')
    parts.append(f'<text x="{ox(70)-8:.1f}" y="{oy(float(orows[70]["peak_db"]))-10:.1f}" text-anchor="end" fill="#f43f5e" font-family="ui-monospace, monospace" font-size="10">70° dip</text>')
    parts.append(f'<circle cx="{ox(88):.1f}" cy="{oy(float(orows[88]["peak_db"])):.1f}" r="4.5" fill="#34d399"/>')
    parts.append(f'<text x="{ox(88)-8:.1f}" y="{oy(float(orows[88]["peak_db"]))+16:.1f}" text-anchor="end" fill="#34d399" font-family="ui-monospace, monospace" font-size="10">88° rebound</text>')

    parts.append(f'<text x="36" y="395" fill="#64748b" font-family="ui-monospace, monospace" font-size="11.5">Horizontal axis on A = normalized elapsed time (0%-100%). Solid vacuum slab FDTD achieves +31.82 dB (1,520.6x) vs smooth -0.27 dB &amp; stealth m=3 +0.01 dB.</text>')
    parts.append("</svg>")
    (FIG / "fdtd_and_oblique_cone.svg").write_text("\n".join(parts), encoding="utf-8")


if __name__ == "__main__":
    fig1_chiral_motor_limit()
    fig2_sum_rule_and_golay()
    fig3_photonic_kramers_z2()
    fig4_fdtd_and_oblique()
    print("Generated 4 SVG figures in", FIG)
