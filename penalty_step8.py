# Project 1 - Part B, step 3: Eb/N0 needed for BER = 1e-3, SNR penalty vs AWGN,
# and its link to the fraction of time spent in deep fades (more than 10 dB below the mean power).
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import trapezoid
from scipy.optimize import brentq
from scipy.special import comb, erfc
from scipy.stats import ncx2, gamma

Q = lambda x: 0.5 * erfc(x / np.sqrt(2))

def theory_ber(ebn0_dB, L, K_dB):
    """BPSK BER. K_dB: 'awgn', None (Rayleigh) or Rician K in dB. L-branch MRC, Eb/N0 PER BRANCH."""
    g = 10 ** (float(ebn0_dB) / 10)
    if K_dB == "awgn":
        return Q(np.sqrt(2 * g))
    if K_dB is None:
        mu = np.sqrt(g / (1 + g))
        return sum(comb(L - 1 + k, k) * ((1 + mu) / 2) ** k for k in range(L)) * ((1 - mu) / 2) ** L
    K = 10 ** (K_dB / 10)
    th = np.linspace(1e-6, np.pi / 2, 4000)
    s2 = np.sin(th) ** 2
    m = (1 + K) * s2 / ((1 + K) * s2 + g) * np.exp(-K * g / ((1 + K) * s2 + g))
    return trapezoid(m ** L, th) / np.pi

def required_ebn0_dB(L, K_dB, target=1e-3):
    return brentq(lambda e: theory_ber(e, L, K_dB) - target, -10, 60)

def fade_fraction(L, K_dB, depth_dB=10):
    """P(combined power gain < mean * 10^(-depth/10)). Combined power = sum over L branches of |h|^2 (mean L)."""
    x = 10 ** (-depth_dB / 10)
    if K_dB is None:
        return gamma.cdf(x * L, a=L)
    K = 10 ** (K_dB / 10)
    # sum of L iid Rician powers: (1/(2(K+1))) * noncentral chi-square with 2L dof, nc = 2*K*L
    return ncx2.cdf(x * L * 2 * (K + 1), df=2 * L, nc=2 * K * L)

awgn = required_ebn0_dB(1, "awgn")
print(f"AWGN: Eb/N0 for BER 1e-3 = {awgn:.2f} dB\n")
print(f"{'channel':<16}{'L':>3}{'Eb/N0 per branch':>18}{'total Eb/N0':>13}{'penalty vs AWGN':>17}{'fade fraction >10dB':>21}")
rows = []
for name, K_dB in [("Rayleigh", None), ("Rician K=3 dB", 3), ("Rician K=10 dB", 10)]:
    for L in [1, 2, 4]:
        e = required_ebn0_dB(L, K_dB)
        tot = e + 10 * np.log10(L)                    # total Eb/N0 after combining (array gain included)
        ff = fade_fraction(L, K_dB)
        rows.append((name, L, e, tot, tot - awgn, ff))
        print(f"{name:<16}{L:>3}{e:>16.2f} dB{tot:>10.2f} dB{tot - awgn:>14.2f} dB{ff*100:>18.3f} %")

# --- check the L=1 fade fraction with our own Part A emulator (time fraction below -10 dB) ---
def rayleigh_sos(fc, v_kmh, duration, fs, N=64, seed=0):
    rng = np.random.default_rng(seed)
    fm = (v_kmh / 3.6) * fc / 3e8
    t = np.arange(0, duration, 1 / fs)
    alpha = rng.uniform(0, 2 * np.pi, N); phi = rng.uniform(0, 2 * np.pi, N)
    fd = fm * np.cos(alpha)
    return t, np.exp(1j * (2 * np.pi * np.outer(t, fd) + phi)).sum(axis=1) / np.sqrt(N), fm
t, h, fm = rayleigh_sos(3.5e9, 60, 100, 2000, seed=5)
p = np.abs(h) ** 2
print(f"\nEmulator check (Rayleigh, 60 km/h): time fraction below -10 dB = {np.mean(p < 0.1 * np.mean(p))*100:.2f} %   (theory {fade_fraction(1, None)*100:.2f} %)")

# --- figure ---
short = {"Rayleigh": "Ray", "Rician K=3 dB": "K3", "Rician K=10 dB": "K10"}
labels = [f"{short[r[0]]} L={r[1]}" for r in rows]
colors = {"Rayleigh": "r", "Rician K=3 dB": "g", "Rician K=10 dB": "b"}
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
x = np.arange(len(rows))
ax[0].bar(x, [r[4] for r in rows], color=[colors[r[0]] for r in rows])
ax[0].set_xticks(x); ax[0].set_xticklabels(labels, rotation=45, fontsize=8)
ax[0].set(ylabel="penalty vs AWGN at BER=1e-3 (dB, total Eb/N0)", title="SNR penalty")
ax[0].grid(True, axis="y")
for r, lab in zip(rows, labels):
    ff = max(r[5] * 100, 1e-4)                       # clip tiny fractions so they fit on the log axis
    ax[1].semilogx(ff, r[4], "o", color=colors[r[0]])
    ax[1].annotate(lab, (ff, r[4]), fontsize=7, xytext=(4, 4), textcoords="offset points")
ax[1].set(xlabel="time fraction in fades deeper than 10 dB (%)  [values below 1e-4 % drawn at 1e-4]",
          ylabel="penalty vs AWGN (dB)", title="Penalty vs deep-fade fraction")
ax[1].grid(True, which="both")
plt.tight_layout(); plt.savefig("penalty_step8.png", dpi=150); plt.show()
