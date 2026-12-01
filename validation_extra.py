# Project 1 - Part A.3 completion: validation of the RICIAN emulator at v = 3, 60, 120 km/h, plus the
# Rayleigh/Rician envelope histograms at all three speeds.
#   (a) envelope histograms vs Rayleigh / Rician pdf   (b) autocorrelation vs theory   (c) LCR and AFD vs theory
# Rician theory with a moving LOS path (Doppler fL = fm*cos(theta_L)):
#   autocorr: R(tau) = ( K*cos(2*pi*fL*tau) + J0(2*pi*fm*tau) ) / (K+1)
#   LCR: Rice's formula integrated numerically over the phase between the LOS path and the scattered sum.
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import j0, i0e
from scipy.stats import ncx2, norm

FC = 3.5e9
THETA_L = np.pi / 4                                   # arrival angle of the LOS path (as in step 4)

def rician_sos(v_kmh, duration, fs, K_dB, N=64, seed=0):
    rng = np.random.default_rng(seed)
    fm = (v_kmh / 3.6) * FC / 3e8
    t = np.arange(0, duration, 1 / fs)
    alpha = rng.uniform(0, 2 * np.pi, N); phi = rng.uniform(0, 2 * np.pi, N)
    scat = np.exp(1j * (2 * np.pi * np.outer(t, fm * np.cos(alpha)) + phi)).sum(axis=1) / np.sqrt(N)
    if K_dB is None:
        return t, scat, fm, 0.0
    K = 10 ** (K_dB / 10)
    fL = fm * np.cos(THETA_L)
    los = np.exp(1j * (2 * np.pi * fL * t + 0.3))
    return t, np.sqrt(K / (K + 1)) * los + np.sqrt(1 / (K + 1)) * scat, fm, fL

def rician_pdf(r, K):
    x = 2 * r * np.sqrt(K * (K + 1))
    return 2 * (K + 1) * r * np.exp(-K - (K + 1) * r ** 2 + x) * i0e(x)

def autocorr(h, max_lag):
    n = len(h)
    r = np.array([np.mean(h[: n - k] * np.conj(h[k:])) for k in range(max_lag)])
    return (r / r[0]).real

def lcr_afd_sim(env, fs, rho):
    r = env / np.sqrt(np.mean(env ** 2))
    T = len(r) / fs
    lcr, afd = [], []
    for x in rho:
        below = r < x
        up = np.sum(below[:-1] & ~below[1:])
        lcr.append(up / T); afd.append((np.sum(below) / fs) / max(up, 1))
    return np.array(lcr), np.array(afd)

def lcr_theory(rho, K, fm, fL):
    """Rice's formula for h = m + g (|m|^2 = K/(K+1), E|g|^2 = 1/(K+1), g Clarke-Doppler). Numerical integral over psi."""
    s2 = 1 / (K + 1); m = np.sqrt(K / (K + 1))
    sd = 2 * np.pi * fm * np.sqrt(s2) / 2             # std of the envelope-derivative noise: (2 pi fm) * sigma / 2
    psi = np.linspace(0, 2 * np.pi, 2001)
    out = []
    for r in rho:
        p = r / (np.pi * s2) * np.exp(-(r ** 2 + m ** 2 - 2 * r * m * np.cos(psi)) / s2)   # p(r, psi) with polar Jacobian
        mu = -2 * np.pi * fL * m * np.sin(psi)                                           # mean of r-dot given psi
        e_plus = sd * norm.pdf(mu / sd) + mu * norm.cdf(mu / sd)
        out.append(np.trapezoid(p * e_plus, psi))
    return np.array(out)

def afd_theory(rho, K, lcr):
    cdf = ncx2.cdf(2 * (K + 1) * rho ** 2, df=2, nc=2 * K)
    return cdf / lcr

speeds = [3, 60, 120]
cases = [("Rayleigh", None), ("Rician K=3 dB", 3), ("Rician K=10 dB", 10)]

# ---------------- (a) histograms at all three speeds ----------------
fig, axs = plt.subplots(1, 3, figsize=(15, 4))
for ax, v in zip(axs, speeds):
    fm = (v / 3.6) * FC / 3e8
    fs = 20 * fm; dur = 4000 / fm
    for (name, K_dB), c in zip(cases, ["C0", "C1", "C2"]):
        _, h, _, _ = rician_sos(v, dur, fs, K_dB, seed=7)
        K = 0 if K_dB is None else 10 ** (K_dB / 10)
        r = np.abs(h); x = np.linspace(0, 3, 400)
        ax.hist(r, bins=70, density=True, alpha=0.35, color=c, label=name)
        pdf = (x / 0.5) * np.exp(-x ** 2) if K_dB is None else rician_pdf(x, K)   # Rayleigh pdf with E[r^2]=1
        ax.plot(x, pdf, color=c, lw=1.2)
    ax.set(xlabel="envelope r", ylabel="pdf", title=f"v={v} km/h (fm={fm:.1f} Hz)"); ax.legend(fontsize=8); ax.grid(True)
plt.tight_layout(); plt.savefig("validation_hist.png", dpi=150)

# ---------------- (b) Rician autocorrelation vs theory ----------------
fig, axs = plt.subplots(2, 3, figsize=(15, 7))
for row, (name, K_dB) in enumerate(cases[1:]):
    K = 10 ** (K_dB / 10)
    for ax, v in zip(axs[row], speeds):
        fm = (v / 3.6) * FC / 3e8; fL = fm * np.cos(THETA_L)
        fs = 20 * fm; lags = int(8 * fs / fm)
        acc = 0
        for s in range(10):
            _, h, _, _ = rician_sos(v, 2000 / fm, fs, K_dB, seed=s)
            acc = acc + autocorr(h, lags)
        sim = acc / 10; tau = np.arange(lags) / fs
        th = (K * np.cos(2 * np.pi * fL * tau) + j0(2 * np.pi * fm * tau)) / (K + 1)
        print(f"autocorr {name}, v={v}: max |sim - theory| = {np.max(np.abs(sim - th)):.3f}")
        ax.plot(tau, sim, label="simulated"); ax.plot(tau, th, "r--", label="theory")
        ax.set(xlabel="lag tau (s)", ylabel="autocorrelation", title=f"{name}, v={v} km/h"); ax.legend(fontsize=8); ax.grid(True)
plt.tight_layout(); plt.savefig("validation_rician_autocorr.png", dpi=150)

# ---------------- (c) Rician LCR / AFD vs theory at all three speeds ----------------
rho = np.linspace(0.2, 2.0, 19)
fig, axs = plt.subplots(4, 3, figsize=(15, 14))
for c_i, (name, K_dB) in enumerate(cases[1:]):
    K = 10 ** (K_dB / 10)
    for col, v in enumerate(speeds):
        fm = (v / 3.6) * FC / 3e8; fL = fm * np.cos(THETA_L)
        fs = 20 * fm
        runs = []                                   # average over 5 independent channel realizations (finite-N SOS is not exactly ergodic)
        for sd in range(5):
            _, h, _, _ = rician_sos(v, 2000 / fm, fs, K_dB, seed=10 * col + sd)
            runs.append(lcr_afd_sim(np.abs(h), fs, rho))
        lcr = np.mean([r[0] for r in runs], axis=0); afd = np.mean([r[1] for r in runs], axis=0)
        lt = lcr_theory(rho, K, fm, fL); at = afd_theory(rho, K, lt)
        ok = (rho >= 0.6) & (rho <= 1.3)
        print(f"LCR {name}, v={v}: max relative error (rho 0.6-1.3) = {np.max(np.abs(lcr - lt)[ok] / lt[ok]):.3f}")
        a1, a2 = axs[2 * c_i, col], axs[2 * c_i + 1, col]
        a1.plot(rho, lcr, "o", label="simulated"); a1.plot(rho, lt, "r", label="theory")
        a1.set(xlabel="rho = R / R_rms", ylabel="LCR (crossings/s)", title=f"LCR, {name}, v={v} km/h"); a1.legend(fontsize=8); a1.grid(True)
        a2.semilogy(rho, afd * 1e3, "o", label="simulated"); a2.semilogy(rho, at * 1e3, "r", label="theory")
        a2.set(xlabel="rho = R / R_rms", ylabel="AFD (ms)", title=f"AFD, {name}, v={v} km/h"); a2.legend(fontsize=8); a2.grid(True, which="both")
plt.tight_layout(); plt.savefig("validation_rician_lcr.png", dpi=130)
plt.show()
