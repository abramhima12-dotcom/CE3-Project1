# Project 1 - Part A, step 2: validate the channel with its autocorrelation
# Theory (Clarke): R(tau) = J0(2*pi*fm*tau)
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import j0

def rayleigh_sos(fc, v_kmh, duration, fs, N=64, seed=0):
    rng = np.random.default_rng(seed)
    fm = (v_kmh / 3.6) * fc / 3e8
    t = np.arange(0, duration, 1 / fs)
    alpha = rng.uniform(0, 2 * np.pi, N)
    phi = rng.uniform(0, 2 * np.pi, N)
    fd = fm * np.cos(alpha)
    h = np.exp(1j * (2 * np.pi * np.outer(t, fd) + phi)).sum(axis=1) / np.sqrt(N)
    return t, h, fm

def autocorr(h, max_lag):
    """Normalised autocorrelation of h at lags 0..max_lag-1 (real part)."""
    n = len(h)
    r = np.array([np.mean(h[: n - k] * np.conj(h[k:])) for k in range(max_lag)])
    return (r / r[0]).real

fc, fs = 3.5e9, 2000
fig, axs = plt.subplots(1, 3, figsize=(15, 4))
for ax, v in zip(axs, [3, 60, 120]):
    # average over several independent channel realisations (different seeds)
    fm = (v / 3.6) * fc / 3e8
    lags = int(0.03 * fs) if v > 3 else int(1.0 * fs)       # lag window in samples
    acc = 0
    runs = 20
    for s in range(runs):
        t, h, fm = rayleigh_sos(fc, v, duration=20, fs=fs, seed=s)
        acc = acc + autocorr(h, lags)
    sim = acc / runs
    tau = np.arange(lags) / fs
    theory = j0(2 * np.pi * fm * tau)
    err = np.max(np.abs(sim - theory))
    print(f"v={v} km/h  fm={fm:.1f} Hz  max |sim - theory| = {err:.3f}")
    ax.plot(tau, sim, label="simulated")
    ax.plot(tau, theory, "r--", label="J0(2*pi*fm*tau)")
    ax.set(xlabel="lag tau (s)", ylabel="autocorrelation", title=f"v={v} km/h, fm={fm:.1f} Hz")
    ax.legend(); ax.grid(True)
plt.tight_layout()
plt.savefig("rayleigh_step2.png", dpi=150)
plt.show()
