# Project 1 - Part A, step 4: Rician fading = strong direct (LOS) path + Rayleigh scattered paths
# K-factor = power of the direct path / power of the scattered paths.
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import i0e

def rayleigh_sos(fc, v_kmh, duration, fs, N=64, seed=0):
    rng = np.random.default_rng(seed)
    fm = (v_kmh / 3.6) * fc / 3e8
    t = np.arange(0, duration, 1 / fs)
    alpha = rng.uniform(0, 2 * np.pi, N)
    phi = rng.uniform(0, 2 * np.pi, N)
    fd = fm * np.cos(alpha)
    h = np.exp(1j * (2 * np.pi * np.outer(t, fd) + phi)).sum(axis=1) / np.sqrt(N)
    return t, h, fm

def rician_sos(fc, v_kmh, duration, fs, K_dB, N=64, seed=0):
    """Rician channel with E|h|^2 = 1. K_dB is the K-factor in dB."""
    K = 10 ** (K_dB / 10)
    t, h_scat, fm = rayleigh_sos(fc, v_kmh, duration, fs, N, seed)
    theta_los = np.pi / 4                         # arrival angle of the direct path
    los = np.exp(1j * (2 * np.pi * fm * np.cos(theta_los) * t + 0.3))
    h = np.sqrt(K / (K + 1)) * los + np.sqrt(1 / (K + 1)) * h_scat
    return t, h, fm

def rician_pdf(r, K):
    # Omega = E[r^2] = 1.  i0e(x) = exp(-x) * I0(x), used to avoid overflow.
    x = 2 * r * np.sqrt(K * (K + 1))
    return 2 * (K + 1) * r * np.exp(-K - (K + 1) * r**2 + x) * i0e(x)

fc, v, fs = 3.5e9, 60.0, 2000
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
r_axis = np.linspace(0, 3, 400)
for K_dB in [-100, 3, 10]:                        # -100 dB is effectively Rayleigh (no direct path)
    K = 10 ** (K_dB / 10)
    t, h, fm = rician_sos(fc, v, duration=300, fs=fs, K_dB=K_dB, seed=1)
    r = np.abs(h)
    label = "Rayleigh (K=0)" if K_dB < -50 else f"K = {K_dB} dB"
    print(f"{label}: mean power = {np.mean(r**2):.3f}")
    ax[0].hist(r, bins=80, density=True, alpha=0.4, label=label)
    ax[0].plot(r_axis, rician_pdf(r_axis, K), "k", lw=1)
ax[0].set(xlabel="envelope r", ylabel="pdf", title="Histogram vs Rician pdf (black)")
ax[0].legend(); ax[0].grid(True)

for K_dB, a in zip([3, 10], ax[1:]):
    t, h, fm = rician_sos(fc, v, duration=2.0, fs=fs, K_dB=K_dB, seed=0)
    t0, hr, _ = rayleigh_sos(fc, v, duration=2.0, fs=fs, seed=0)
    a.plot(t, 20 * np.log10(np.abs(hr) + 1e-12), alpha=0.5, label="Rayleigh")
    a.plot(t, 20 * np.log10(np.abs(h) + 1e-12), label=f"Rician K={K_dB} dB")
    a.set(xlabel="time (s)", ylabel="envelope (dB)", title=f"Fading depth, K = {K_dB} dB")
    a.set_ylim(-30, 10); a.legend(); a.grid(True)
plt.tight_layout()
plt.savefig("rician_step4.png", dpi=150)
plt.show()
