# Project 1 - Part A, step 1: flat Rayleigh fading (sum of sinusoids, Clarke model)
import numpy as np
import matplotlib
import matplotlib.pyplot as plt

def rayleigh_sos(fc, v_kmh, duration, fs, N=64, seed=0):
    """Complex Rayleigh channel gain h(t) with unit average power E|h|^2 = 1."""
    rng = np.random.default_rng(seed)
    c = 3e8
    fm = (v_kmh / 3.6) * fc / c            # max Doppler frequency (Hz)
    t = np.arange(0, duration, 1 / fs)
    alpha = rng.uniform(0, 2 * np.pi, N)   # arrival angles of the N paths
    phi = rng.uniform(0, 2 * np.pi, N)     # random phase of each path
    fd = fm * np.cos(alpha)                # Doppler shift of each path
    h = np.exp(1j * (2 * np.pi * np.outer(t, fd) + phi)).sum(axis=1) / np.sqrt(N)
    return t, h, fm

fc, v = 3.5e9, 60.0                        # handbook: fc = 3.5 GHz, v = 3, 60, 120 km/h
t, h, fm = rayleigh_sos(fc, v, duration=2.0, fs=2000)
env = np.abs(h)

print(f"fm = {fm:.1f} Hz")
print(f"mean power E|h|^2 = {np.mean(env**2):.3f}  (should be close to 1)")

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(t, 20 * np.log10(env + 1e-12))
ax[0].set(xlabel="time (s)", ylabel="envelope (dB)", title=f"Rayleigh fading, v={v:.0f} km/h, fm={fm:.0f} Hz")
ax[0].grid(True)

# long run for a clean histogram
_, h2, _ = rayleigh_sos(fc, v, duration=200, fs=2000, seed=1)
r = np.abs(h2)
x = np.linspace(0, 4, 400)
sigma2 = 0.5                               # Rayleigh with E[r^2] = 1  ->  sigma^2 = 1/2
pdf = (x / sigma2) * np.exp(-x**2 / (2 * sigma2))
ax[1].hist(r, bins=80, density=True, alpha=0.6, label="simulated")
ax[1].plot(x, pdf, "r", label="Rayleigh pdf")
ax[1].set(xlabel="envelope r", ylabel="pdf", title="Histogram vs theory")
ax[1].legend(); ax[1].grid(True)
plt.tight_layout()
plt.savefig("rayleigh_step1.png", dpi=150)
plt.show()
