# Project 1 - Part A, step 5: frequency-selective channel (tapped delay line, TDL)
# Exponential power delay profile (PDP), RMS delay spread, coherence bandwidth, |H(f,t)| image.
import numpy as np
import matplotlib.pyplot as plt

def rayleigh_sos(fc, v_kmh, duration, fs, N=64, seed=0):
    rng = np.random.default_rng(seed)
    fm = (v_kmh / 3.6) * fc / 3e8
    t = np.arange(0, duration, 1 / fs)
    alpha = rng.uniform(0, 2 * np.pi, N)
    phi = rng.uniform(0, 2 * np.pi, N)
    fd = fm * np.cos(alpha)
    h = np.exp(1j * (2 * np.pi * np.outer(t, fd) + phi)).sum(axis=1) / np.sqrt(N)
    return t, h, fm

# ---- channel settings ----
fc, v = 3.5e9, 60.0
L = 12                      # number of taps
dtau = 0.5e-6               # tap spacing: 0.5 microseconds
tau_d = 1.0e-6              # exponential decay constant of the PDP
delays = np.arange(L) * dtau
P = np.exp(-delays / tau_d)
P = P / P.sum()             # normalise total power to 1

# ---- RMS delay spread and coherence bandwidth ----
mean_delay = np.sum(P * delays)
tau_rms = np.sqrt(np.sum(P * delays**2) - mean_delay**2)
df = np.linspace(0, 3e6, 3001)
Rf = np.abs(np.exp(-2j * np.pi * np.outer(df, delays)) @ P)   # |frequency correlation|
Bc50 = df[np.argmax(Rf < 0.5)]                                 # first frequency where correlation drops below 0.5
print(f"RMS delay spread = {tau_rms*1e6:.3f} us")
print(f"Coherence bandwidth (corr 0.5) = {Bc50/1e3:.0f} kHz   rule of thumb 1/(5*tau_rms) = {1/(5*tau_rms)/1e3:.0f} kHz")

# ---- time-varying tap gains: each tap is an independent Rayleigh process ----
fs, duration = 10000, 0.05
taps = []
for l in range(L):
    t, h, fm = rayleigh_sos(fc, v, duration, fs, seed=100 + l)
    taps.append(np.sqrt(P[l]) * h)
taps = np.array(taps)                       # shape (L, time)
print(f"Average total power = {np.mean(np.sum(np.abs(taps)**2, axis=0)):.3f} (should be close to 1)")

# ---- H(f,t) = sum_l h_l(t) * exp(-j 2 pi f tau_l) ----
f = np.linspace(-2e6, 2e6, 400)
E = np.exp(-2j * np.pi * np.outer(f, delays))     # shape (freq, L)
H = E @ taps                                      # shape (freq, time)

fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
ax[0].stem(delays * 1e6, P)
ax[0].set(xlabel="delay (us)", ylabel="relative power", title=f"Exponential PDP, RMS spread = {tau_rms*1e6:.2f} us")
ax[0].grid(True)
ax[1].plot(df / 1e3, Rf)
ax[1].axhline(0.5, color="r", ls="--")
ax[1].axvline(Bc50 / 1e3, color="r", ls=":")
ax[1].set(xlabel="frequency separation (kHz)", ylabel="|frequency correlation|", title=f"Coherence bandwidth = {Bc50/1e3:.0f} kHz")
ax[1].grid(True)
im = ax[2].imshow(20 * np.log10(np.abs(H) + 1e-12), aspect="auto", origin="lower",
                  extent=[0, duration * 1e3, f[0] / 1e6, f[-1] / 1e6], vmin=-30, vmax=5, cmap="viridis")
ax[2].set(xlabel="time (ms)", ylabel="frequency offset (MHz)", title="|H(f,t)| in dB")
plt.colorbar(im, ax=ax[2], label="dB")
plt.tight_layout()
plt.savefig("tdl_step5.png", dpi=150)
plt.show()
