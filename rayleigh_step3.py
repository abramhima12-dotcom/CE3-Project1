# Project 1 - Part A, step 3: level-crossing rate (LCR) and average fade duration (AFD)
# rho = threshold / rms envelope.  Theory for Rayleigh fading:
#   LCR(rho) = sqrt(2*pi) * fm * rho * exp(-rho^2)          [crossings per second]
#   AFD(rho) = (exp(rho^2) - 1) / (rho * fm * sqrt(2*pi))   [seconds]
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

def lcr_afd(env, fs, rho_list):
    """Measure LCR (upward crossings/s) and AFD (s) of the envelope for each rho."""
    r = env / np.sqrt(np.mean(env**2))          # normalise to rms = 1
    T = len(r) / fs
    lcr, afd = [], []
    for rho in rho_list:
        below = r < rho
        up = np.sum(below[:-1] & ~below[1:])    # transitions below -> above
        lcr.append(up / T)
        afd.append((np.sum(below) / fs) / max(up, 1))   # time below / number of fades
    return np.array(lcr), np.array(afd)

fc = 3.5e9
rho = np.linspace(0.1, 2.5, 25)
fig, axs = plt.subplots(2, 3, figsize=(15, 7))
for k, v in enumerate([3, 60, 120]):
    fm = (v / 3.6) * fc / 3e8
    fs = 20 * fm                                 # 20 samples per max Doppler period
    t, h, _ = rayleigh_sos(fc, v, duration=3000 / fm, fs=fs, seed=k)
    lcr, afd = lcr_afd(np.abs(h), fs, rho)
    lcr_th = np.sqrt(2 * np.pi) * fm * rho * np.exp(-rho**2)
    afd_th = (np.exp(rho**2) - 1) / (rho * fm * np.sqrt(2 * np.pi))
    print(f"v={v} km/h fm={fm:.1f} Hz  max relative LCR error (rho 0.3-1.5) = "
          f"{np.max(np.abs(lcr - lcr_th)[(rho > 0.3) & (rho < 1.5)] / lcr_th[(rho > 0.3) & (rho < 1.5)]):.3f}")
    axs[0, k].plot(rho, lcr, "o", label="simulated")
    axs[0, k].plot(rho, lcr_th, "r", label="theory")
    axs[0, k].set(xlabel="rho = R / R_rms", ylabel="LCR (crossings/s)", title=f"LCR, v={v} km/h, fm={fm:.1f} Hz")
    axs[0, k].legend(); axs[0, k].grid(True)
    axs[1, k].semilogy(rho, afd * 1e3, "o", label="simulated")
    axs[1, k].semilogy(rho, afd_th * 1e3, "r", label="theory")
    axs[1, k].set(xlabel="rho = R / R_rms", ylabel="AFD (ms)", title=f"AFD, v={v} km/h")
    axs[1, k].legend(); axs[1, k].grid(True, which="both")
plt.tight_layout()
plt.savefig("rayleigh_step3.png", dpi=150)
plt.show()
