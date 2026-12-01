# Project 1 - Part B, step 2: BPSK with L-branch maximal-ratio combining (MRC), L = 1, 2, 4
# Independent branches, each with average Eb/N0 = gamma (per-branch SNR). Perfect channel knowledge.
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import trapezoid
from scipy.special import comb

rng = np.random.default_rng(2)

def branch_gains(n, L, K_dB=None):
    scat = (rng.standard_normal((n, L)) + 1j * rng.standard_normal((n, L))) / np.sqrt(2)
    if K_dB is None:
        return scat
    K = 10 ** (K_dB / 10)
    return np.sqrt(K / (K + 1)) + np.sqrt(1 / (K + 1)) * scat

def simulate_mrc(ebn0_dB, L, K_dB=None, nbits=2_000_000):
    bits = rng.integers(0, 2, nbits)
    s = 1 - 2 * bits.astype(float)
    N0 = 1 / 10 ** (ebn0_dB / 10)                            # Eb = 1 per branch
    h = branch_gains(nbits, L, K_dB)
    noise = np.sqrt(N0 / 2) * (rng.standard_normal((nbits, L)) + 1j * rng.standard_normal((nbits, L)))
    y = h * s[:, None] + noise
    z = np.sum(np.conj(h) * y, axis=1)                       # MRC: weight each branch by conj(h), then add
    return np.mean((z.real < 0) != (bits == 1))

def theory_mrc(ebn0_dB, L, K_dB=None):
    g = 10 ** (np.asarray(ebn0_dB, dtype=float) / 10)
    if K_dB is None:                                         # Rayleigh, closed form
        mu = np.sqrt(g / (1 + g))
        return sum(comb(L - 1 + k, k) * ((1 + mu) / 2) ** k for k in range(L)) * ((1 - mu) / 2) ** L
    K = 10 ** (K_dB / 10)                                    # Rician, MGF integral (product over branches)
    th = np.linspace(1e-6, np.pi / 2, 4000)[:, None]
    s2 = np.sin(th) ** 2
    m = (1 + K) * s2 / ((1 + K) * s2 + g) * np.exp(-K * g / ((1 + K) * s2 + g))
    return trapezoid(m ** L, th[:, 0], axis=0) / np.pi

sim_snr = np.arange(0, 17, 2)
fine = np.linspace(0, 30, 301)
cases = [("Rayleigh", None), ("Rician K=3 dB", 3), ("Rician K=10 dB", 10)]
colors = {1: "r", 2: "g", 4: "b"}
fig, axs = plt.subplots(1, 3, figsize=(17, 5), sharey=True)
for ax, (name, K_dB) in zip(axs, cases):
    for L in [1, 2, 4]:
        ber = np.array([simulate_mrc(e, L, K_dB) for e in sim_snr])
        ok = ber * 2_000_000 >= 100          # plot only points with at least 100 bit errors
        if (~ok).any(): print(f"  ({(~ok).sum()} point(s) with fewer than 100 errors not plotted)")
        ax.semilogy(sim_snr[ok], ber[ok], "o", color=colors[L], label=f"L={L} sim")
        ax.semilogy(fine, theory_mrc(fine, L, K_dB), "-", color=colors[L], label=f"L={L} theory")
    ax.set(xlabel="average Eb/N0 per branch (dB)", title=f"BPSK + MRC, {name}", ylim=(1e-6, 1))
    ax.grid(True, which="both"); ax.legend(fontsize=8)
axs[0].set_ylabel("BER")
plt.tight_layout()
plt.savefig("mrc_step7.png", dpi=150)

# slope check on the Rayleigh curves: how many decades does BER drop per 10 dB? (about L)
for L in [1, 2, 4]:
    b20, b30 = theory_mrc(20, L)[()], theory_mrc(30, L)[()]
    print(f"Rayleigh L={L}: theory BER 20 dB = {b20:.2e}, 30 dB = {b30:.2e}, slope = {np.log10(b20 / b30):.2f} decades per 10 dB")
plt.show()
