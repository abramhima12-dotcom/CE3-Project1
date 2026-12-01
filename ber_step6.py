# Project 1 - Part B, step 1: BPSK and QPSK BER over AWGN, Rayleigh and Rician (K = 3, 10 dB)
# Flat fading, one independent fading gain per symbol (ideal interleaving), perfect channel knowledge
# at the receiver (coherent detection). Compared against closed-form BER.
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import erfc
from scipy.integrate import trapezoid

rng = np.random.default_rng(1)
Q = lambda x: 0.5 * erfc(x / np.sqrt(2))

def fading_gain(n, K_dB=None):
    """Complex channel gains with E|h|^2 = 1. K_dB=None -> Rayleigh, 'awgn' handled outside."""
    scat = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2)
    if K_dB is None:
        return scat
    K = 10 ** (K_dB / 10)
    return np.sqrt(K / (K + 1)) + np.sqrt(1 / (K + 1)) * scat      # LOS part has phase 0 here

def simulate(mod, ebn0_dB, channel, nbits=2_000_000):
    """Returns the simulated BER. channel: 'awgn', 'rayleigh', ('rician', K_dB)."""
    k = 1 if mod == "BPSK" else 2
    nbits = (nbits // k) * k
    bits = rng.integers(0, 2, nbits)
    if mod == "BPSK":
        sym = 1 - 2 * bits.astype(float)                       # 0 -> +1, 1 -> -1
    else:  # QPSK, Gray mapping: one bit on I, one bit on Q, unit symbol energy
        b = bits.reshape(-1, 2)
        sym = ((1 - 2 * b[:, 0]) + 1j * (1 - 2 * b[:, 1])) / np.sqrt(2)
    Es_over_Eb = k
    n = len(sym)
    ebn0 = 10 ** (ebn0_dB / 10)
    N0 = 1 / (ebn0 * k)                                       # Es = 1, Eb = Es/k
    if channel == "awgn":
        h = np.ones(n)
    elif channel == "rayleigh":
        h = fading_gain(n)
    else:
        h = fading_gain(n, channel[1])
    noise = np.sqrt(N0 / 2) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    y = h * sym + noise
    z = y * np.conj(h) / (np.abs(h) ** 2)                      # perfect CSI equalisation
    if mod == "BPSK":
        rx = (z.real < 0).astype(int)
    else:
        rx = np.stack([(z.real < 0), (z.imag < 0)], axis=1).astype(int).ravel()
    return np.mean(rx != bits)

def theory(ebn0_dB, channel):
    g = 10 ** (np.asarray(ebn0_dB) / 10)                       # average Eb/N0 (gamma)
    if channel == "awgn":
        return Q(np.sqrt(2 * g))
    if channel == "rayleigh":
        return 0.5 * (1 - np.sqrt(g / (1 + g)))
    K = 10 ** (channel[1] / 10)                                # Rician, MGF form integrated numerically
    th = np.linspace(1e-6, np.pi / 2, 4000)[:, None]
    s2 = np.sin(th) ** 2
    f = (1 + K) * s2 / ((1 + K) * s2 + g) * np.exp(-K * g / ((1 + K) * s2 + g))
    return trapezoid(f, th[:, 0], axis=0) / np.pi

ebn0_dB = np.arange(0, 21, 2)
channels = [("AWGN", "awgn"), ("Rayleigh", "rayleigh"), ("Rician K=3 dB", ("rician", 3)), ("Rician K=10 dB", ("rician", 10))]
colors = ["k", "r", "g", "b"]
fig, axs = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
fine = np.linspace(0, 20, 201)
for ax, mod in zip(axs, ["BPSK", "QPSK"]):
    for (name, ch), c in zip(channels, colors):
        ber = np.array([simulate(mod, e, ch) for e in ebn0_dB])
        ok = ber * 2_000_000 >= 100          # plot only points with at least 100 bit errors
        if (~ok).any(): print(f"  ({(~ok).sum()} point(s) with fewer than 100 errors not plotted)")
        ax.semilogy(ebn0_dB[ok], ber[ok], "o", color=c, label=f"{name} sim")
        ax.semilogy(fine, theory(fine, ch), "-", color=c, label=f"{name} theory")
    ax.set(xlabel="Eb/N0 (dB)", title=f"{mod} BER", ylim=(1e-5, 1))
    ax.grid(True, which="both"); ax.legend(fontsize=7)
axs[0].set_ylabel("BER")
plt.tight_layout()
plt.savefig("ber_step6.png", dpi=150)
# a few numbers for the report
for name, ch in channels:
    print(f"{name}: BPSK sim BER at 10 dB = {simulate('BPSK', 10, ch):.2e}   theory = {float(np.ravel(theory(10, ch))[0]):.2e}")
plt.show()
