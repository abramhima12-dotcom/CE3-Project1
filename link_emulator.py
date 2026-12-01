# Project 1 - Part B (integration): BPSK link driven by the TIME-CORRELATED Part A emulator
# (sum-of-sinusoids, fc = 3.5 GHz, v = 60 km/h), not by independent random gains per symbol.
# Same closed-form theory as before: time averaging over many fades should give the same average BER,
# but errors now come in bursts (during fades).
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import trapezoid

FC, V_KMH, RS = 3.5e9, 60.0, 10_000          # carrier, speed, symbol rate (symbols/s)
FM = (V_KMH / 3.6) * FC / 3e8

def emulator_gain(n, K_dB, seed, N=64, chunk=100_000):
    """Yield the channel gain h[k] at symbol times k/RS in chunks (keeps memory small)."""
    rng = np.random.default_rng(seed)
    alpha = rng.uniform(0, 2 * np.pi, N); phi = rng.uniform(0, 2 * np.pi, N)
    fd = FM * np.cos(alpha)
    K = None if K_dB is None else 10 ** (K_dB / 10)
    fL = FM * np.cos(np.pi / 4)
    for s in range(0, n, chunk):
        t = np.arange(s, min(s + chunk, n)) / RS
        scat = np.exp(1j * (2 * np.pi * np.outer(t, fd) + phi)).sum(axis=1) / np.sqrt(N)
        if K is None:
            yield scat
        else:
            yield np.sqrt(K / (K + 1)) * np.exp(1j * (2 * np.pi * fL * t + 0.3)) + np.sqrt(1 / (K + 1)) * scat

def link_ber(ebn0_dB, K_dB, n_sym, seed):
    rng = np.random.default_rng(1000 + seed)
    N0 = 1 / 10 ** (ebn0_dB / 10)
    errs, pair, prev_err = 0, 0, 0
    last = False; n_after_err = 0; err_after_err = 0
    for h in emulator_gain(n_sym, K_dB, seed):
        m = len(h)
        bits = rng.integers(0, 2, m); s = 1 - 2.0 * bits
        noise = np.sqrt(N0 / 2) * (rng.standard_normal(m) + 1j * rng.standard_normal(m))
        z = ((h * s + noise) * np.conj(h)).real                 # coherent detection, perfect CSI
        e = (z < 0) != (bits == 1)
        errs += e.sum()
        n_after_err += e[:-1].sum(); err_after_err += (e[:-1] & e[1:]).sum()
    return errs / n_sym, (err_after_err / max(n_after_err, 1))

def theory(ebn0_dB, K_dB):
    g = 10 ** (np.asarray(ebn0_dB, dtype=float) / 10)
    if K_dB is None:
        mu = np.sqrt(g / (1 + g)); return 0.5 * (1 - mu)
    K = 10 ** (K_dB / 10)
    th = np.linspace(1e-6, np.pi / 2, 4000)[:, None]; s2 = np.sin(th) ** 2
    f = (1 + K) * s2 / ((1 + K) * s2 + g) * np.exp(-K * g / ((1 + K) * s2 + g))
    return trapezoid(f, th[:, 0], axis=0) / np.pi

snr = np.arange(0, 21, 4)
fine = np.linspace(0, 20, 201)
fig, ax = plt.subplots(figsize=(7.5, 5))
for (name, K_dB), c in zip([("Rayleigh", None), ("Rician K=3 dB", 3), ("Rician K=10 dB", 10)], ["r", "g", "b"]):
    ber, cond = [], []
    for e in snr:
        b = []; cb = []
        for seed in range(4):                              # 4 independent emulator realizations
            x, y = link_ber(e, K_dB, 400_000, seed)        # 40 s of channel each
            b.append(x); cb.append(y)
        ber.append(np.mean(b)); cond.append(np.mean(cb))
    ber = np.array(ber)
    ok = ber * 1_600_000 >= 100                        # at least 100 errors per plotted point
    ax.semilogy(snr[ok], ber[ok], "o", color=c, label=f"{name}: emulator link")
    ax.semilogy(fine, theory(fine, K_dB), "-", color=c, label=f"{name}: theory")
    i = list(snr).index(12)
    print(f"{name:15s} at 12 dB: emulator BER = {ber[i]:.2e}, theory = {float(np.ravel(theory(12, K_dB))[0]):.2e}, "
          f"P(error | previous symbol in error) = {cond[i]:.2f} (independent errors would give {ber[i]:.2e})")
ax.set(xlabel="Eb/N0 (dB)", ylabel="BER", title="BPSK over the time-correlated emulator, 60 km/h, 10 ksym/s", ylim=(1e-4, 1))
ax.grid(True, which="both"); ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig("link_emulator.png", dpi=150); plt.show()
