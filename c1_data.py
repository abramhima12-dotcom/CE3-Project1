# Project 1 - Part C1, step 9: labelled channel data + classical (moment-based) K estimator
# Save this file as c1_data.py. The next step (the ML model) will import from it.
import numpy as np
import matplotlib.pyplot as plt

FC, V_KMH, FS = 3.5e9, 60.0, 2000          # carrier, speed, envelope sampling rate (Hz)
DURATION = 10.0                            # seconds per channel realization
WIN_SEC = [0.05, 0.1, 0.2, 0.5, 1.0]       # window lengths (seconds) we study
FM = (V_KMH / 3.6) * FC / 3e8

def realization(seed, K_dB, n_paths=64):
    """Envelope of one channel realization. K_dB=None -> NLOS (Rayleigh); otherwise LOS Rician."""
    rng = np.random.default_rng(seed)
    t = np.arange(0, DURATION, 1 / FS)
    alpha = rng.uniform(0, 2 * np.pi, n_paths); phi = rng.uniform(0, 2 * np.pi, n_paths)
    scat = np.exp(1j * (2 * np.pi * np.outer(t, FM * np.cos(alpha)) + phi)).sum(axis=1) / np.sqrt(n_paths)
    if K_dB is None:
        return np.abs(scat)
    K = 10 ** (K_dB / 10)
    los = np.exp(1j * (2 * np.pi * FM * np.cos(rng.uniform(0, 2 * np.pi)) * t + rng.uniform(0, 2 * np.pi)))
    return np.abs(np.sqrt(K / (K + 1)) * los + np.sqrt(1 / (K + 1)) * scat)

def make_set(seed0, n_real):
    """n_real independent realizations: half NLOS, half LOS with K uniform in [0, 15] dB.
    Returns envelopes (n_real, samples), label (1=LOS), K_dB (nan for NLOS)."""
    rng = np.random.default_rng(seed0)
    env, lab, kdb = [], [], []
    for i in range(n_real):
        los = i % 2 == 1
        K_dB = rng.uniform(0, 15) if los else None
        env.append(realization(seed0 + 1 + i, K_dB).astype(np.float32))
        lab.append(int(los)); kdb.append(K_dB if los else np.nan)
    return np.array(env), np.array(lab), np.array(kdb)

def windows(env, win_sec):
    """Cut each realization into non-overlapping windows. Returns (n_windows, W), realization index."""
    W = int(win_sec * FS)
    n = env.shape[1] // W
    w = env[:, : n * W].reshape(env.shape[0], n, W).reshape(-1, W)
    return w, np.repeat(np.arange(env.shape[0]), n)

def moment_k_estimate(w):
    """Classical estimator: K = s/(1-s), s = sqrt(1 - V), V = Var(r^2)/E[r^2]^2.  Returns K (linear)."""
    p = w.astype(np.float64) ** 2
    V = p.var(axis=1) / p.mean(axis=1) ** 2
    s = np.sqrt(np.clip(1 - V, 0, 0.999))
    return np.maximum(s / (1 - s), 1e-3)       # floor at -30 dB

if __name__ == "__main__":
    # TRAIN and TEST come from different realizations (different seeds) -> no leakage between them.
    env_tr, y_tr, k_tr = make_set(seed0=0, n_real=100)
    env_te, y_te, k_te = make_set(seed0=100000, n_real=100)
    print(f"train realizations: {len(y_tr)} | test realizations: {len(y_te)} | fm = {FM:.0f} Hz")
    acc, kerr = [], []
    for ws in WIN_SEC:
        w_tr, r_tr = windows(env_tr, ws); w_te, r_te = windows(env_te, ws)
        khat_tr = 10 * np.log10(moment_k_estimate(w_tr)); khat_te = 10 * np.log10(moment_k_estimate(w_te))
        # LOS/NLOS decision: threshold on K_hat, chosen on the TRAIN windows only
        cands = np.linspace(-20, 15, 141)
        accs = [np.mean((khat_tr > c) == y_tr[r_tr].astype(bool)) for c in cands]
        thr = cands[int(np.argmax(accs))]
        a = np.mean((khat_te > thr) == y_te[r_te].astype(bool))
        los_te = y_te[r_te] == 1
        mae = np.mean(np.abs(khat_te[los_te] - k_te[r_te][los_te]))
        acc.append(a); kerr.append(mae)
        print(f"window {ws*1000:5.0f} ms ({w_te.shape[1]:4d} samples, {w_te.shape[0]:4d} test windows): "
              f"threshold {thr:5.1f} dB | LOS/NLOS accuracy {a*100:5.1f} % | K MAE (LOS) {mae:5.2f} dB")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].semilogx(np.array(WIN_SEC) * 1000, np.array(acc) * 100, "o-"); ax[0].set(xlabel="window length (ms)", ylabel="LOS/NLOS accuracy (%)", title="Classical estimator: accuracy"); ax[0].grid(True, which="both")
    ax[1].semilogx(np.array(WIN_SEC) * 1000, kerr, "o-"); ax[1].set(xlabel="window length (ms)", ylabel="K error, MAE (dB)", title="Classical estimator: K error"); ax[1].grid(True, which="both")
    plt.tight_layout(); plt.savefig("c1_classical.png", dpi=150); plt.show()
