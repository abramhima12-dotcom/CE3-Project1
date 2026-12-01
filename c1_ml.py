# Project 1 - Part C1, step 10: gradient-boosted trees for LOS/NLOS detection and K regression,
# compared with the classical moment estimator. Needs c1_data.py in the same folder
# and scikit-learn:  python -m pip install scikit-learn
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import kurtosis, skew
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from c1_data import make_set, windows, moment_k_estimate, WIN_SEC

def features(w):
    """Scale-free statistics of each envelope window (no K estimate is used as a feature)."""
    w = w.astype(np.float64)
    rms = np.sqrt(np.mean(w ** 2, axis=1, keepdims=True))
    r = w / rms                                          # normalise to rms = 1
    p = r ** 2
    return np.column_stack([
        p.var(axis=1),                                   # normalised variance of power
        kurtosis(r, axis=1), skew(r, axis=1),
        r.mean(axis=1), r.std(axis=1),
        r.min(axis=1), np.percentile(r, 10, axis=1), np.percentile(r, 90, axis=1), r.max(axis=1),
        np.mean(p < 0.1, axis=1),                        # fraction of time in deep fades (< -10 dB)
    ])

# Train and test come from DIFFERENT realizations (different seeds); no window of a test realization is seen in training.
env_tr, y_tr, k_tr = make_set(seed0=0, n_real=200)
env_te, y_te, k_te = make_set(seed0=100000, n_real=100)
print(f"train realizations {len(y_tr)}, test realizations {len(y_te)}")

res = {"acc_ml": [], "acc_cl": [], "mae_ml": [], "mae_cl": []}
for ws in WIN_SEC:
    w_tr, r_tr = windows(env_tr, ws); w_te, r_te = windows(env_te, ws)
    X_tr, X_te = features(w_tr), features(w_te)
    ytr, yte = y_tr[r_tr], y_te[r_te]
    ktr, kte = k_tr[r_tr], k_te[r_te]
    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=0).fit(X_tr, ytr)
    acc_ml = np.mean(clf.predict(X_te) == yte)
    los_tr, los_te = ytr == 1, yte == 1
    reg = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.1, random_state=0).fit(X_tr[los_tr], ktr[los_tr])
    mae_ml = np.mean(np.abs(reg.predict(X_te[los_te]) - kte[los_te]))
    # classical baseline: same protocol as c1_data.py (threshold picked on train windows only)
    kh_tr = 10 * np.log10(moment_k_estimate(w_tr)); kh_te = 10 * np.log10(moment_k_estimate(w_te))
    cands = np.linspace(-20, 15, 141)
    thr = cands[int(np.argmax([np.mean((kh_tr > c) == ytr.astype(bool)) for c in cands]))]
    acc_cl = np.mean((kh_te > thr) == yte.astype(bool))
    mae_cl = np.mean(np.abs(kh_te[los_te] - kte[los_te]))
    for k, v in zip(res, [acc_ml, acc_cl, mae_ml, mae_cl]):
        res[k].append(v)
    print(f"window {ws*1000:5.0f} ms | accuracy: ML {acc_ml*100:5.1f} % vs classical {acc_cl*100:5.1f} % | "
          f"K MAE: ML {mae_ml:4.2f} dB vs classical {mae_cl:4.2f} dB")

x = np.array(WIN_SEC) * 1000
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].semilogx(x, np.array(res["acc_ml"]) * 100, "o-", label="gradient boosting")
ax[0].semilogx(x, np.array(res["acc_cl"]) * 100, "s--", label="classical (moment)")
ax[0].set(xlabel="window length (ms)", ylabel="LOS/NLOS accuracy (%)", title="Detection accuracy"); ax[0].legend(); ax[0].grid(True, which="both")
ax[1].semilogx(x, res["mae_ml"], "o-", label="gradient boosting")
ax[1].semilogx(x, res["mae_cl"], "s--", label="classical (moment)")
ax[1].set(xlabel="window length (ms)", ylabel="K error, MAE (dB)", title="K estimation error (LOS windows)"); ax[1].legend(); ax[1].grid(True, which="both")
plt.tight_layout(); plt.savefig("c1_ml.png", dpi=150); plt.show()
