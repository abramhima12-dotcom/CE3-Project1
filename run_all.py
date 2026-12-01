"""Run every script of Project 1 and save all figures (PNG) in this folder.
Usage:  python run_all.py            (all scripts, a few minutes)
        python run_all.py step4      (only scripts whose name contains 'step4')
Plot windows are NOT opened (headless mode); the PNG files are written next to the scripts.
Requires: numpy, scipy, matplotlib, scikit-learn.
"""
import os, subprocess, sys, time

SCRIPTS = [
    ("rayleigh_step1.py", "Fig: Rayleigh envelope + histogram (A.1, A.3a)"),
    ("rayleigh_step2.py", "Fig: Rayleigh autocorrelation vs J0 at 3/60/120 km/h (A.3b)"),
    ("rayleigh_step3.py", "Fig: Rayleigh LCR and AFD at 3/60/120 km/h (A.3c)"),
    ("rician_step4.py", "Fig: Rician envelope, K = 3 and 10 dB (A.2)"),
    ("validation_extra.py", "Figs: histograms at 3 speeds, Rician autocorrelation, Rician LCR/AFD (A.3)"),
    ("tdl_step5.py", "Fig: tapped delay line, delay spread, coherence bandwidth, |H(f,t)| (A.4)"),
    ("ber_step6.py", "Fig: BPSK/QPSK BER over AWGN, Rayleigh, Rician (B.1)"),
    ("mrc_step7.py", "Fig: MRC with L = 1, 2, 4 (B.2)"),
    ("penalty_step8.py", "Fig: SNR penalty at BER 1e-3 and deep-fade fraction (B.3)"),
    ("link_emulator.py", "Fig: BER with the time-correlated emulator in the loop (B, integration)"),
    ("c1_data.py", "Fig: classical K estimator baseline (C1)"),
    ("c1_ml.py", "Fig: gradient boosting vs classical estimator (C1)"),
]

here = os.path.dirname(os.path.abspath(__file__))
pattern = sys.argv[1] if len(sys.argv) > 1 else ""
env = dict(os.environ, MPLBACKEND="Agg")
failed = []
for name, what in SCRIPTS:
    if pattern not in name:
        continue
    t0 = time.time()
    print(f"\n=== {name}: {what}", flush=True)
    r = subprocess.run([sys.executable, name], cwd=here, env=env)
    print(f"--- {name}: {'OK' if r.returncode == 0 else 'FAILED'} ({time.time() - t0:.0f} s)", flush=True)
    if r.returncode != 0:
        failed.append(name)
print("\nAll done." if not failed else f"\nFailed: {failed}")
sys.exit(1 if failed else 0)
