# CE3 Project 1: Multipath Fading Channel Simulation

Python simulation of wireless fading channels for the Communications Engineering 3 (CE3) course, Project 1.

Carrier frequency fc = 3.5 GHz, mobile speeds 3, 60 and 120 km/h.

## What the project covers

Part A: channel models
- Flat Rayleigh fading (sum of sinusoids, Clarke model), envelope and histogram
- Autocorrelation checked against the theoretical J0 curve
- Level crossing rate (LCR) and average fade duration (AFD)
- Rician fading, K = 3 dB and 10 dB
- Tapped delay line (frequency-selective channel): delay spread, coherence bandwidth, |H(f,t)|

Part B: link performance
- BPSK and QPSK BER over AWGN, Rayleigh and Rician, compared with closed-form BER
- MRC diversity with L = 1, 2, 4 branches
- SNR penalty at BER = 1e-3 and the fraction of time in deep fades
- BER with the time-correlated channel emulator in the loop

Part C1: AI part
- Classical (moment-based) Rician K estimator
- Gradient-boosted trees for LOS/NLOS classification and K estimation, compared with the classical estimator

## Files

- run_all.py : runs every script below in order and saves all figures
- rayleigh_step1.py, rayleigh_step2.py, rayleigh_step3.py : Rayleigh channel, autocorrelation, LCR/AFD
- rician_step4.py : Rician channel
- validation_extra.py : validation of the Rician emulator at 3, 60, 120 km/h
- tdl_step5.py : tapped delay line
- ber_step6.py : BPSK/QPSK BER
- mrc_step7.py : MRC diversity
- penalty_step8.py : SNR penalty and deep fades
- link_emulator.py : BER with the time-correlated emulator
- c1_data.py : data generation and classical K estimator (used by c1_ml.py)
- c1_ml.py : gradient-boosted trees vs classical estimator
- *.png : the figures produced by the scripts

## Requirements

- Python 3
- numpy, scipy, matplotlib, scikit-learn

## How to run on Windows

1. Install Python from python.org. During install, tick "Add Python to PATH".
2. Download this repository: click the green Code button, then Download ZIP. Right-click the ZIP and choose Extract All.
3. Open the extracted folder, click the address bar at the top, type cmd and press Enter. A terminal opens in that folder.
4. Install the libraries (one time only):

   python -m pip install numpy scipy matplotlib scikit-learn

5. Run everything:

   python run_all.py

   This takes a few minutes. No plot windows open. The PNG figures are saved in the same folder.

6. To run only one script, give part of its name:

   python run_all.py step4

   or run it directly:

   python ber_step6.py

Note: c1_ml.py needs c1_data.py in the same folder, so keep all files together.

## Notes

- Fixed random seeds are used, so results are reproducible.
- Terminal output prints OK or FAILED for each script.

## AI tools disclosure

AI tools were used to help write and explain parts of this code, as required by the course handbook. All team members reviewed and ran the code.

## Team
Team members:
- Abram Ehab (52210064)
- Mohamed Hussein (522100182)
- Hanen Mohamed (52210046)
- Dina Tharwat (52110147)

(Add team number, names and IDs here.)
