"""Four views of a recording: spectrum, waterfall, I and Q, and Q against I.

  python src/04_fft_waterfall.py captures/fm_101p0_fake.cu8

Try --nfft 256 and --nfft 8192, then --dc-remove. The figure goes to results/.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import sdr_common as sc

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("file", help="a .cu8 recording")
p.add_argument("--nfft", type=int, default=1024, help="FFT size")
p.add_argument("--dc-remove", action="store_true", help="subtract the mean first")
a = p.parse_args()

x, meta = sc.load_recording(a.file)
fc, fs = meta["center_freq_hz"], meta["sample_rate_hz"]
if a.dc_remove:
    x = x - x.mean()

f, db = sc.power_spectrum(x, fs, a.nfft)
fw, t, wf = sc.waterfall(x, fs, a.nfft)
mhz = (fc + f) / 1e6

fig, ax = plt.subplots(2, 2, figsize=(13, 8))
ax[0, 0].plot(mhz, db, lw=0.8)
ax[0, 0].set(title="Averaged spectrum", xlabel="Frequency (MHz)", ylabel="Power (dB)",
             xlim=(mhz[0], mhz[-1]), ylim=(db.min() - 3, db.max() + 8))
ax[0, 0].grid(alpha=0.3)
sc.label_stations(ax[0, 0], fc, fs)

lo, hi = np.percentile(wf, [5, 99.7])
im = ax[0, 1].imshow(wf, aspect="auto", origin="lower", cmap="viridis", vmin=lo, vmax=hi,
                     extent=(mhz[0], mhz[-1], 0, len(x) / fs))
ax[0, 1].set(title="Waterfall", xlabel="Frequency (MHz)", ylabel="Time (s)")
fig.colorbar(im, ax=ax[0, 1], label="dB")

us = np.arange(min(300, len(x))) / fs * 1e6
ax[1, 0].plot(us, x.real[:300], label="I")
ax[1, 0].plot(us, x.imag[:300], label="Q")
ax[1, 0].set(title="First 300 samples", xlabel="Time (µs)", ylabel="Amplitude")
ax[1, 0].legend(loc="upper right")
ax[1, 0].grid(alpha=0.3)

s = x[:: max(1, len(x) // 5000)]
ax[1, 1].plot(s.real, s.imag, ".", ms=2, alpha=0.4)
ax[1, 1].set(title="Q against I", xlabel="I", ylabel="Q", xlim=(-1.05, 1.05), ylim=(-1.05, 1.05))
ax[1, 1].set_aspect("equal")
ax[1, 1].grid(alpha=0.3)

fig.suptitle(f"{Path(a.file).name}: {fc/1e6:.1f} MHz, {fs/1e6:.1f} MS/s, N = {a.nfft}"
             + (", simulated" if meta.get("simulated") else ""))
fig.tight_layout()
sc.RESULTS.mkdir(exist_ok=True)
tag = ("" if a.nfft == 1024 else f"_n{a.nfft}") + ("_nodc" if a.dc_remove else "")
out = sc.RESULTS / f"{Path(a.file).stem}{tag}.png"
fig.savefig(out, dpi=140)
print("Saved", out)
print(f"Bin width {fs/a.nfft/1e3:.2f} kHz; one FFT covers {a.nfft/fs*1e6:.0f} µs.")
sc.show(plt)
