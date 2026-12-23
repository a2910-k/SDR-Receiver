"""Plot the averaged spectrum around one frequency and save it to results/.

  python src/02_first_spectrum.py --fake                      no dongle needed
  python src/02_first_spectrum.py                             live dongle
  python src/02_first_spectrum.py --live                      keeps updating
  python src/02_first_spectrum.py --file captures/x.cu8       from a recording
"""
import argparse

import matplotlib.pyplot as plt

import sdr_common as sc

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--fake", action="store_true", help="use a simulated signal")
p.add_argument("--file", help="use a .cu8 recording")
p.add_argument("--live", action="store_true", help="keep updating (dongle only)")
p.add_argument("--fc", type=float, default=sc.FC / 1e6, help="centre frequency in MHz")
p.add_argument("--gain", type=float, default=sc.GAIN, help="tuner gain in dB")
p.add_argument("--nfft", type=int, default=1024, help="FFT size")
a = p.parse_args()

fc, fs, blocks, sdr = a.fc * 1e6, sc.FS, 200, None
if a.file:
    x, meta = sc.load_recording(a.file)
    fc, fs, source = meta["center_freq_hz"], meta["sample_rate_hz"], "recording"
elif a.fake:
    x, source = sc.bytes_to_iq(sc.fake_bytes(0.2, fc, fs)), "simulated"
else:
    sdr = sc.open_sdr(fc, fs, a.gain)
    source = "live"


def read():
    return sc.bytes_to_iq(bytes(sdr.read_bytes(2 * blocks * a.nfft)))


if sdr:
    x = read()
f, db = sc.power_spectrum(x[: blocks * a.nfft], fs, a.nfft)

fig, ax = plt.subplots(figsize=(10, 5))
line, = ax.plot((fc + f) / 1e6, db, lw=0.9)
sc.label_stations(ax, fc, fs)
ax.set(xlabel="Frequency (MHz)", ylabel="Power (dB, full scale = 0)",
       title=f"Spectrum around {fc/1e6:.1f} MHz ({source})",
       xlim=((fc - fs / 2) / 1e6, (fc + fs / 2) / 1e6))
ax.set_ylim(db.min() - 3, db.max() + 8)
ax.grid(alpha=0.3)
fig.tight_layout()

sc.RESULTS.mkdir(exist_ok=True)
out = sc.RESULTS / ("first_spectrum_simulated.png" if a.fake else "first_spectrum.png")
fig.savefig(out, dpi=150)
print("Saved", out)
print(f"Each FFT bin is {fs / a.nfft / 1e3:.2f} kHz wide.")
print("Next: src/03_capture_iq.py" + (" --fake --seconds 3" if a.fake else " --seconds 5"))

try:
    if sdr and a.live:
        from matplotlib.animation import FuncAnimation

        def update(_):
            line.set_ydata(sc.power_spectrum(read(), fs, a.nfft)[1])
            return line,

        anim = FuncAnimation(fig, update, interval=50, cache_frame_data=False)
    sc.show(plt)
finally:
    if sdr:
        sdr.close()
