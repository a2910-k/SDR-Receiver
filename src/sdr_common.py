"""Shared pieces for the SDR starter scripts.

An RTL-SDR sends pairs of unsigned bytes: I, Q, I, Q, ...
Each pair is one complex sample x[n] = I + jQ. Its angle is the phase of the
radio wave measured against the tuned frequency, so a station ABOVE the tuned
frequency rotates one way and a station BELOW it rotates the other way.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

# Folder holding rtlsdr.dll and libusb-1.0.dll (Windows only). Change if needed.
RTLSDR_DLL_DIR = r"C:\rtl-sdr\x64"

FS = 2.4e6      # samples per second
FC = 101.0e6    # tuned (centre) frequency in Hz
GAIN = 20.0     # tuner gain in dB

# Melbourne FM stations, used only to label plots.
STATIONS = {100.3e6: "Nova 100", 101.1e6: "Mix 101.1", 101.9e6: "Fox FM",
            105.1e6: "Triple M", 107.5e6: "Triple J"}

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if HERE.name == "src" else HERE
CAPTURES = ROOT / "captures"    # recordings (ignored by git)
RESULTS = ROOT / "results"      # plots you want to show


# ---------- bytes <-> IQ ----------
def bytes_to_iq(raw):
    """Unsigned bytes 0..255 -> complex samples with I and Q in -1..+1."""
    b = np.frombuffer(raw, dtype=np.uint8).astype(np.float32)
    b = (b[: len(b) // 2 * 2] - 127.5) / 127.5      # 127.5 is the ADC's zero
    return b[0::2] + 1j * b[1::2]


def iq_to_bytes(x):
    """Complex samples -> unsigned bytes, clipping like the real ADC."""
    out = np.empty(2 * len(x), dtype=np.uint8)
    out[0::2] = np.clip(np.round(x.real * 127.5 + 127.5), 0, 255)
    out[1::2] = np.clip(np.round(x.imag * 127.5 + 127.5), 0, 255)
    return out.tobytes()


def save_recording(path, raw, fc, fs, gain, **extra):
    """Write name.cu8 plus name.json. A recording is useless without its settings."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    meta = {"center_freq_hz": fc, "sample_rate_hz": fs, "gain_db": gain,
            "format": "cu8", **extra}
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    return path


def load_recording(path):
    """Return (iq, settings) for a .cu8 file."""
    path = Path(path)
    if not path.exists():
        sys.exit(f"Can't find {path}. Run 03_capture_iq.py first.")
    meta = {"center_freq_hz": FC, "sample_rate_hz": FS, "gain_db": None}
    side = path.with_suffix(".json")
    if side.exists():
        meta.update(json.loads(side.read_text()))
    else:
        print(f"No {side.name} found, so assuming {FC/1e6} MHz and {FS/1e6} MS/s.")
    return bytes_to_iq(path.read_bytes()), meta


# ---------- spectrum maths ----------
def power_spectrum(x, fs, nfft=1024):
    """Averaged spectrum. Returns (offset from centre in Hz, power in dB).

    Cut x into blocks of nfft samples, multiply by a Hann window, FFT, square,
    then average the blocks. Averaging K blocks cuts the noise variance by K.
    """
    k = len(x) // nfft
    if k == 0:
        raise ValueError(f"Need at least {nfft} samples, got {len(x)}")
    w = np.hanning(nfft).astype(np.float32)
    total = np.zeros(nfft)
    for start in range(0, k, 512):                      # 512 blocks at a time
        n = min(512, k - start)
        blocks = x[start * nfft:(start + n) * nfft].reshape(n, nfft)
        total += (np.abs(np.fft.fft(blocks * w, axis=1)) ** 2).sum(axis=0)
    p = np.fft.fftshift(total / k) / w.sum() ** 2       # 0 Hz moved to the middle
    f = np.fft.fftshift(np.fft.fftfreq(nfft, 1 / fs))
    return f, 10 * np.log10(p + 1e-15)


def waterfall(x, fs, nfft=1024, rows=400):
    """Spectrum against time. Returns (offset Hz, time s, dB array [time, freq])."""
    per_row = max(1, len(x) // nfft // rows)
    step = per_row * nfft
    n = len(x) // step
    out = np.empty((n, nfft), dtype=np.float32)
    for i in range(n):
        f, out[i] = power_spectrum(x[i * step:(i + 1) * step], fs, nfft)
    return f, np.arange(n) * step / fs, out


# ---------- simulated signal ----------
def _noise_audio(n, fs, cutoff, rng):
    """Random audio limited to `cutoff` Hz, a stand-in for speech and music."""
    fa = 48000.0
    m = int(n / fs * fa) + 2
    spec = np.fft.rfft(rng.standard_normal(m))
    spec[np.fft.rfftfreq(m, 1 / fa) > cutoff] = 0
    a = np.fft.irfft(spec, m)
    return np.interp(np.arange(n) / fs, np.arange(m) / fa, a / np.abs(a).max())


def fake_iq(seconds, fc=FC, fs=FS, seed=1):
    """Three FM stations, a short repeating burst, the DC spike and noise.

    Each station carries a known test tone (440, 1000 and 2000 Hz) under random
    audio, so later you can check that your FM demodulator finds the right tone.
    """
    rng = np.random.default_rng(seed)
    n = int(seconds * fs)
    t = np.arange(n) / fs
    x = np.zeros(n, dtype=np.complex64)
    for f_station, tone, amp in ((100.3e6, 440, 0.16), (101.1e6, 1000, 0.22),
                                 (101.9e6, 2000, 0.10)):
        offset = f_station - fc
        if abs(offset) > fs / 2:
            continue                                    # outside what we can see
        audio = 0.4 * np.sin(2 * np.pi * tone * t) + 0.6 * _noise_audio(n, fs, 15e3, rng)
        # FM: the audio sets the frequency, so its running sum sets the phase.
        phase = 2 * np.pi * (offset * t + 75e3 * np.cumsum(audio) / fs)
        x += (amp * np.exp(1j * phase)).astype(np.complex64)
    on = (t % 0.5) < 0.06                               # burst: 60 ms, twice a second
    x += (0.08 * on * np.exp(2j * np.pi * -250e3 * t)).astype(np.complex64)
    x += 0.03 + 0.02j                                   # the dongle's DC offset
    x += (0.02 * (rng.standard_normal(n) + 1j * rng.standard_normal(n))).astype(np.complex64)
    return x


def fake_bytes(seconds, fc=FC, fs=FS, seed=1):
    return iq_to_bytes(fake_iq(seconds, fc, fs, seed))


# ---------- dongle ----------
def open_sdr(fc=FC, fs=FS, gain=GAIN):
    """Open the dongle and set it up, with a readable message if that fails."""
    if sys.platform == "win32" and os.path.isdir(RTLSDR_DLL_DIR):
        # Python 3.8+ ignores PATH for DLLs, so point it at the folder directly.
        os.add_dll_directory(RTLSDR_DLL_DIR)
    try:
        from rtlsdr import RtlSdr
    except ModuleNotFoundError:
        sys.exit("pyrtlsdr isn't installed. Run: "
                 r".venv\Scripts\python.exe -m pip install -r requirements.txt")
    except (ImportError, OSError, AttributeError) as e:
        sys.exit(f"Could not load the RTL-SDR driver library ({e}).\n"
                 f"Check that {RTLSDR_DLL_DIR} holds rtlsdr.dll and libusb-1.0.dll, "
                 "or change RTLSDR_DLL_DIR in sdr_common.py.\n"
                 "No dongle yet? Add --fake.")
    try:
        sdr = RtlSdr()
        sdr.sample_rate = fs
        sdr.center_freq = fc
        sdr.gain = gain
    except Exception as e:
        sys.exit(f"Could not open the dongle ({e}).\nCheck that it is plugged in, "
                 "SDR# is closed and the Zadig step is done. No dongle yet? Add --fake.")
    sdr.read_bytes(256 * 1024)                          # throw away settling samples
    return sdr


# ---------- plotting ----------
def label_stations(ax, fc, fs):
    for f, name in STATIONS.items():
        if abs(f - fc) < fs / 2:
            ax.axvline(f / 1e6, color="tab:orange", lw=0.8, ls="--", alpha=0.7)
            ax.text(f / 1e6, 0.98, " " + name, transform=ax.get_xaxis_transform(),
                    va="top", fontsize=9, color="tab:orange")


def show(plt):
    """Open the plot window, or carry on quietly if this machine has none."""
    if plt.get_backend().lower() != "agg":
        plt.show()
