"""Record raw IQ to captures/name.cu8, with the settings in name.json.

  python src/03_capture_iq.py --fake --seconds 3      no dongle needed
  python src/03_capture_iq.py --seconds 5             live dongle
"""
import argparse

import numpy as np

import sdr_common as sc

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--fake", action="store_true", help="record a simulated signal")
p.add_argument("--seconds", type=float, default=5)
p.add_argument("--fc", type=float, default=sc.FC / 1e6, help="centre frequency in MHz")
p.add_argument("--gain", type=float, default=sc.GAIN, help="tuner gain in dB")
p.add_argument("--name", help="file name without .cu8")
a = p.parse_args()

fc, fs = a.fc * 1e6, sc.FS
want = 2 * int(a.seconds * fs)                  # two bytes per sample

if a.fake:
    raw, gain = sc.fake_bytes(a.seconds, fc, fs), None
else:
    sdr = sc.open_sdr(fc, fs, a.gain)
    gain, chunks, got = sdr.gain, [], 0

    def on_bytes(buf, _ctx):
        """Called for every block. Streaming leaves no gaps between blocks."""
        global got
        if got < want:
            chunks.append(bytes(buf))
            got += len(chunks[-1])
            if got >= want:
                sdr.cancel_read_async()

    try:
        sdr.read_bytes_async(on_bytes, 256 * 1024)
    finally:
        sdr.close()
    raw = b"".join(chunks)[:want]

name = a.name or f"fm_{a.fc:.1f}".replace(".", "p") + ("_fake" if a.fake else "")
path = sc.save_recording(sc.CAPTURES / f"{name}.cu8", raw, fc, fs, gain, simulated=a.fake)

b = np.frombuffer(raw, dtype=np.uint8)
clipped = 100 * np.mean((b == 0) | (b == 255))
print(f"Saved {path} ({len(raw)/1e6:.1f} MB, {len(raw)/2/fs:.2f} s, {clipped:.2f}% clipped)")
if clipped > 0.1:
    print("Clipping: record again with a lower --gain.")
print(f"Next: src/04_fft_waterfall.py {path.relative_to(sc.ROOT)}")
