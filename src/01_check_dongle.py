"""Check the driver, name the tuner chip and check the gain. Needs the dongle."""
import argparse

import numpy as np

import sdr_common as sc

TUNERS = {0: "unknown", 1: "E4000", 2: "FC0012", 3: "FC0013", 4: "FC2580",
          5: "R820T / R860", 6: "R828D (RTL-SDR Blog V4)"}

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--fc", type=float, default=sc.FC / 1e6, help="centre frequency in MHz")
p.add_argument("--gain", type=float, default=sc.GAIN, help="tuner gain in dB")
a = p.parse_args()

sdr = sc.open_sdr(a.fc * 1e6, sc.FS, a.gain)
try:
    print("Dongle opened.")
    print("Tuner chip: ", TUNERS.get(sdr.get_tuner_type(), "not recognised"))
    print("Sample rate:", sdr.sample_rate / 1e6, "MS/s")
    print("Centre:     ", sdr.center_freq / 1e6, "MHz")
    print("Gain:       ", sdr.gain, "dB")
    raw = np.frombuffer(bytes(sdr.read_bytes(1024 * 1024)), dtype=np.uint8)
finally:
    sdr.close()

clipped = 100 * np.mean((raw == 0) | (raw == 255))
rms = np.sqrt(np.mean(np.abs(sc.bytes_to_iq(raw.tobytes())) ** 2))
print(f"Level:       {rms:.3f} of full scale, {clipped:.2f}% of samples clipped")
if clipped > 0.1:
    print("Too strong. Lower --gain by about 10 dB.")
elif rms < 0.02:
    print("Very weak. Check the antenna, then try --gain 35.")
else:
    print("Level looks healthy. Next: src/02_first_spectrum.py")
