"""Draw frames.npy on the scope from the PC's headphone jack instead of the AFG.

The left channel drives X (scope input 1) and the right channel drives Y
(scope input 2), with the plug's sleeve on the scope ground. The video is one
continuous stereo WAV, so there are no chunk switches and no gaps; the sound
card blocks DC, so the picture may drift a little toward the centre.

  uv run python audio.py build   # frames.npy -> badapple_xy.wav
  uv run python audio.py play    # set the scope to XY and play the WAV
"""

import argparse
import wave
import winsound

import numpy as np
import pyvisa

import play

RATE = 48000  # samples per second per channel
LEVEL = 0.9  # fraction of the sound card's full scale


def build(frames, out):
    n = RATE // play.FPS  # samples per frame: one frame fills one 50 ms scope capture
    src = np.linspace(0, 1, frames.shape[1], endpoint=False)
    dst = np.linspace(0, 1, n, endpoint=False)
    samples = np.empty((len(frames), n, 2), np.int16)
    for i, f in enumerate(frames):
        for axis in range(2):
            samples[i, :, axis] = np.interp(dst, src, f[:, axis]) / 8191 * 32767 * LEVEL
    with wave.open(out, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(samples.tobytes())
    print(f"wrote {out}: {len(frames) * n / RATE:.1f} s, {n} samples per frame")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["build", "play"])
    ap.add_argument("--frames", default="frames.npy")
    ap.add_argument("--wav", default="badapple_xy.wav")
    ap.add_argument("--vdiv", type=float, default=0.1, help="scope volts per division")
    args = ap.parse_args()

    if args.command == "build":
        build(np.load(args.frames), args.wav)
    else:
        scope = pyvisa.ResourceManager().open_resource(play.SCOPE)
        scope.timeout = 10000
        play.setup_scope(scope, args.vdiv)
        winsound.PlaySound(args.wav, winsound.SND_FILENAME)


if __name__ == "__main__":
    main()
