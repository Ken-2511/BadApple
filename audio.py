"""Draw frames.npy on the scope from the PC's headphone jack instead of the AFG.

The left channel drives X (scope input 1) and the right channel drives Y
(scope input 2), with the plug's sleeve on the scope ground. The video is one
continuous stereo WAV, so there are no chunk switches and no gaps; the sound
card blocks DC, so the picture may drift a little toward the centre.

With --marker, Y is held for a few samples in the empty band above the 4:3
picture exactly mid-frame. Triggering the scope on channel 2 rising into that
band (Normal mode, trigger point at the centre of the screen) makes every
50 ms capture show exactly one frame instead of parts of two.

`play` sends the WAV to the headphone jack (--xy-device) and the video's own
soundtrack to another output (--sound-device) at the same time.

  uv run python audio.py build                                   # frames.npy -> badapple_xy.wav
  uv run python audio.py build --marker --frames frames_top.npy  # -> badapple_xy_trig.wav
  uv run python audio.py build --marker --frames frames_top30.npy --fps 30 --window 20 \
      --trigger left --wav badapple_xy_30_left.wav             # see build_windowed
  uv run python audio.py play --wav FILE [--delay MS] [--setup-scope]
"""

import argparse
import threading
import wave

import numpy as np
import pyvisa
import sounddevice as sd

import play

RATE = 48000  # samples per second per channel
LEVEL = 0.9  # fraction of the sound card's full scale
MARKER = 4  # samples the frame marker is held; one would be flattened by the output filter


def build(frames, out, marker, scale):
    n = RATE // play.FPS  # samples per frame: one frame fills one 50 ms scope capture
    m = MARKER if marker else 0
    h = (n - m) // 2  # with a marker: samples before it
    samples = np.empty((len(frames), n, 2), np.int16)
    for i, f in enumerate(frames):
        if marker:
            # Trace the path back from its end to its start, then forward
            # again, so the frame's start (its highest point, with
            # extract.py --start-at-top) falls exactly mid-frame, where the
            # marker goes. Consecutive frames end close together, so the jump
            # between frames stays short too.
            f = np.concatenate([f[::-1], f])
        src = np.linspace(0, 1, len(f), endpoint=False)
        dst = np.linspace(0, 1, n - m, endpoint=False)
        path = np.stack([np.interp(dst, src, f[:, axis]) for axis in range(2)], axis=1)
        path = path / 8191 * 32767 * LEVEL * scale
        if marker:
            # The picture's y stays within +-0.75 * scale of full scale (4:3),
            # so the marker at full scale is above anything else; x stays at
            # the highest point so the marker is a short vertical hop.
            hop = np.tile([path[h, 0], 32767 * LEVEL], (m, 1))
            path = np.concatenate([path[:h], hop, path[h:]])
        samples[i] = path
    write_wav(out, samples)
    print(f"wrote {out}: {len(frames) * n / RATE:.1f} s, {n} samples per frame")


def trace(path, k):
    """Resample a path to k evenly spaced samples, from its first point on."""
    src = np.linspace(0, 1, len(path), endpoint=False)
    dst = np.linspace(0, 1, k, endpoint=False)
    return np.stack([np.interp(dst, src, path[:, axis]) for axis in range(2)], axis=1)


def build_windowed(frames, out, fps, window_ms, trigger, scale):
    """Draw each frame only within the scope's capture window around its marker.

    The scope captures window_ms around each marker and needs the rest of the
    frame period to process and re-arm, so it can trigger on every frame. In
    that idle time, which is never captured, the beam glides to where the next
    frame begins, so no jump between frames is ever drawn. Frames must start at
    their highest point (extract.py --start-at-top).

      trigger "left":   marker, then the path once from its top (trigger point
                        at the left edge of the screen)
      trigger "center": the path back from its end to its top, marker, then
                        forward again (trigger point at the centre)
    """
    n = round(RATE / fps)  # samples per frame period
    w = round(RATE * window_ms / 1000)  # samples per capture window
    top = 32767 * LEVEL  # marker level, above the picture's +-0.75 * scale
    pieces, prev = [], None
    for f in frames:
        f = f.astype(np.float32) / 8191 * 32767 * LEVEL * scale
        if trigger == "left":
            path = trace(f, w - MARKER)
            body = np.concatenate([np.tile([path[0, 0], top], (MARKER, 1)), path])
            start = path[0]  # the marker rises from here
        else:
            half = (w - MARKER) // 2
            back, fwd = trace(f[::-1], half), trace(f, w - MARKER - half)
            body = np.concatenate([back, np.tile([fwd[0, 0], top], (MARKER, 1)), fwd])
            start = back[0]
        prev = start if prev is None else prev
        ease = (1 - np.cos(np.linspace(0, np.pi, n - w, endpoint=False)))[:, None] / 2
        pieces += [prev + (start - prev) * ease, body]
        prev = body[-1]
    write_wav(out, np.concatenate(pieces).astype(np.int16))
    print(f"wrote {out}: {len(frames) * n / RATE:.1f} s, {w} of {n} samples per frame drawn")


def write_wav(out, samples):
    with wave.open(out, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(samples.tobytes())


def load_wav(path):
    with wave.open(path) as w:
        data = np.frombuffer(w.readframes(w.getnframes()), np.int16).reshape(-1, 2)
    return data.astype(np.float32) / 32768


def load_soundtrack(video):
    import av  # only needed here

    resampler = av.AudioResampler(format="flt", layout="stereo", rate=RATE)
    chunks = []
    with av.open(video) as f:
        for frame in f.decode(audio=0):
            chunks += [out.to_ndarray().reshape(-1, 2) for out in resampler.resample(frame)]
    chunks += [out.to_ndarray().reshape(-1, 2) for out in resampler.resample(None)]
    return np.clip(np.concatenate(chunks), -1, 1)  # decoded peaks slightly exceed full scale


def find_output(name):
    """The WASAPI output device whose name contains `name`; WASAPI keeps the
    48 kHz stream untouched instead of resampling it like the older APIs."""
    for i, d in enumerate(sd.query_devices()):
        if (d["max_output_channels"] >= 2 and name.lower() in d["name"].lower()
                and sd.query_hostapis(d["hostapi"])["name"] == "Windows WASAPI"):
            return i
    raise SystemExit(f"no WASAPI output device with {name!r} in its name")


class Track:
    """Plays a (samples, 2) float32 array on one output device."""

    def __init__(self, data, device):
        self.data, self.pos = data, 0
        self.done = threading.Event()
        self.stream = sd.OutputStream(device=device, samplerate=RATE, channels=2, dtype="float32",
                                      callback=self.fill, finished_callback=self.done.set)

    def fill(self, out, frames, time, status):
        chunk = self.data[self.pos:self.pos + frames]
        out[:len(chunk)] = chunk
        out[len(chunk):] = 0
        self.pos += frames
        if len(chunk) < frames:
            raise sd.CallbackStop


def play_both(wav, video, delay_ms, xy_device, sound_device):
    xy, song = load_wav(wav), load_soundtrack(video)
    pad = np.zeros((int(abs(delay_ms) * RATE / 1000), 2), np.float32)
    if delay_ms > 0:  # the soundtrack starts later
        song = np.concatenate([pad, song])
    elif delay_ms < 0:
        xy = np.concatenate([pad, xy])
    tracks = [Track(xy, find_output(xy_device)), Track(song, find_output(sound_device))]
    for t in tracks:
        t.stream.start()
    try:
        # Wait in short steps: on Windows an untimed wait blocks Ctrl+C.
        while not all(t.done.wait(0.1) for t in tracks):
            pass
    except KeyboardInterrupt:
        pass
    finally:
        for t in tracks:
            t.stream.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["build", "play"])
    ap.add_argument("--frames", default="frames.npy")
    ap.add_argument("--wav", help="default: badapple_xy.wav, or badapple_xy_trig.wav with --marker")
    ap.add_argument("--marker", action="store_true", help="start each frame with a trigger marker")
    ap.add_argument("--scale", type=float,
                    help="picture size as a fraction of full scale; default 0.8 with --marker "
                         "(a wider gap below the marker for stable triggering), else 1")
    ap.add_argument("--window", type=float,
                    help="with --marker: draw each frame only in this many ms around its marker "
                         "(the scope's capture window), leaving it time to re-arm every frame")
    ap.add_argument("--trigger", choices=["left", "center"], default="center",
                    help="with --window: where the scope's trigger point is on screen")
    ap.add_argument("--fps", type=float, default=play.FPS, help="frame rate of --frames, with --window")
    ap.add_argument("--vdiv", type=float, default=0.1, help="scope volts per division (with --setup-scope)")
    ap.add_argument("--setup-scope", action="store_true",
                    help="set the scope to XY over Ethernet first (overwrites trigger settings)")
    ap.add_argument("--video", default="badapple.mp4", help="where the soundtrack comes from")
    ap.add_argument("--delay", type=float, default=0, help="ms to delay the soundtrack (negative: the picture)")
    ap.add_argument("--xy-device", default="Headphone (RealTek(R) Audio)", help="output device for the WAV")
    ap.add_argument("--sound-device", default="Headphones", help="output device for the soundtrack")
    args = ap.parse_args()
    args.wav = args.wav or ("badapple_xy_trig.wav" if args.marker else "badapple_xy.wav")
    args.scale = args.scale or (0.8 if args.marker else 1.0)

    if args.command == "build" and args.window:
        build_windowed(np.load(args.frames), args.wav, args.fps, args.window, args.trigger, args.scale)
    elif args.command == "build":
        build(np.load(args.frames), args.wav, args.marker, args.scale)
    else:
        if args.setup_scope:
            scope = pyvisa.ResourceManager().open_resource(play.SCOPE)
            scope.timeout = 10000
            play.setup_scope(scope, args.vdiv)
        play_both(args.wav, args.video, args.delay, args.xy_device, args.sound_device)


if __name__ == "__main__":
    main()
