"""Simulate the scope's XY picture of frames.npy in a window, no instruments needed.

Each frame is drawn the way the scope shows one 50 ms capture: the beam path
as connected segments, with long segments (the jumps between outlines) dimmer
because the scope only lands a few samples on them.

  uv run python preview.py [--wav FILE [--fps N] [--window MS --trigger left|center]]
                           [--start SECONDS] [--jumps]
  Space pauses, Left/Right seek 5 s, J toggles jump highlighting, Esc quits.
"""

import argparse
import os
import wave

import numpy as np

import audio
import play

DIV = 90  # pixels per division
MARGIN = 20
SIZE = 8 * DIV + 2 * MARGIN
TRACE = np.array([110, 110, 255])  # the scope's trace colour
GLOW_PX = 3  # segments shorter than this are drawn at full brightness
JUMP = np.array([255, 150, 0])  # highlight colour for jumps
JUMP_PX = 8  # segments longer than this count as jumps between outlines


def to_screen(frame):
    xy = frame.astype(np.float32) / 8191 * 4 * DIV  # x = +-1 spans +-4 divisions, as in play.py
    return np.stack([SIZE / 2 + xy[:, 0], SIZE / 2 - xy[:, 1]], axis=1)


def draw(pygame, screen, frame, jumps):
    screen.fill((0, 0, 0))
    grid = (45, 45, 45)
    for i in range(9):
        p = MARGIN + i * DIV
        pygame.draw.line(screen, grid, (p, MARGIN), (p, SIZE - MARGIN))
        pygame.draw.line(screen, grid, (MARGIN, p), (SIZE - MARGIN, p))
    pts = to_screen(frame)
    lengths = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    brightness = np.clip(GLOW_PX / np.maximum(lengths, 1e-6), 0.08, 1)
    for a, b, k, length in zip(pts[:-1], pts[1:], brightness, lengths):
        if jumps and length > JUMP_PX:
            pygame.draw.line(screen, JUMP.tolist(), a.tolist(), b.tolist(), 2)
        else:
            pygame.draw.aaline(screen, (TRACE * k).astype(int), a, b)


def load_wav(path, fps, window_ms, trigger):
    """Split a WAV from audio.py into frames, scaled like frames.npy.

    With window_ms, mimic the triggered scope: find each marker (Y rising past
    80 % of full scale) and keep only the capture window around it.
    """
    with wave.open(path) as w:
        rate = w.getframerate()
        data = np.frombuffer(w.readframes(w.getnframes()), np.int16).reshape(-1, 2)
    data = (data.astype(np.float32) / (32767 * audio.LEVEL) * 8191).astype(np.int16)
    if not window_ms:
        n = round(rate / fps)  # samples per frame
        return data[:len(data) // n * n].reshape(-1, n, 2)
    y, level, w = data[:, 1], 0.8 * 8191, round(rate * window_ms / 1000)
    edges = np.nonzero((y[1:] > level) & (y[:-1] <= level))[0] + 1
    first = 0 if trigger == "left" else w // 2  # samples captured before the trigger
    return [data[max(k - first, 0):k - first + w] for k in edges]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default="frames.npy")
    ap.add_argument("--wav", help="preview this WAV from audio.py instead of --frames")
    ap.add_argument("--start", type=float, default=0, help="seconds into the video")
    ap.add_argument("--save", help="render the frame at --start to this PNG and exit")
    ap.add_argument("--jumps", action="store_true", help="highlight jumps between outlines")
    ap.add_argument("--fps", type=float, default=play.FPS, help="frame rate of the source")
    ap.add_argument("--window", type=float, help="with --wav: show only this many ms around each marker")
    ap.add_argument("--trigger", choices=["left", "center"], default="center",
                    help="with --window: where the trigger point is in the window")
    args = ap.parse_args()

    if args.save:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
    import pygame  # after SDL_VIDEODRIVER is set

    if args.wav:
        frames = load_wav(args.wav, args.fps, args.window, args.trigger)
    else:
        frames = np.load(args.frames, mmap_mode="r")
    fps = args.fps
    source = os.path.basename(args.wav or args.frames)
    i = min(int(args.start * fps), len(frames) - 1)

    pygame.init()
    screen = pygame.display.set_mode((SIZE, SIZE))
    if args.save:
        draw(pygame, screen, frames[i], args.jumps)
        pygame.image.save(screen, args.save)
        return

    clock = pygame.time.Clock()
    paused = False
    jumps = args.jumps
    while i < len(frames):
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                return
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_j:
                    jumps = not jumps
                elif event.key == pygame.K_LEFT:
                    i = max(i - int(5 * fps), 0)
                elif event.key == pygame.K_RIGHT:
                    i = min(i + int(5 * fps), len(frames) - 1)
        draw(pygame, screen, frames[i], jumps)
        pygame.display.set_caption(f"{source}  {i / fps:6.1f} s" + ("  (paused)" if paused else ""))
        pygame.display.flip()
        if not paused:
            i += 1
        clock.tick(fps)


if __name__ == "__main__":
    main()
