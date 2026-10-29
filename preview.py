"""Simulate the scope's XY picture of frames.npy in a window, no instruments needed.

Each frame is drawn the way the scope shows one 50 ms capture: the beam path
as connected segments, with long segments (the jumps between outlines) dimmer
because the scope only lands a few samples on them.

  uv run python preview.py [--start SECONDS] [--jumps]
  Space pauses, Left/Right seek 5 s, J toggles jump highlighting, Esc quits.
"""

import argparse
import os

import numpy as np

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default="frames.npy")
    ap.add_argument("--start", type=float, default=0, help="seconds into the video")
    ap.add_argument("--save", help="render the frame at --start to this PNG and exit")
    ap.add_argument("--jumps", action="store_true", help="highlight jumps between outlines")
    args = ap.parse_args()

    if args.save:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
    import pygame  # after SDL_VIDEODRIVER is set

    frames = np.load(args.frames, mmap_mode="r")
    i = min(int(args.start * play.FPS), len(frames) - 1)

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
                    i = max(i - 5 * play.FPS, 0)
                elif event.key == pygame.K_RIGHT:
                    i = min(i + 5 * play.FPS, len(frames) - 1)
        draw(pygame, screen, frames[i], jumps)
        pygame.display.set_caption(f"Bad Apple!! scope preview  {i / play.FPS:6.1f} s" + ("  (paused)" if paused else ""))
        pygame.display.flip()
        if not paused:
            i += 1
        clock.tick(play.FPS)


if __name__ == "__main__":
    main()
