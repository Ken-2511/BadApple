"""Convert a video into per-frame XY outline paths for an oscilloscope.

Each frame is thresholded, its shape outlines are traced, the outlines are
chained in nearest-neighbour order, and the result is resampled to a fixed
number of points. Only the frames played at --fps (default play.FPS) are kept. Output:
frames.npy with shape (frames, points, 2), int16, x and y scaled to the full
14-bit AFG range around zero (+-8191).
"""

import argparse

import cv2
import numpy as np

from play import FPS

CROP_X = (240, 1680)  # the 4:3 picture inside the 1920x1080 pillarboxed video
WORK_W, WORK_H = 480, 360  # processing resolution
EDGE = 3  # drop outline points this close to the picture edge
MIN_CONTOUR_LEN = 12  # drop specks shorter than this many pixels of outline


def frame_contours(gray):
    small = cv2.resize(gray[:, CROP_X[0]:CROP_X[1]], (WORK_W, WORK_H), interpolation=cv2.INTER_AREA)
    _, bw = cv2.threshold(small, 128, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(bw, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    out = []
    for c in contours:
        c = c[:, 0, :].astype(np.float32)
        # Drop the parts of outlines that run along the picture edge, splitting
        # the outline where they were so no line is drawn across the gap.
        keep = ((c[:, 0] >= EDGE) & (c[:, 0] < WORK_W - EDGE)
                & (c[:, 1] >= EDGE) & (c[:, 1] < WORK_H - EDGE))
        if keep.all():
            if len(c) >= MIN_CONTOUR_LEN:
                out.append((c, True))
            continue
        # Rotate so the outline starts right after a dropped point; then every
        # kept run is a contiguous open piece, even one that wraps around.
        c, keep = np.roll(c, -int(np.argmin(keep)), axis=0), np.roll(keep, -int(np.argmin(keep)))
        idx = np.nonzero(keep)[0]
        for run in np.split(idx, np.nonzero(np.diff(idx) > 1)[0] + 1):
            if len(run) >= MIN_CONTOUR_LEN:
                out.append((c[run], False))
    return out


def take_nearest(remaining, point):
    """Remove the piece with an entry point nearest `point` and return it oriented
    to start there: closed loops may start at any of their points (and come back
    with their first point repeated), open pieces at either end."""
    best_i, best_j, best_d = 0, 0, np.inf
    for i, (c, closed) in enumerate(remaining):
        if closed:
            d = np.sum((c - point) ** 2, axis=1)
            j = int(np.argmin(d))
        else:
            d = np.sum((c[[0, -1]] - point) ** 2, axis=1)
            j = int(np.argmin(d)) * -1  # 0 = keep direction, -1 = reverse
        if d.min() < best_d:
            best_i, best_j, best_d = i, j, d.min()
    c, closed = remaining.pop(best_i)
    if closed:
        c = np.roll(c, -best_j, axis=0)
        return np.vstack([c, c[:1]])
    return c[::-1] if best_j == -1 else c


def chain(pieces, start=None):
    """Order outline pieces, and pick where each starts, to keep jumps short.

    The path begins at the entry point nearest `start` (the previous frame's
    end, so the jump between frames is short), or at the longest outline when
    there is no previous frame. Returns a list of open paths.
    """
    if not pieces:
        return []
    remaining = list(pieces)
    if start is None:
        c, closed = remaining.pop(int(np.argmax([len(c) for c, _ in remaining])))
        path = [np.vstack([c, c[:1]]) if closed else c]
    else:
        path = [take_nearest(remaining, start)]
    while remaining:
        path.append(take_nearest(remaining, path[-1][-1]))
    return path


def resample(path, n):
    """Spread n points along the chained outlines by arc length.

    Jumps between outlines get zero length so no points are spent on them;
    the beam simply leaps from one outline to the next.
    """
    if not path:
        return np.zeros((n, 2), np.float32)
    pts = np.concatenate(path)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    starts = np.cumsum([0] + [len(c) for c in path[:-1]])
    seg[starts[1:] - 1] = 0  # jump segments
    s = np.concatenate([[0], np.cumsum(seg)])
    if s[-1] == 0:
        return np.repeat(pts[:1], n, axis=0)
    t = np.linspace(0, s[-1], n, endpoint=False)
    return np.stack([np.interp(t, s, pts[:, 0]), np.interp(t, s, pts[:, 1])], axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video", nargs="?", default="badapple.mp4")
    ap.add_argument("-o", "--out", default="frames.npy")
    ap.add_argument("-n", "--points", type=int, default=2048)
    ap.add_argument("--fps", type=float, default=FPS, help="frames per second to keep (default: play.FPS)")
    ap.add_argument("--start-at-top", action="store_true",
                    help="start each frame at its highest point (short hop for audio.py --marker) "
                         "instead of where the previous frame ended")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    # Keep only the frames that are played, so each frame can start where the
    # previously played one ended.
    played = set(np.arange(0, total, cap.get(cv2.CAP_PROP_FPS) / args.fps).astype(int).tolist())
    scale = 2 / WORK_W  # x spans [-1, 1]; y keeps the aspect ratio
    frames = []
    end = None
    for index in range(total):
        ok, img = cap.read()
        if not ok:
            break
        if index not in played:
            continue
        pieces = frame_contours(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        if args.start_at_top and pieces:
            # Trace open pieces out and back so, like closed loops, they can
            # start at any point, including the frame's highest one.
            pieces = [(c if closed else np.concatenate([c, c[-2:0:-1]]), True) for c, closed in pieces]
            points = np.concatenate([c for c, _ in pieces])
            end = points[np.argmin(points[:, 1])]  # image y points down
        path = chain(pieces, end)
        if path:
            end = path[-1][-1]
        xy = resample(path, args.points)
        x = xy[:, 0] * scale - 1
        y = (WORK_H / 2 - xy[:, 1]) * scale  # image y points down
        frames.append(np.stack([x, y], axis=1))
        if len(frames) % 500 == 0:
            print(f"{index}/{total}")
    data = np.clip(np.array(frames) * 8191, -8191, 8191).astype(np.int16)
    np.save(args.out, data)
    print(f"saved {data.shape} to {args.out}")


if __name__ == "__main__":
    main()
