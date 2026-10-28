"""Play frames.npy on the SDS2104X HD in XY mode, driven by the AFG31252.

AFG channel 1 drives X (scope input 1), channel 2 drives Y (scope input 2).

The AFG's edit memory holds only 131072 points and rewriting it freezes the
output, so the video is cut into 3.2-second chunks, each saved once as a pair
of .tfwx files on the AFG's internal memory (`prepare`). During playback both
channels run in Basic-mode arbitrary (EFILe), one pass per chunk, and are
switched to the next chunk's files at each chunk boundary, then phase-aligned
(`play`); a switch takes about 0.2 s, during which the scope is stopped so it
holds the last clean frame instead of showing the distortion.
(Advanced mode can't be used: without the sequence license it runs a single
element, and changing that element's waveform doesn't change the output.)
Run `prepare` once; its files stay on the AFG for later `play` runs.
"""

import argparse
import time

import numpy as np
import pyvisa

AFG = "USB0::0x0699::0x035E::B011106::INSTR"
SCOPE = "TCPIP0::169.254.188.101::inst0::INSTR"
DIR = "M:/ba"
VIDEO_FPS = 30
# Played at 20 fps so a frame lasts 50 ms, exactly one scope capture at
# 5 ms/div; at 30 fps the capture spans two frames and shows both outlines.
FPS = 20
# Each switch freezes each channel for ~0.1 s while its file loads, so chunks are
# as long as the 131072-point edit memory allows: 64 frames * 1 trace * 2048 points.
CHUNK = 64  # frames per chunk: 3.2 seconds
REPEAT = 1  # times each frame is traced


def connect():
    rm = pyvisa.ResourceManager()
    afg = rm.open_resource(AFG)
    afg.timeout = 30000
    afg.encoding = "latin-1"
    afg.write_termination = "\n"  # the AFG misparses some arguments followed by \r
    afg.clear()
    scope = rm.open_resource(SCOPE)
    scope.timeout = 10000
    return afg, scope


def check(afg, what):
    errors = []
    while not (e := afg.query("SYST:ERR?").strip()).startswith("0"):
        errors.append(e)
    if errors:
        raise RuntimeError(f"{what}: {errors}")


def name(axis, k):
    return f"{DIR}/{axis}{k:03d}.tfwx"


def chunks(frames):
    n = (len(frames) + CHUNK - 1) // CHUNK
    for k in range(n):
        f = np.asarray(frames[k * CHUNK:(k + 1) * CHUNK])
        if len(f) < CHUNK:  # pad the last chunk with its final frame
            f = np.concatenate([f, np.repeat(f[-1:], CHUNK - len(f), axis=0)])
        f = np.repeat(f[:, None], REPEAT, axis=1).reshape(-1, 2)
        yield k, (f.astype(np.int32) + 8192).astype(np.uint16)  # AFG codes are 0..16383


def prepare(afg, frames, first):
    afg.write(f'MMEM:MDIR "{DIR}"')
    afg.query("*OPC?")
    afg.query("SYST:ERR?")  # ignore "already exists"
    t0 = time.perf_counter()
    for k, codes in chunks(frames):
        if k < first:
            continue
        for i, axis in enumerate("xy"):
            afg.write_binary_values("DATA:DATA EMEM1,", codes[:, i], datatype="H", is_big_endian=True)
            afg.write(f'MMEM:STOR:TRAC EMEM1,"{name(axis, k)}"')
            afg.query("*OPC?")
        check(afg, f"chunk {k}")
        print(f"chunk {k} saved ({time.perf_counter() - t0:.0f} s)")


def show(afg, k):
    afg.write(f'SOUR1:FUNC:EFIL "{name("x", k)}";:SOUR2:FUNC:EFIL "{name("y", k)}";:SOUR1:PHAS:INIT')
    afg.query("*OPC?")


def setup_scope(scope, vdiv):
    for c in (":TRIG:RUN", "C1:TRA ON", "C2:TRA ON", f"C1:VDIV {vdiv}", f"C2:VDIV {vdiv}",
              "C1:OFST 0", "C2:OFST 0", f":TIM:SCAL {1 / (FPS * REPEAT) / 10}", ":ACQ:MODE XY"):
        scope.write(c)


def play(afg, scope, n_chunks, first, vdiv):
    afg.write("*CLS")
    afg.write("SEQC:STOP")
    afg.write("SEQC:STAT OFF")  # Basic mode
    for ch in (1, 2):
        afg.write(f"OUTP{ch}:IMP INF")
        afg.write(f"SOUR{ch}:FUNC EFIL")
        afg.write(f"SOUR{ch}:FREQ {FPS / CHUNK}")  # one pass of the file per chunk
        afg.write(f"SOUR{ch}:VOLT:AMPL {8 * vdiv}")  # x = +-1 spans +-4 divisions
        afg.write(f"SOUR{ch}:VOLT:OFFS 0")
    show(afg, first)
    for ch in (1, 2):
        afg.write(f"OUTP{ch} ON")
    afg.query("*OPC?")
    check(afg, "start")
    setup_scope(scope, vdiv)

    t0 = time.perf_counter()
    for k in range(first + 1, n_chunks):
        wait = t0 + (k - first) * CHUNK / FPS - time.perf_counter()
        if wait > 0:
            time.sleep(wait)
        # Loading a file freezes that channel for ~0.1 s, distorting the
        # picture; hold the scope's last clean frame on screen meanwhile.
        scope.write(":TRIG:STOP")
        show(afg, k)
        scope.write(":TRIG:RUN")
        if k % 10 == 0:
            print(f"chunk {k}/{n_chunks}")
    time.sleep(1)
    check(afg, "playback")
    print("done")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["prepare", "play"])
    ap.add_argument("--frames", default="frames.npy")
    ap.add_argument("--start", type=int, default=0, help=f"first chunk ({CHUNK / FPS:.1f} s each) to prepare or play")
    ap.add_argument("--vdiv", type=float, default=0.2, help="scope volts per division")
    args = ap.parse_args()

    frames = np.load(args.frames, mmap_mode="r")
    frames = frames[np.arange(0, len(frames), VIDEO_FPS / FPS).astype(int)]
    afg, scope = connect()
    if args.command == "prepare":
        prepare(afg, frames, args.start)
    else:
        play(afg, scope, (len(frames) + CHUNK - 1) // CHUNK, args.start, args.vdiv)


if __name__ == "__main__":
    main()
