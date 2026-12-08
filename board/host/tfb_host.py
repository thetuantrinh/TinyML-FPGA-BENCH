#!/usr/bin/env python3
"""Run a compiled design on the board through the UART harness of board/make_board.py and compare with TFLM.

  pip install pyserial numpy
  python board/host/tfb_host.py --design build/mlperf/kws_lb --port /dev/ttyUSB0 [--baud 115200] [--log run.csv]

For every test input in <design>/vectors/in.txt it sends 0xA5 + N_IN bytes, reads 0x5A + N_OUT bytes + latency
(uint32 LE, clock cycles) + XOR checksum, and compares the outputs with <design>/vectors/expected.txt (the TFLite
Micro outputs). Extra inputs: --npy file.npy with int8 inputs (N, ...) and optional --expected-npy.
"""
import argparse
import csv
import re
import sys
import time

import numpy as np


def shape(rep, what):
    return int(np.prod([int(v) for v in re.findall(r"\d+", re.search(what + r": \(([0-9, ]*)\)", rep)[1])]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", required=True)
    ap.add_argument("--port", required=True)
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--clk-mhz", type=float, default=50.0)
    ap.add_argument("--npy", help="int8 inputs (N, ...) instead of vectors/in.txt")
    ap.add_argument("--expected-npy", help="int8 expected outputs (N, N_OUT) for --npy")
    ap.add_argument("--log", help="CSV with one row per inference")
    a = ap.parse_args()
    import serial  # pyserial

    with open(f"{a.design}/report.md", encoding="utf-8") as f:
        rep = f.read()
    n_in, n_out = shape(rep, "Input"), shape(rep, "Output")
    if a.npy:
        X = np.load(a.npy).reshape(-1, n_in).astype(np.int8)
        E = np.load(a.expected_npy).reshape(-1, n_out).astype(np.int8) if a.expected_npy else None
    else:
        X = np.loadtxt(f"{a.design}/vectors/in.txt", dtype=np.int64).reshape(-1, n_in).astype(np.int8)
        E = np.loadtxt(f"{a.design}/vectors/expected.txt", dtype=np.int64).reshape(-1, n_out).astype(np.int8)
    ser = serial.Serial(a.port, a.baud, timeout=5)
    ser.reset_input_buffer()
    rows, bad = [], 0
    for k, x in enumerate(X):
        t0 = time.time()
        ser.write(bytes([0xA5]) + x.tobytes())
        r = ser.read(n_out + 6)
        if len(r) != n_out + 6 or r[0] != 0x5A:
            print(f"input {k}: no or short reply ({len(r)} bytes)"); bad += 1; continue
        chk = 0
        for b in r[:-1]:
            chk ^= b
        y = np.frombuffer(r[1:1 + n_out], np.int8)
        cyc = int.from_bytes(r[1 + n_out:5 + n_out], "little")
        match = None if E is None else bool(np.array_equal(y, E[k]))
        ok = chk == r[-1] and match is not False
        bad += not ok
        rows.append(dict(input=k, match=match, checksum_ok=chk == r[-1], cycles=cyc,
                         latency_us=cyc / a.clk_mhz, argmax=int(np.argmax(y)), host_s=time.time() - t0))
        print(f"input {k}: {'MATCH' if match else ('n/a' if match is None else 'DIFFER')}, "
              f"{cyc} cycles = {cyc / a.clk_mhz / 1000:.3f} ms, class {int(np.argmax(y))}")
    if a.log and rows:
        with open(a.log, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)
    print(f"{len(rows) - bad}/{len(X)} inputs bit-exact with the reference" if E is not None else f"{len(rows)} runs")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
