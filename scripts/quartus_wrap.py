#!/usr/bin/env python3
"""Quartus wrapper for a kernel whose ROMs come from .mem files: Quartus Lite does not read files during VHDL
elaboration, so the .mem contents become a package of integer_vector constants passed to the *_INIT generics.
  python scripts/quartus_wrap.py <kernel> <vector dir> <out dir>   -> <out>/qrom.vhd, <out>/qtop.vhd (entity qtop)"""
import os
import sys

k, V, O = sys.argv[1:4]
FILES = {"weights.mem": ("W", 8), "bias.mem": ("B", 32), "mult.mem": ("M", 32), "shift.mem": ("S", 32),
         "lut.mem": ("LUT", 8)}
params = [l.strip().split("=", 1) for l in open(os.path.join(V, "params.txt")) if "=" in l]
consts, inits = [], []
for fn, (g, bits) in FILES.items():
    p = os.path.join(V, fn)
    if not os.path.exists(p):
        continue
    vals = []
    for l in open(p):
        v = int(l.strip(), 16)
        vals.append(v - (1 << bits) if v >= 1 << (bits - 1) else v)
    body = ", ".join(map(str, vals)) if len(vals) > 1 else f"0 => {vals[0]}"
    consts.append(f"    constant C_{g} : integer_vector := ({body});")
    inits.append(f"{g}_INIT => C_{g}")
open(os.path.join(O, "qrom.vhd"), "w").write("package qrom is\n" + "\n".join(consts) + "\nend package;\n")
gm = ", ".join([f"{a} => {b}" for a, b in params] + inits)
sgn = k == "dense"  # tfb_dense has signed data ports
ind, outd = ("signed(in_data)", "od") if sgn else ("in_data", "out_data")
open(os.path.join(O, "qtop.vhd"), "w").write(f"""library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use work.qrom.all;
entity qtop is
    port (clk, rst : in std_logic; in_valid : in std_logic; in_ready : out std_logic;
          in_data : in std_logic_vector(7 downto 0); out_valid : out std_logic; out_ready : in std_logic;
          out_data : out std_logic_vector(7 downto 0));
end entity;
architecture rtl of qtop is
    signal od : signed(7 downto 0);
begin
    {"out_data <= std_logic_vector(od);" if sgn else ""}
    u : entity work.tfb_{k} generic map ({gm})
        port map (clk => clk, rst => rst, in_valid => in_valid, in_ready => in_ready, in_data => {ind},
                  out_valid => out_valid, out_ready => out_ready, out_data => {outd});
end architecture;
""")
