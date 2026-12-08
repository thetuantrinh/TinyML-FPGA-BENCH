"""Structural parity checks across VHDL-2008 RTL, Verilog-2005 RTL, testbenches, vector generators, and registry."""
from __future__ import annotations

import glob
import importlib
import json
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class TestRtlAndVerificationParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.registry = json.loads((ROOT / "benchmarks" / "registry.json").read_text(encoding="utf-8"))
        cls.kernel_names = sorted(k["name"] for k in cls.registry["kernels"])

    def test_every_kernel_has_dual_hdl_and_testbenches(self) -> None:
        for name in self.kernel_names:
            with self.subTest(kernel=name):
                vhd = ROOT / "rtl" / "vhdl" / f"tfb_{name}.vhd"
                ver = ROOT / "rtl" / "verilog" / f"tfb_{name}.v"
                tb_vhd = ROOT / "tb" / "vhdl" / f"tb_{name}.vhd"
                tb_ver = ROOT / "tb" / "verilog" / f"tb_{name}.v"
                self.assertTrue(vhd.is_file(), f"Missing VHDL RTL: {vhd}")
                self.assertTrue(ver.is_file(), f"Missing Verilog RTL: {ver}")
                self.assertTrue(tb_vhd.is_file(), f"Missing VHDL TB: {tb_vhd}")
                self.assertTrue(tb_ver.is_file(), f"Missing Verilog TB: {tb_ver}")

                self.assertRegex(
                    vhd.read_text(encoding="utf-8"),
                    rf"\bentity\s+tfb_{re.escape(name)}\s+is\b",
                    f"VHDL entity mismatch in {vhd}",
                )
                self.assertRegex(
                    ver.read_text(encoding="utf-8"),
                    rf"\bmodule\s+tfb_{re.escape(name)}\b",
                    f"Verilog module mismatch in {ver}",
                )

    def test_no_unregistered_rtl_kernels(self) -> None:
        vhd_kernels = sorted(
            p.stem[len("tfb_"):]
            for p in (ROOT / "rtl" / "vhdl").glob("tfb_*.vhd")
            if p.name != "tfb_pkg.vhd"
        )
        ver_kernels = sorted(
            p.stem[len("tfb_"):]
            for p in (ROOT / "rtl" / "verilog").glob("tfb_*.v")
        )
        self.assertEqual(vhd_kernels, self.kernel_names)
        self.assertEqual(ver_kernels, self.kernel_names)

    def test_every_kernel_has_vector_generator(self) -> None:
        for p in (ROOT / "golden", ROOT / "scripts"):
            if str(p) not in sys.path:
                sys.path.insert(0, str(p))
        import vec_cmsis  # noqa: E402

        for f in sorted(glob.glob(str(ROOT / "scripts" / "vec_*.py"))):
            importlib.import_module(Path(f).stem)

        base_kernels = {"requant", "dense", "delta_encoder", "lif_layer", "ncm"}
        registered = base_kernels | set(vec_cmsis.GEN.keys())
        self.assertEqual(sorted(registered), self.kernel_names)


if __name__ == "__main__":
    unittest.main()
