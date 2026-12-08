.PHONY: help vectors test sim sim-nostall synth validate leaderboard cmsis-ref cmsis-xcheck clean

PYTHON ?= python3

help:
	@echo "TinyML-FPGA-BENCH targets:"
	@echo "  make vectors      Generate deterministic golden test vectors for all 21 kernels"
	@echo "  make test         Run Python unit, parity, and benchmark schema tests"
	@echo "  make sim          Simulate all kernels (VHDL + Verilog if available) with stalls"
	@echo "  make sim-nostall  Simulate all kernels without handshake stalls"
	@echo "  make synth        Check VHDL synthesizability (ghdl --synth) for all 21 kernels"
	@echo "  make validate     Validate all benchmark submissions in results/submissions/"
	@echo "  make leaderboard  Regenerate results/LEADERBOARD.md and results/leaderboard.csv"
	@echo "  make cmsis-xcheck Build CMSIS-NN C reference and cross-check golden models"
	@echo "  make clean        Remove build/ and generated vectors/"

vectors:
	$(PYTHON) -m benchmarks vectors

test:
	$(PYTHON) -m unittest discover -s tests -v

sim: vectors
	$(PYTHON) -m benchmarks sim --stall 1

sim-nostall: vectors
	$(PYTHON) -m benchmarks sim --stall 0

synth: vectors
	$(PYTHON) -m benchmarks synth

validate:
	$(PYTHON) -m benchmarks validate

leaderboard:
	$(PYTHON) -m benchmarks leaderboard

cmsis-ref:
	bash scripts/build_cmsisnn_ref.sh

cmsis-xcheck: cmsis-ref
	$(PYTHON) scripts/xcheck_cmsis.py

clean:
	rm -rf build vectors
