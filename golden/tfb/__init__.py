"""TinyML-FPGA-BENCH integer golden models. Every RTL kernel must match these bit for bit."""
from .quant import requant, rshift_round, clamp
from .dense import dense
from .spiking import delta_encoder, lif_layer
from .learning import EmaPrototypeClassifier
