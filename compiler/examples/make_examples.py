"""Small test models for the tfbc compiler (random weights; the point is graph coverage, not accuracy).

    python make_examples.py OUTDIR    -> cnn.keras, cnn.h5, resnet.keras, branches.keras, mlp.h5 (+ calibration .npy)
"""
import os
import sys

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers as L

out = sys.argv[1] if len(sys.argv) > 1 else "."
os.makedirs(out, exist_ok=True)
keras.utils.set_random_seed(0)


def save(m, name, shape, exts=(".keras",)):
    for e in exts:
        m.save(os.path.join(out, name + e))
    np.save(os.path.join(out, name + "_calib.npy"), np.random.default_rng(1).normal(0, 1, (64,) + shape).astype(np.float32))
    print(name, m.count_params(), "params")


# 1. plain CNN: conv (ReLU), depthwise, max/avg pool, flatten, dense, softmax
x = keras.Input((16, 16, 1))
y = L.Conv2D(8, 3, padding="same", activation="relu")(x)
y = L.MaxPooling2D(2)(y)
y = L.DepthwiseConv2D(3, padding="same", activation="relu6")(y)
y = L.Conv2D(12, 1, strides=2)(y)
y = L.AveragePooling2D(2)(y)
y = L.Flatten()(y)
y = L.Dense(10)(y)
y = L.Softmax()(y)
save(keras.Model(x, y), "cnn", (16, 16, 1), (".keras", ".h5"))

# 2. residual block: fork + add (join zip), global average pool
x = keras.Input((8, 8, 4))
h = L.Conv2D(4, 3, padding="same", activation="relu")(x)
h = L.Conv2D(4, 3, padding="same")(h)
y = L.Add()([x, h])
y = L.ReLU()(y)
y = L.GlobalAveragePooling2D()(y)
y = L.Dense(5)(y)
save(keras.Model(x, y), "resnet", (8, 8, 4))

# 3. branches: concatenation, tanh / sigmoid (LUT), multiply, transpose-conv, padding
x = keras.Input((6, 6, 3))
a = L.Conv2D(4, 3, padding="same", activation="tanh")(x)
b = L.Conv2D(4, 1, activation="sigmoid")(x)
y = L.Concatenate()([a, b])
c = L.Conv2D(8, 1)(y)
y = L.Multiply()([y, c])
y = L.Conv2DTranspose(4, 3, strides=2, padding="same")(y)
y = L.ZeroPadding2D(1)(y)
y = L.Conv2D(2, 3, activation="elu")(y)
save(keras.Model(x, y), "branches", (6, 6, 3))

# 4. MLP with hard-swish / leaky ReLU
x = keras.Input((20,))
y = L.Dense(32)(x)
y = L.LeakyReLU(0.1)(y)
y = L.Dense(16, activation="hard_swish")(y)
y = L.Dense(4, activation="softmax")(y)
save(keras.Model(x, y), "mlp", (20,), (".h5",))
