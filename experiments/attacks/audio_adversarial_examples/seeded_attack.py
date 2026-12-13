"""Launch the upstream attack with deterministic Python/NumPy/TensorFlow seeds."""

import os
import random

import numpy as np
import tensorflow as tf


seed = int(os.environ.get("AAE_ATTACK_SEED", "0"))
random.seed(seed)
np.random.seed(seed)
tf.set_random_seed(seed)

import attack  # noqa: E402  pylint: disable=wrong-import-position


if __name__ == "__main__":
    attack.run_script()
