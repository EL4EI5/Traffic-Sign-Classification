"""VGG-style convolutional network for traffic sign classification.

The architecture is equivalent to the original ``VGGnet.py`` implementation,
ported to the Keras 3 functional API:

=============  ==========================================  ==================
Block          Layers                                      Output shape
=============  ==========================================  ==================
Input          -                                           (32, 32, 1)
Block 1        2 x Conv3x3(32) - MaxPool - Dropout(0.3)    (16, 16, 32)
Block 2        2 x Conv3x3(64) - MaxPool - Dropout(0.3)    (8, 8, 64)
Block 3        2 x Conv3x3(128) - MaxPool - Dropout(0.3)   (4, 4, 128)
Flatten        -                                           (2048,)
Fully conn.    Dense(128) - Dropout(0.5)                   (128,)
Fully conn.    Dense(128) - Dropout(0.5)                   (128,)
Output         Dense(num_classes), logits                 (43,)
=============  ==========================================  ==================

The model outputs raw logits and is compiled with
``SparseCategoricalCrossentropy(from_logits=True)``, which is numerically
equivalent to the original softmax + one-hot cross-entropy but avoids the
manual one-hot encoding.
"""

from __future__ import annotations

import tensorflow as tf

from .config import Config


def _conv_block(
    inputs: tf.Tensor,
    filters: int,
    dropout: float,
    initializer: tf.keras.initializers.Initializer,
    name: str,
) -> tf.Tensor:
    """Two 3x3 convolutions, 2x2 max pooling and spatial dropout."""
    x = inputs
    for index in (1, 2):
        x = tf.keras.layers.Conv2D(
            filters,
            kernel_size=(3, 3),
            padding="same",
            activation="relu",
            kernel_initializer=initializer,
            bias_initializer="zeros",
            name=f"{name}_conv{index}",
        )(x)
    x = tf.keras.layers.MaxPooling2D(
        pool_size=(2, 2), strides=(2, 2), padding="valid", name=f"{name}_pool"
    )(x)
    x = tf.keras.layers.Dropout(dropout, name=f"{name}_dropout")(x)
    return x


def build_vggnet(config: Config | None = None) -> tf.keras.Model:
    """Build and compile the VGGNet classifier.

    Args:
        config: training configuration; sensible defaults are used if omitted.

    Returns:
        A compiled ``tf.keras.Model`` producing class logits.
    """
    cfg = config or Config()
    initializer = tf.keras.initializers.TruncatedNormal(mean=0.0, stddev=0.1)

    inputs = tf.keras.Input(shape=cfg.image_shape, name="image")
    x = _conv_block(inputs, 32, cfg.dropout_conv, initializer, "block1")
    x = _conv_block(x, 64, cfg.dropout_conv, initializer, "block2")
    x = _conv_block(x, 128, cfg.dropout_conv, initializer, "block3")

    x = tf.keras.layers.Flatten(name="flatten")(x)

    x = tf.keras.layers.Dense(
        128,
        activation="relu",
        kernel_initializer=initializer,
        bias_initializer="zeros",
        name="fc1",
    )(x)
    x = tf.keras.layers.Dropout(cfg.dropout_fc, name="fc1_dropout")(x)

    x = tf.keras.layers.Dense(
        128,
        activation="relu",
        kernel_initializer=initializer,
        bias_initializer="zeros",
        name="fc2",
    )(x)
    x = tf.keras.layers.Dropout(cfg.dropout_fc, name="fc2_dropout")(x)

    logits = tf.keras.layers.Dense(
        cfg.num_classes,
        kernel_initializer=initializer,
        bias_initializer="zeros",
        name="logits",
    )(x)

    model = tf.keras.Model(inputs=inputs, outputs=logits, name="vggnet_gtsrb")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=cfg.learning_rate),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"],
    )
    return model
