"""
U-Net Architectures for FailSafeAI Brain Tumor Segmentation:
1. Standard U-Net (Softmax output for probability distribution)
2. Evidential U-Net (Softplus output for Dirichlet evidence)
3. Tiny Inpainter U-Net (FLAIR -> T1ce modality synthesis)
"""

import tensorflow as tf
from tensorflow.keras.layers import (
    Input,
    Conv2D,
    MaxPooling2D,
    UpSampling2D,
    Dropout,
    concatenate,
    Lambda,
)
from tensorflow.keras.models import Model


def build_unet(
    input_shape=(128, 128, 2),
    num_classes=4,
    dropout_rate=0.2,
    kernel_initializer="he_normal",
):
    """
    Standard 4-level U-Net architecture with skip connections.
    
    Args:
        input_shape: tuple, (H, W, C), default (128, 128, 2) [FLAIR, T1ce]
        num_classes: int, number of segmentation targets (default 4)
        dropout_rate: float, dropout at bottleneck
        kernel_initializer: str, convolution weight initialization
        
    Returns:
        tf.keras.Model with Softmax output activation
    """
    inputs = Input(shape=input_shape, name="mri_input")

    # Encoder Level 1
    c1 = Conv2D(32, 3, activation="relu", padding="same", kernel_initializer=kernel_initializer)(inputs)
    c1 = Conv2D(32, 3, activation="relu", padding="same", kernel_initializer=kernel_initializer)(c1)
    p1 = MaxPooling2D(pool_size=(2, 2))(c1)

    # Encoder Level 2
    c2 = Conv2D(64, 3, activation="relu", padding="same", kernel_initializer=kernel_initializer)(p1)
    c2 = Conv2D(64, 3, activation="relu", padding="same", kernel_initializer=kernel_initializer)(c2)
    p2 = MaxPooling2D(pool_size=(2, 2))(c2)

    # Encoder Level 3
    c3 = Conv2D(128, 3, activation="relu", padding="same", kernel_initializer=kernel_initializer)(p2)
    c3 = Conv2D(128, 3, activation="relu", padding="same", kernel_initializer=kernel_initializer)(c3)
    p3 = MaxPooling2D(pool_size=(2, 2))(c3)

    # Encoder Level 4
    c4 = Conv2D(256, 3, activation="relu", padding="same", kernel_initializer=kernel_initializer)(p3)
    c4 = Conv2D(256, 3, activation="relu", padding="same", kernel_initializer=kernel_initializer)(c4)
    p4 = MaxPooling2D(pool_size=(2, 2))(c4)

    # Bottleneck
    b = Conv2D(512, 3, activation="relu", padding="same", kernel_initializer=kernel_initializer)(p4)
    b = Conv2D(512, 3, activation="relu", padding="same", kernel_initializer=kernel_initializer)(b)
    drop_b = Dropout(dropout_rate, name="mc_dropout_bottleneck")(b)

    # Decoder Level 4
    u4 = Conv2D(256, 2, activation="relu", padding="same", kernel_initializer=kernel_initializer)(
        UpSampling2D(size=(2, 2))(drop_b)
    )
    m4 = concatenate([c4, u4], axis=3)
    d4 = Conv2D(256, 3, activation="relu", padding="same", kernel_initializer=kernel_initializer)(m4)
    d4 = Conv2D(256, 3, activation="relu", padding="same", kernel_initializer=kernel_initializer)(d4)

    # Decoder Level 3
    u3 = Conv2D(128, 2, activation="relu", padding="same", kernel_initializer=kernel_initializer)(
        UpSampling2D(size=(2, 2))(d4)
    )
    m3 = concatenate([c3, u3], axis=3)
    d3 = Conv2D(128, 3, activation="relu", padding="same", kernel_initializer=kernel_initializer)(m3)
    d3 = Conv2D(128, 3, activation="relu", padding="same", kernel_initializer=kernel_initializer)(d3)

    # Decoder Level 2
    u2 = Conv2D(64, 2, activation="relu", padding="same", kernel_initializer=kernel_initializer)(
        UpSampling2D(size=(2, 2))(d3)
    )
    m2 = concatenate([c2, u2], axis=3)
    d2 = Conv2D(64, 3, activation="relu", padding="same", kernel_initializer=kernel_initializer)(m2)
    d2 = Conv2D(64, 3, activation="relu", padding="same", kernel_initializer=kernel_initializer)(d2)

    # Decoder Level 1
    u1 = Conv2D(32, 2, activation="relu", padding="same", kernel_initializer=kernel_initializer)(
        UpSampling2D(size=(2, 2))(d2)
    )
    m1 = concatenate([c1, u1], axis=3)
    d1 = Conv2D(32, 3, activation="relu", padding="same", kernel_initializer=kernel_initializer)(m1)
    d1 = Conv2D(32, 3, activation="relu", padding="same", kernel_initializer=kernel_initializer)(d1)

    # Classification Layer (Softmax probabilities)
    outputs = Conv2D(num_classes, (1, 1), activation="softmax", name="segmentation_softmax")(d1)

    return Model(inputs=inputs, outputs=outputs, name="Standard_UNet")


def build_evidential_unet(
    input_shape=(128, 128, 2),
    num_classes=4,
    dropout_rate=0.2,
    kernel_initializer="he_normal",
):
    """
    Evidential Deep Learning (EDL) U-Net architecture.
    Outputs non-negative Dirichlet evidence via softplus activation + epsilon.
    """
    base_model = build_unet(
        input_shape=input_shape,
        num_classes=num_classes,
        dropout_rate=dropout_rate,
        kernel_initializer=kernel_initializer,
    )
    
    # Replace the softmax output layer with softplus + epsilon
    penultimate = base_model.layers[-2].output
    evidence = Conv2D(num_classes, (1, 1), activation="softplus", name="evidence_softplus")(penultimate)
    output_layer = Lambda(lambda x: x + 1e-6, name="evidence_stabilized")(evidence)

    return Model(inputs=base_model.input, outputs=output_layer, name="Evidential_UNet")


def build_tiny_inpainter(input_shape=(128, 128, 1)):
    """
    Lightweight 2-level U-Net to synthesize missing T1ce channel from FLAIR.
    Input: (H, W, 1) [FLAIR]
    Output: (H, W, 1) [Synthesized T1ce] in [0, 1] range via Sigmoid
    """
    inputs = Input(shape=input_shape, name="flair_single_channel")

    # Encoder
    c1 = Conv2D(16, 3, activation="relu", padding="same")(inputs)
    p1 = MaxPooling2D()(c1)
    c2 = Conv2D(32, 3, activation="relu", padding="same")(p1)
    p2 = MaxPooling2D()(c2)

    # Bottleneck
    b = Conv2D(64, 3, activation="relu", padding="same")(p2)

    # Decoder
    u1 = UpSampling2D()(b)
    m1 = concatenate([c2, u1])
    c3 = Conv2D(32, 3, activation="relu", padding="same")(m1)

    u2 = UpSampling2D()(c3)
    m2 = concatenate([c1, u2])
    c4 = Conv2D(16, 3, activation="relu", padding="same")(m2)

    # Target intensity output (0.0 to 1.0)
    outputs = Conv2D(1, (1, 1), activation="sigmoid", name="synthesized_t1ce")(c4)

    return Model(inputs=inputs, outputs=outputs, name="Tiny_Modality_Inpainter")
