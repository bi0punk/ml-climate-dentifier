from tensorflow.keras import Model
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import (
    BatchNormalization,
    Conv2D,
    Dense,
    Dropout,
    Flatten,
    GlobalAveragePooling2D,
    Input,
    MaxPooling2D,
    Rescaling,
)
from tensorflow.keras.optimizers import Adam

from common.data import IMG_SIZE, TIME_LABELS, WEATHER_LABELS
from training.losses import MaskedCategoricalAccuracy as MaskedCategoricalAccuracy
from training.losses import MaskedCategoricalCrossentropy as MaskedCategoricalCrossentropy
from training.losses import masked_categorical_crossentropy as masked_categorical_crossentropy

NUM_TIME = len(TIME_LABELS)
NUM_WEATHER = len(WEATHER_LABELS)


def _conv_block(x, filters):
    x = Conv2D(filters, (3, 3), activation="relu", padding="same")(x)
    x = BatchNormalization()(x)
    return MaxPooling2D((2, 2))(x)


def build_cnn(input_shape=(IMG_SIZE, IMG_SIZE, 3)):
    inputs = Input(shape=input_shape)
    x = _conv_block(inputs, 32)
    x = _conv_block(x, 64)
    x = _conv_block(x, 128)
    x = _conv_block(x, 256)

    x = Flatten()(x)
    x = Dense(256, activation="relu")(x)
    x = Dropout(0.5)(x)
    x = Dense(128, activation="relu")(x)
    x = Dropout(0.3)(x)

    time_out = Dense(NUM_TIME, activation="softmax", name="time")(x)
    weather_out = Dense(NUM_WEATHER, activation="softmax", name="weather")(x)
    return Model(inputs=inputs, outputs=[time_out, weather_out])


def build_cnn_gap(input_shape=(IMG_SIZE, IMG_SIZE, 3)):
    """CNN compacta con GlobalAveragePooling2D (muchos menos parámetros)."""
    inputs = Input(shape=input_shape)
    x = _conv_block(inputs, 32)
    x = _conv_block(x, 64)
    x = _conv_block(x, 128)
    x = _conv_block(x, 128)

    x = GlobalAveragePooling2D()(x)
    x = Dense(128, activation="relu")(x)
    x = Dropout(0.3)(x)

    time_out = Dense(NUM_TIME, activation="softmax", name="time")(x)
    weather_out = Dense(NUM_WEATHER, activation="softmax", name="weather")(x)
    return Model(inputs=inputs, outputs=[time_out, weather_out])


def build_mobilenetv2(input_shape=(IMG_SIZE, IMG_SIZE, 3), weights="imagenet", fine_tune_layers=0):
    base = MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights=weights,
        pooling="avg",
    )
    if fine_tune_layers and fine_tune_layers > 0:
        base.trainable = True  # vulture: ignore
        cut = max(0, len(base.layers) - int(fine_tune_layers))
        for idx, layer in enumerate(base.layers):
            if idx < cut or isinstance(layer, BatchNormalization):
                layer.trainable = False
            else:
                layer.trainable = True
    else:
        base.trainable = False  # vulture: ignore

    inputs = Input(shape=input_shape)
    # Contrato canónico de entrada [0, 1] -> rango esperado por MobileNetV2 [-1, 1].
    x = Rescaling(scale=2.0, offset=-1.0, name="mobilenetv2_normalization")(inputs)
    x = base(x, training=False)
    x = Dense(128, activation="relu")(x)
    x = Dropout(0.3)(x)

    time_out = Dense(NUM_TIME, activation="softmax", name="time")(x)
    weather_out = Dense(NUM_WEATHER, activation="softmax", name="weather")(x)
    return Model(inputs=inputs, outputs=[time_out, weather_out])


def get_model(backbone="cnn", input_shape=(IMG_SIZE, IMG_SIZE, 3), weights="imagenet", fine_tune_layers=0):
    if backbone == "mobilenetv2":
        return build_mobilenetv2(input_shape, weights=weights, fine_tune_layers=fine_tune_layers)
    if backbone == "cnn_gap":
        return build_cnn_gap(input_shape)
    return build_cnn(input_shape)


def compile_model(model, learning_rate=0.001, loss_weights=None, class_weights=None):
    weights_cfg = {"time": 1.0, "weather": 1.0}
    if loss_weights:
        weights_cfg.update(loss_weights)
    class_weights = class_weights or {}
    time_cw = class_weights.get("time")
    weather_cw = class_weights.get("weather")

    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss={
            "time": MaskedCategoricalCrossentropy(class_weights=time_cw, name="time_masked_ce"),
            "weather": MaskedCategoricalCrossentropy(class_weights=weather_cw, name="weather_masked_ce"),
        },
        loss_weights=weights_cfg,
        metrics={
            "time": [MaskedCategoricalAccuracy()],
            "weather": [MaskedCategoricalAccuracy()],
        },
    )
    return model
