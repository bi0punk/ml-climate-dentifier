from tensorflow.keras import Model
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import (
    BatchNormalization,
    Conv2D,
    Dense,
    Dropout,
    Flatten,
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


def build_cnn(input_shape=(IMG_SIZE, IMG_SIZE, 3)):
    inputs = Input(shape=input_shape)

    x = Conv2D(32, (3, 3), activation="relu", padding="same")(inputs)
    x = BatchNormalization()(x)
    x = MaxPooling2D((2, 2))(x)

    x = Conv2D(64, (3, 3), activation="relu", padding="same")(x)
    x = BatchNormalization()(x)
    x = MaxPooling2D((2, 2))(x)

    x = Conv2D(128, (3, 3), activation="relu", padding="same")(x)
    x = BatchNormalization()(x)
    x = MaxPooling2D((2, 2))(x)

    x = Conv2D(256, (3, 3), activation="relu", padding="same")(x)
    x = BatchNormalization()(x)
    x = MaxPooling2D((2, 2))(x)

    x = Flatten()(x)
    x = Dense(256, activation="relu")(x)
    x = Dropout(0.5)(x)
    x = Dense(128, activation="relu")(x)
    x = Dropout(0.3)(x)

    time_out = Dense(NUM_TIME, activation="softmax", name="time")(x)
    weather_out = Dense(NUM_WEATHER, activation="softmax", name="weather")(x)

    model = Model(inputs=inputs, outputs=[time_out, weather_out])
    return model


def build_mobilenetv2(input_shape=(IMG_SIZE, IMG_SIZE, 3), weights="imagenet"):
    base = MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights=weights,
        pooling="avg",
    )
    base.trainable = False  # vulture: ignore

    inputs = Input(shape=input_shape)
    # Contrato canónico de entrada [0, 1] -> rango esperado por MobileNetV2 [-1, 1].
    x = Rescaling(scale=2.0, offset=-1.0, name="mobilenetv2_normalization")(inputs)
    x = base(x, training=False)
    x = Dense(128, activation="relu")(x)
    x = Dropout(0.3)(x)

    time_out = Dense(NUM_TIME, activation="softmax", name="time")(x)
    weather_out = Dense(NUM_WEATHER, activation="softmax", name="weather")(x)

    model = Model(inputs=inputs, outputs=[time_out, weather_out])
    return model


def get_model(backbone="cnn", input_shape=(IMG_SIZE, IMG_SIZE, 3), weights="imagenet"):
    if backbone == "mobilenetv2":
        return build_mobilenetv2(input_shape, weights=weights)
    return build_cnn(input_shape)


def compile_model(model, learning_rate=0.001, loss_weights=None):
    weights_cfg = {"time": 1.0, "weather": 1.0}
    if loss_weights:
        weights_cfg.update(loss_weights)

    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss={
            "time": MaskedCategoricalCrossentropy(),
            "weather": MaskedCategoricalCrossentropy(),
        },
        loss_weights=weights_cfg,
        metrics={
            "time": [MaskedCategoricalAccuracy()],
            "weather": [MaskedCategoricalAccuracy()],
        },
    )
    return model
