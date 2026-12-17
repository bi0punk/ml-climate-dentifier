"""Pérdidas y métricas que ignoran etiquetas ausentes (dual-head parcial)."""

import tensorflow as tf


def _known_mask(y_true):
    y_true = tf.cast(y_true, tf.float32)
    return tf.cast(tf.reduce_sum(y_true, axis=-1) > 0, tf.float32)


@tf.keras.utils.register_keras_serializable(package="ml_climate")
def masked_categorical_crossentropy(y_true, y_pred):
    """Entropía cruzada categórica por muestra con máscara de etiqueta conocida.

    Se conserva como función compatible; para entrenamiento se usa
    :class:`MaskedCategoricalCrossentropy`, que además normaliza por el número
    de muestras etiquetadas del lote.
    """
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    mask = _known_mask(y_true)
    loss = tf.keras.losses.categorical_crossentropy(y_true, y_pred)
    return loss * mask


@tf.keras.utils.register_keras_serializable(package="ml_climate")
class MaskedCategoricalCrossentropy(tf.keras.losses.Loss):
    """CE enmascarada normalizada por la suma de muestras conocidas del lote.

    - Una fila one-hot todo-cero significa "atributo desconocido": aporta 0.
    - Un lote sin ninguna etiqueta conocida devuelve pérdida 0 (sin NaN ni
      gradiente espurio) gracias a ``max(sum(mask), 1)``.
    """

    def __init__(self, class_weights=None, name="masked_categorical_crossentropy", **kwargs):
        kwargs.pop("reduction", None)
        super().__init__(name=name, reduction="sum", **kwargs)
        self.class_weights = list(class_weights) if class_weights is not None else None

    def call(self, y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.clip_by_value(tf.cast(y_pred, tf.float32), 1e-7, 1.0)
        mask = _known_mask(y_true)
        ce = -tf.reduce_sum(y_true * tf.math.log(y_pred), axis=-1)
        if self.class_weights is not None:
            cw = tf.cast(tf.convert_to_tensor(self.class_weights), tf.float32)
            sample_weights = tf.reduce_sum(y_true * cw, axis=-1)
        else:
            sample_weights = mask
        denom = tf.maximum(tf.reduce_sum(mask * sample_weights), 1.0)
        return (ce * mask * sample_weights) / denom

    def get_config(self):
        config = super().get_config()
        config.update({"class_weights": self.class_weights})
        return config


@tf.keras.utils.register_keras_serializable(package="ml_climate")
class MaskedCategoricalAccuracy(tf.keras.metrics.Metric):
    """Exactitud que ignora filas sin etiqueta (one-hot todo-cero)."""

    def __init__(self, name="masked_categorical_accuracy", **kwargs):
        super().__init__(name=name, **kwargs)
        self.total_correct = self.add_weight(name="correct", initializer="zeros")
        self.total_known = self.add_weight(name="known", initializer="zeros")

    def update_state(self, y_true, y_pred, sample_weight=None):
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.cast(y_pred, tf.float32)
        mask = _known_mask(y_true)
        true_class = tf.argmax(y_true, axis=-1, output_type=tf.int32)
        pred_class = tf.argmax(y_pred, axis=-1, output_type=tf.int32)
        correct = tf.cast(tf.equal(true_class, pred_class), tf.float32) * mask
        known = mask
        if sample_weight is not None:
            weights = tf.cast(sample_weight, tf.float32)
            correct = correct * weights
            known = known * weights
        self.total_correct.assign_add(tf.reduce_sum(correct))
        self.total_known.assign_add(tf.reduce_sum(known))

    def result(self):
        return self.total_correct / tf.maximum(self.total_known, 1.0)

    def reset_state(self):
        self.total_correct.assign(0.0)
        self.total_known.assign(0.0)

    def get_config(self):
        return super().get_config()
