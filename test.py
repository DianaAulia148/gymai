import tensorflow as tf
import os

# Use raw string for the model path
model = tf.keras.models.load_model(r"models\t_bar_row\model_t_bar_row.keras")

converter = tf.lite.TFLiteConverter.from_keras_model(model)

# 🔑 WAJIB UNTUK LSTM
converter.target_spec.supported_ops = [
    tf.lite.OpsSet.TFLITE_BUILTINS,
    tf.lite.OpsSet.SELECT_TF_OPS
]

converter._experimental_lower_tensor_list_ops = False
converter.optimizations = [tf.lite.Optimize.DEFAULT]

tflite_model = converter.convert()

# Also use raw string for the output path
with open(r"models\t_bar_row\model_t_bar_row.tflite", "wb") as f:
    f.write(tflite_model)

print("✅ SUCCESS: model_t_bar_row.tflite")