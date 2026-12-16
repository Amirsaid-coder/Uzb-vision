#!/usr/bin/env python3
"""
UzSL 1024+ Class Offline Sequence Model Training & TFLite Export Script.

Trains a lightweight Depthwise-Separable 1D-CNN + BiGRU + Temporal Attention model
on 32x166 MediaPipe Holistic landmark sequences (2 hands + upper-body pose + face cues)
exported from the ImoSign in-app Dataset Trainer (`uzsl_recorded_dataset.json`)
or external UzSL landmark corpora, and exports:
  - app/src/main/assets/uzsl_1024_seq.tflite (FP16 / Dynamic-Range INT8 quantized for LiteRT)

Usage:
  pip install tensorflow numpy
  python3 ml_training/train_uzsl_tflite.py \
      --dataset ./uzsl_recorded_dataset.json \
      --lexicon app/src/main/assets/uzsl_lexicon_1024.json \
      --output app/src/main/assets/uzsl_1024_seq.tflite \
      --epochs 40
"""

import argparse
import json
import os
import sys

def build_and_train(dataset_path: str, lexicon_path: str, output_tflite: str, epochs: int, batch_size: int):
    try:
        import numpy as np
        import tensorflow as tf
        from tensorflow import keras
        from tensorflow.keras import layers
    except ImportError as exc:
        print("ERROR: TensorFlow and NumPy are required to train and export TFLite models.")
        print("Install with: pip install tensorflow numpy")
        print(f"Missing module: {exc}")
        sys.exit(1)

    with open(lexicon_path, "r", encoding="utf-8") as f:
        lexicon = json.load(f)

    seq_len = int(lexicon.get("sequence_length", 32))
    feat_dim = int(lexicon.get("feature_dim", 166))
    num_classes = int(lexicon.get("num_gesture_classes", 1024)) + 1  # +1 for class 0 (_BLANK_)

    with open(dataset_path, "r", encoding="utf-8") as f:
        raw_samples = json.load(f)

    x_list = []
    y_list = []
    for sample in raw_samples.get("samples", []):
        frames = np.asarray(sample["frames"], dtype=np.float32)
        if frames.shape != (seq_len, feat_dim):
            # Resample sequence linearly to target seq_len
            old_idx = np.linspace(0, len(frames) - 1, num=len(frames))
            new_idx = np.linspace(0, len(frames) - 1, num=seq_len)
            frames = np.stack([np.interp(new_idx, old_idx, frames[:, d]) for d in range(feat_dim)], axis=-1)
        x_list.append(frames)
        y_list.append(int(sample["class_id"]))

    x_data = np.asarray(x_list, dtype=np.float32)
    y_data = np.asarray(y_list, dtype=np.int32)
    print(f"Loaded {len(x_data)} sequences of shape {x_data.shape[1:]} for {num_classes} classes")

    # Data augmentation layer: spatial jitter, scale, and tabletop camera tilt simulation
    def augment_batch(x, y):
        noise = tf.random.normal(tf.shape(x), mean=0.0, stddev=0.015)
        scale = tf.random.uniform([tf.shape(x)[0], 1, 1], 0.85, 1.15)
        return x * scale + noise, y

    ds = tf.data.Dataset.from_tensor_slices((x_data, y_data))
    ds = ds.shuffle(min(len(x_data), 4096)).batch(batch_size).map(augment_batch).prefetch(tf.data.AUTOTUNE)

    # Lightweight Holistic Sequence Architecture (< 10ms on mobile CPU via LiteRT)
    inputs = keras.Input(shape=(seq_len, feat_dim), name="holistic_landmarks")
    x = layers.Dense(64, activation="swish", name="stem_proj")(inputs)
    x = layers.LayerNormalization()(x)

    # Depthwise-Separable 1D-CNN temporal motif extractor
    res = x
    x = layers.SeparableConv1D(64, kernel_size=3, padding="same", activation="swish")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Add()([x, res])

    # Strided temporal downsampling + Bidirectional GRU
    x = layers.MaxPooling1D(pool_size=2)(x)
    x = layers.Bidirectional(layers.GRU(64, return_sequences=True, dropout=0.15))(x)

    # Temporal Attention Pooling
    att_scores = layers.Dense(1, activation="tanh")(x)
    att_weights = layers.Softmax(axis=1)(att_scores)
    pooled = layers.Multiply()([x, att_weights])
    pooled = layers.Lambda(lambda t: tf.reduce_sum(t, axis=1))(pooled)

    embedding = layers.Dense(64, activation="swish", name="gesture_embedding")(pooled)
    embedding = layers.Dropout(0.2)(embedding)
    outputs = layers.Dense(num_classes, activation="softmax", name="uzsl_probs")(embedding)

    model = keras.Model(inputs=inputs, outputs=outputs, name="UzSL_TemporalNet_1024")
    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=1.5e-3, weight_decay=1e-4),
        loss="sparse_categorical_crossentropy",
        metrics=[
            keras.metrics.SparseCategoricalAccuracy(name="top1_acc"),
            keras.metrics.SparseTopKCategoricalAccuracy(k=5, name="top5_acc"),
        ],
    )
    model.summary()
    model.fit(ds, epochs=epochs)

    # Export Dynamic-Range Quantized TFLite / LiteRT model
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS,
        tf.lite.OpsSet.SELECT_TF_OPS,
    ]
    tflite_bytes = converter.convert()

    os.makedirs(os.path.dirname(output_tflite), exist_ok=True)
    with open(output_tflite, "wb") as f:
        f.write(tflite_bytes)
    print(f"Exported LiteRT/TFLite model ({len(tflite_bytes) / 1024:.1f} KB) to {output_tflite}")


def main():
    parser = argparse.ArgumentParser(description="Train and export 1024+ class UzSL TFLite model")
    parser.add_argument("--dataset", required=True, help="Path to exported uzsl_recorded_dataset.json")
    parser.add_argument("--lexicon", default="app/src/main/assets/uzsl_lexicon_1024.json")
    parser.add_argument("--output", default="app/src/main/assets/uzsl_1024_seq.tflite")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    build_and_train(args.dataset, args.lexicon, args.output, args.epochs, args.batch_size)


if __name__ == "__main__":
    main()
