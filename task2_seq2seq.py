import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import keras
from keras import layers
from ucimlrepo import fetch_ucirepo

N_STEPS, N_PRED = 12, 5
NUMERIC = ["pm2.5", "DEWP", "TEMP", "PRES", "Iws", "Is", "Ir"]


def split_sequences(data):
    X, y = [], []
    for i in range(len(data) - N_STEPS - N_PRED + 1):
        end = i + N_STEPS
        history = data[i:end]
        future = data[end:end + N_PRED, 0]
        if np.isfinite(history).all() and np.isfinite(future).all():
            X.append(history)
            y.append(future)
    if not X:
        raise ValueError("No complete window of 12 input hours and 5 target hours in the dataset.")
    return np.asarray(X), np.asarray(y)[:, :, None]


def scores(actual, predicted):
    actual, predicted = actual.ravel().astype(float), predicted.ravel().astype(float)
    error = predicted - actual
    variation = np.sum((actual - actual.mean()) ** 2)
    return {
        "R²": 1 - np.sum(error ** 2) / variation if variation else np.nan,
        "NSE": 1 - np.sum(error ** 2) / variation if variation else np.nan,
        "MAE": np.abs(error).mean(),
        "RMSE": np.sqrt(np.mean(error ** 2)),
    }


def build_model(input_shape, cell="gru", attention="dot"):
    """Build a recurrent Seq2Seq model or a small Transformer Encoder–Decoder."""
    inputs = keras.Input(shape=input_shape)

    if cell == "transformer":
        width, heads = 32, 4
        positions_in = layers.Embedding(input_shape[0], width)(keras.ops.arange(input_shape[0]))
        encoded = layers.Dense(width)(inputs) + positions_in
        for _ in range(2):
            attended = layers.MultiHeadAttention(heads, width // heads)(encoded, encoded)
            encoded = layers.LayerNormalization()(encoded + attended)
            feed_forward = layers.Dense(width * 2, activation="relu")(encoded)
            feed_forward = layers.Dense(width)(feed_forward)
            encoded = layers.LayerNormalization()(encoded + feed_forward)

        positions_out = layers.Embedding(N_PRED, width)(keras.ops.arange(N_PRED))
        summary = layers.GlobalAveragePooling1D()(encoded)
        decoded = layers.RepeatVector(N_PRED)(summary) + positions_out
        for _ in range(2):
            attended = layers.MultiHeadAttention(heads, width // heads)(decoded, decoded)
            decoded = layers.LayerNormalization()(decoded + attended)
            context = layers.MultiHeadAttention(heads, width // heads)(decoded, encoded)
            decoded = layers.LayerNormalization()(decoded + context)
            feed_forward = layers.Dense(width * 2, activation="relu")(decoded)
            feed_forward = layers.Dense(width)(feed_forward)
            decoded = layers.LayerNormalization()(decoded + feed_forward)
        outputs = layers.Dense(1)(decoded)
    else:
        if cell == "bilstm":
            units = 32
            history, forward_h, forward_c, backward_h, backward_c = layers.Bidirectional(
                layers.LSTM(units // 2, return_sequences=True, return_state=True)
            )(inputs)
            states = [
                layers.Concatenate()([forward_h, backward_h]),
                layers.Concatenate()([forward_c, backward_c]),
            ]
            recurrent_cell = layers.LSTM
        else:
            units = 16
            if cell == "gru":
                history = layers.GRU(units, return_sequences=True)(inputs)
                final_state = layers.Lambda(
                    lambda sequence: sequence[:, -1, :]
                )(history)
                states = [final_state]
                recurrent_cell = layers.GRU
            else:
                recurrent_cell = (
                    layers.SimpleRNN if cell == "simple_rnn" else layers.LSTM
                )
                history, *states = recurrent_cell(
                    units, return_sequences=True, return_state=True
                )(inputs)
        repeated = layers.RepeatVector(N_PRED)(states[0])
        if cell == "gru":
            decoded = recurrent_cell(
                units, return_sequences=True
            )(repeated, initial_state=states)
        else:
            decoded, *_ = recurrent_cell(
                units, return_sequences=True, return_state=True
            )(repeated, initial_state=states)

        if attention == "dot":
            context = layers.Attention(score_mode="dot")([decoded, history])
        elif attention == "additive":
            context = layers.AdditiveAttention()([decoded, history])
        elif attention == "multihead":
            context = layers.MultiHeadAttention(4, units // 4)(decoded, history)
        else:
            context = None

        if context is not None:
            decoded = layers.Dense(units, activation="relu")(
                layers.Concatenate()([decoded, context])
            )
        outputs = layers.TimeDistributed(layers.Dense(1))(decoded)

    model = keras.Model(inputs, outputs)
    model.compile(optimizer="adam", loss="mse")
    return model


def evaluate_forecasts(model, X, y, pm_scale, pm_mean):
    actual = y[:, :, 0] * pm_scale + pm_mean
    predicted = model.predict(X, verbose=0)[:, :, 0] * pm_scale + pm_mean
    predicted = np.maximum(predicted, 0)
    rows = []
    for step in range(N_PRED):
        rows.append({"lead": f"+{step + 1}h", **scores(actual[:, step], predicted[:, step])})
    rows.append({"lead": "Pooled", **scores(actual, predicted)})
    return pd.DataFrame(rows), actual, predicted


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2025])
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/task2"))
    parser.add_argument(
        "--cell",
        choices=["simple_rnn", "gru", "lstm", "bilstm", "transformer"],
        default="gru",
    )
    parser.add_argument(
        "--attention", choices=["none", "dot", "additive", "multihead"], default="dot"
    )
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument(
        "--evaluate-test", action="store_true",
        help="Evaluate test only for the selected architecture/final seed runs",
    )
    args = parser.parse_args()
    if args.cell == "transformer" and args.attention != "multihead":
        parser.error("The Transformer candidate uses multihead attention.")

    dataset = fetch_ucirepo(id=381)
    df = pd.concat([dataset.data.features, dataset.data.targets], axis=1)
    df.index = pd.to_datetime(df[["year", "month", "day", "hour"]])
    df = df.sort_index().asfreq("h")
    train_end, val_end = int(len(df) * 0.70), int(len(df) * 0.85)
    numeric = df[NUMERIC].to_numpy(dtype="float64")
    mean = np.nanmean(numeric[:train_end], axis=0)
    scale = np.nanstd(numeric[:train_end], axis=0)
    scale[~np.isfinite(scale) | (scale == 0)] = 1.0
    scaled_numeric = (numeric - mean) / scale
    directions = df["cbwd"].iloc[:train_end].dropna().unique()
    wind = pd.get_dummies(df["cbwd"]).reindex(columns=directions, fill_value=0).astype(float)
    wind.loc[~df["cbwd"].isin(directions)] = np.nan
    data = np.column_stack([scaled_numeric, wind]).astype("float32")

    X_train, y_train = split_sequences(data[:train_end])
    X_val, y_val = split_sequences(data[train_end:val_end])
    X_test, y_test = split_sequences(data[val_end:])
    print("Train / validation / test samples:", len(y_train), len(y_val), len(y_test))

    pm_scale, pm_mean = scale[0], mean[0]
    all_results = []
    args.output_dir.mkdir(parents=True, exist_ok=True)
    architecture = f"{args.cell}_{args.attention}"

    for seed in args.seeds:
        keras.backend.clear_session()
        keras.utils.set_random_seed(seed)
        folder = args.output_dir / architecture / f"seed_{seed}"
        folder.mkdir(parents=True, exist_ok=True)
        model = build_model(X_train.shape[1:], args.cell, args.attention)
        checkpoint = folder / "best.weights.h5"
        callbacks = [
            keras.callbacks.ModelCheckpoint(
                checkpoint, monitor="val_loss", mode="min", save_best_only=True, save_weights_only=True
            ),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5),
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        ]
        history_log = model.fit(
            X_train,
            y_train,
            validation_data=(X_val, y_val),
            epochs=args.epochs,
            batch_size=32,
            callbacks=callbacks,
            verbose=2,
        )
        best_epoch = int(np.argmin(history_log.history["val_loss"]))
        pd.DataFrame(history_log.history).assign(
            epoch=np.arange(1, len(history_log.history["loss"]) + 1)
        ).to_csv(folder / "history.csv", index=False)
        print(
            f"Seed {seed}, best epoch {best_epoch + 1}: train loss={history_log.history['loss'][best_epoch]:.5f}, "
            f"validation loss={history_log.history['val_loss'][best_epoch]:.5f}"
        )

        model.load_weights(checkpoint)
        val_results, val_actual, val_forecast = evaluate_forecasts(
            model, X_val, y_val, pm_scale, pm_mean
        )
        val_results.to_csv(folder / "val_metrics.csv", index=False)
        pooled_validation = val_results.loc[val_results["lead"] == "Pooled"].iloc[0]
        (folder / "val_metrics.json").write_text(
            json.dumps(pooled_validation.to_dict(), indent=2), encoding="utf-8"
        )
        pd.DataFrame(
            {"actual": val_actual.ravel(), "seq2seq": val_forecast.ravel()}
        ).to_csv(folder / "val_predictions.csv", index=False)

        if args.evaluate_test:
            test_results, actual, forecast = evaluate_forecasts(
                model, X_test, y_test, pm_scale, pm_mean
            )
            last = X_test[:, -1, 0:1] * pm_scale + pm_mean
            baseline = np.repeat(last, N_PRED, axis=1)
            predictions = pd.DataFrame({
                "actual": actual.ravel(),
                "seq2seq": forecast.ravel(),
                "persistence": baseline.ravel(),
            })
            predictions.to_csv(folder / "test_predictions.csv", index=False)
            test_results.insert(0, "model", "Seq2Seq")
            baseline_rows = []
            for step in range(N_PRED):
                baseline_rows.append({
                    "model": "Persistence", "lead": f"+{step + 1}h",
                    **scores(actual[:, step], baseline[:, step]),
                })
            baseline_rows.append({
                "model": "Persistence", "lead": "Pooled", **scores(actual, baseline),
            })
            seed_results = pd.concat(
                [test_results, pd.DataFrame(baseline_rows)], ignore_index=True
            )
            seed_results.insert(0, "seed", seed)
            seed_results.to_csv(folder / "test_metrics.csv", index=False)
            all_results.append(seed_results)
            print(seed_results.round(3).to_string(index=False))
        else:
            print(f"Validation metrics for {architecture}, seed {seed}:")
            print(val_results.round(3).to_string(index=False))

    if all_results:
        results = pd.concat(all_results, ignore_index=True)
        summary = results.groupby(["model", "lead"])[
            ["R²", "NSE", "MAE", "RMSE"]
        ].agg(["mean", "std"])
        summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
        summary.to_csv(args.output_dir / architecture / "seed_summary.csv")
        print("\nSeed summary")
        print(summary.round(3).to_string())


if __name__ == "__main__":
    main()