import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import keras
from keras import layers
from ucimlrepo import fetch_ucirepo

N_STEPS, N_PRED = 12, 5
GRU_UNITS = 16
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


def build_model(input_shape, attention="dot"):
    if attention not in {"dot", "none"}:
        raise ValueError(f"Unsupported attention variant: {attention}")

    inputs = keras.Input(shape=input_shape)
    history = layers.GRU(
        GRU_UNITS,
        return_sequences=True,
        name="encoder_gru",
    )(inputs)
    final_state = layers.Lambda(
        lambda sequence: sequence[:, -1, :],
        name="encoder_state",
    )(history)
    repeated = layers.RepeatVector(N_PRED)(final_state)
    decoded = layers.GRU(
        GRU_UNITS,
        return_sequences=True,
        name="decoder_gru",
    )(repeated, initial_state=final_state)
    if attention == "dot":
        context = layers.Attention(score_mode="dot", name="dot_attention")([decoded, history])
        decoded = layers.Concatenate()([decoded, context])
    decoded = layers.Dense(GRU_UNITS, activation="relu", name="combine")(decoded)
    outputs = layers.TimeDistributed(layers.Dense(1), name="pm25_forecast")(decoded)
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
    parser.add_argument(
        "--attention",
        nargs="+",
        choices=["dot", "none"],
        default=["dot", "none"],
        help="Train the dot-attention model, its no-attention control, or both",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/task2"))
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument(
        "--evaluate-test", action="store_true",
        help="Evaluate test data after training",
    )
    args = parser.parse_args()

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
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.evaluate_test:
        actual = y_test[:, :, 0] * pm_scale + pm_mean
        last = X_test[:, -1, 0] * pm_scale + pm_mean
        baseline = np.repeat(last[:, None], N_PRED, axis=1)
        baseline_rows = [
            {"model": "Persistence", "lead": f"+{step + 1}h", **scores(actual[:, step], baseline[:, step])}
            for step in range(N_PRED)
        ]
        baseline_rows.append({
            "model": "Persistence", "lead": "Pooled", **scores(actual, baseline),
        })
        persistence_dir = args.output_dir / "persistence"
        persistence_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(baseline_rows).to_csv(persistence_dir / "test_metrics.csv", index=False)

    for attention in args.attention:
        architecture = f"gru_{attention}"
        model_name = "GRU + dot attention" if attention == "dot" else "GRU without attention"
        all_results = []

        for seed in args.seeds:
            keras.backend.clear_session()
            keras.utils.set_random_seed(seed)
            folder = args.output_dir / architecture / f"seed_{seed}"
            folder.mkdir(parents=True, exist_ok=True)
            model = build_model(X_train.shape[1:], attention)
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
            print(
                f"{model_name}, seed {seed}, best epoch {best_epoch + 1}: "
                f"train loss={history_log.history['loss'][best_epoch]:.5f}, "
                f"validation loss={history_log.history['val_loss'][best_epoch]:.5f}"
            )

            model.load_weights(checkpoint)
            val_results, _, _ = evaluate_forecasts(
                model, X_val, y_val, pm_scale, pm_mean
            )
            val_results.to_csv(folder / "val_metrics.csv", index=False)
            pooled_validation = val_results.loc[val_results["lead"] == "Pooled"].iloc[0]
            (folder / "val_metrics.json").write_text(
                json.dumps(pooled_validation.to_dict(), indent=2), encoding="utf-8"
            )

            if args.evaluate_test:
                test_results, _, _ = evaluate_forecasts(
                    model, X_test, y_test, pm_scale, pm_mean
                )
                test_results.insert(0, "model", model_name)
                test_results.insert(0, "seed", seed)
                test_results.to_csv(folder / "test_metrics.csv", index=False)
                all_results.append(test_results)
                print(test_results.round(3).to_string(index=False))
            else:
                print(val_results.round(3).to_string(index=False))

        if all_results:
            results = pd.concat(all_results, ignore_index=True)
            summary = results.groupby("lead")[["R²", "NSE", "MAE", "RMSE"]].agg(["mean", "std"])
            summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
            model_dir = args.output_dir / architecture
            summary.to_csv(model_dir / "seed_summary.csv")
            pooled = summary.loc["Pooled"]
            pd.DataFrame(
                {
                    "mean": [pooled[f"{metric}_mean"] for metric in ["R²", "NSE", "MAE", "RMSE"]],
                    "std": [pooled[f"{metric}_std"] for metric in ["R²", "NSE", "MAE", "RMSE"]],
                },
                index=["R²", "NSE", "MAE", "RMSE"],
            ).to_csv(model_dir / "test_mean_std.csv")
            print(f"\n{model_name} seed summary")
            print(summary.round(3).to_string())


if __name__ == "__main__":
    main()