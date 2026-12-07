import argparse
import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from matplotlib.patches import FancyBboxPatch
from PIL import Image
from ucimlrepo import fetch_ucirepo

from config import (
    DEC_UNITS,
    DROPOUT,
    EMBED_DIM,
    ENC_UNITS,
    IMG_H,
    IMG_W,
    MAX_DECODE_LEN,
    SEED,
)
from data import EOS, decode_ids, load_image, load_split, load_vocab, split_train_val
from model import CNN_BLOCKS, build_models, greedy_decode
from task2_seq2seq import GRU_UNITS, N_PRED, N_STEPS, NUMERIC

TASK2_FEATURES = len(NUMERIC) + 4


def _box(ax, xy, width, height, text, color="#e8eef5", fontsize=10):
    patch = FancyBboxPatch(
        xy,
        width,
        height,
        boxstyle="round,pad=0.04,rounding_size=0.08",
        facecolor=color,
        edgecolor="#374151",
        linewidth=1.2,
    )
    ax.add_patch(patch)
    ax.text(
        xy[0] + width / 2,
        xy[1] + height / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        wrap=True,
    )


def _arrow(ax, start, end):
    ax.annotate(
        "",
        xy=end,
        xytext=start,
        arrowprops={"arrowstyle": "->", "color": "#374151", "linewidth": 1.5},
    )


def _save_diagram(fig, ax, path, xlim, ylim):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_pm25_split(out):
    dataset = fetch_ucirepo(id=381)
    frame = pd.concat([dataset.data.features, dataset.data.targets], axis=1)
    frame.index = pd.to_datetime(frame[["year", "month", "day", "hour"]])
    frame = frame.sort_index().asfreq("h")
    train_end, val_end = int(len(frame) * 0.70), int(len(frame) * 0.85)
    daily = frame["pm2.5"].resample("D").mean()
    train_date, val_date = frame.index[train_end], frame.index[val_end]

    fig, ax = plt.subplots(figsize=(12, 3.8))
    ax.axvspan(daily.index[0], train_date, color="#4c78a8", alpha=0.16, label="Training (70%)")
    ax.axvspan(train_date, val_date, color="#f28e2b", alpha=0.14, label="Validation (15%)")
    ax.axvspan(val_date, daily.index[-1], color="#59a14f", alpha=0.14, label="Test (15%)")
    ax.plot(daily.index, daily, color="#333333", linewidth=0.65)
    ax.set_ylabel("Daily mean PM2.5 (µg/m³)")
    ax.legend(loc="upper left", ncol=3, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "figure_01_pm25_split.png", dpi=180)
    plt.close(fig)


def plot_task2_architecture(out):
    fig, ax = plt.subplots(figsize=(15, 5))
    boxes = [
        ((0.2, 1.65), 1.5, 1.1, f"Input window\n{N_STEPS} h × {TASK2_FEATURES} features", "#eeeeee"),
        ((2.1, 1.65), 2.0, 1.1, f"GRU encoder ({GRU_UNITS})\nh₁…h₁₂ + final state", "#dce9f5"),
        ((4.55, 1.65), 1.7, 1.1, f"RepeatVector({N_PRED})\nfinal state → {N_PRED} × {GRU_UNITS}", "#fce8cc"),
        ((6.65, 1.65), 1.9, 1.1, f"GRU decoder ({GRU_UNITS})\ns₁…s₅", "#fce8cc"),
        ((9.0, 1.65), 1.5, 1.1, "Concat [sₜ, cₜ]\n5 × 32", "#fce8cc"),
        ((10.9, 1.65), 1.4, 1.1, "Dense(16, ReLU)\nTimeDistributed", "#fce8cc"),
        ((12.7, 1.65), 1.6, 1.1, "Dense(1)\nPM2.5 at t+1…t+5", "#fce8cc"),
        ((6.35, 3.45), 2.5, 0.9, "Dot attention\nquery sₜ; keys/values hᵢ\ncontext cₜ", "#e4f1df"),
    ]
    for xy, width, height, text, color in boxes:
        _box(ax, xy, width, height, text, color, fontsize=9.5)

    for start, end in [
        ((1.7, 2.2), (2.1, 2.2)),
        ((4.1, 2.2), (4.55, 2.2)),
        ((6.25, 2.2), (6.65, 2.2)),
        ((8.55, 2.2), (9.0, 2.2)),
        ((10.5, 2.2), (10.9, 2.2)),
        ((12.3, 2.2), (12.7, 2.2)),
        ((3.55, 2.75), (6.55, 3.45)),
        ((7.55, 2.75), (7.55, 3.45)),
        ((8.85, 3.9), (9.55, 2.75)),
    ]:
        _arrow(ax, start, end)

    ax.text(3.0, 1.15, "ENCODER", color="#285f8f", weight="bold", ha="center")
    ax.text(9.4, 1.15, "DECODER", color="#a45b00", weight="bold", ha="center")
    _save_diagram(fig, ax, out / "figure_02_task2_architecture.png", (0, 14.5), (0.7, 4.8))


def _cnn_output_shape():
    height, width = IMG_H, IMG_W
    channels = 1
    for filters, _, pool in CNN_BLOCKS:
        height //= pool[0]
        width //= pool[1]
        channels = filters
    return height, width, channels


def plot_task3_architecture(out, vocab_size):
    height, width, channels = _cnn_output_shape()
    encoder_steps = width
    flattened_features = height * channels
    fig, ax = plt.subplots(figsize=(16, 6))
    boxes = [
        ((0.2, 2.1), 1.55, 1.15, f"Text-line image\n{IMG_H} × {IMG_W} × 1", "#eeeeee"),
        ((2.15, 2.1), 2.35, 1.15, f"CNN: {sum(count for _, count, _ in CNN_BLOCKS)} × Conv3×3\nBN + ReLU; 4 max pools\n→ {height} × {width} × {channels}", "#dce9f5"),
        ((4.9, 2.1), 2.3, 1.15, f"Column-wise reshape\n+ Dense({DEC_UNITS})\n→ {encoder_steps} × {DEC_UNITS}", "#dce9f5"),
        ((7.6, 2.1), 2.1, 1.15, f"BiLSTM {ENC_UNITS} × 2\n→ {encoder_steps} × {2 * ENC_UNITS}", "#dce9f5"),
        ((10.15, 2.1), 2.15, 1.15, f"Decoder LSTM ({DEC_UNITS})\nEmbedding ({EMBED_DIM})\nquery sₜ", "#fce8cc"),
        ((12.75, 2.1), 2.0, 1.15, f"Dense tanh ({DEC_UNITS})\nDropout ({DROPOUT})\nSoftmax ({vocab_size})", "#fce8cc"),
        ((7.65, 0.35), 2.0, 0.85, f"Initial states\nconcat forward/backward\nh, c → {2 * ENC_UNITS}", "#dce9f5"),
        ((10.05, 4.15), 2.35, 1.0, "Bahdanau attention\nvᵀ tanh(Wq sₜ + Wk hᵢ)\n→ context cₜ", "#e4f1df"),
    ]
    for xy, box_width, box_height, text, color in boxes:
        _box(ax, xy, box_width, box_height, text, color, fontsize=9.2)

    for start, end in [
        ((1.75, 2.68), (2.15, 2.68)),
        ((4.5, 2.68), (4.9, 2.68)),
        ((7.2, 2.68), (7.6, 2.68)),
        ((9.7, 2.68), (10.15, 2.68)),
        ((12.3, 2.68), (12.75, 2.68)),
        ((8.65, 2.1), (8.65, 1.2)),
        ((9.65, 0.78), (10.65, 2.1)),
        ((9.7, 2.85), (10.05, 4.35)),
        ((11.15, 3.25), (11.15, 4.15)),
        ((12.4, 4.65), (13.05, 3.25)),
    ]:
        _arrow(ax, start, end)

    ax.text(5.85, 1.55, f"Flattened feature width: {flattened_features}", ha="center", fontsize=8.5)
    ax.text(8.65, 3.55, "ENCODER", color="#285f8f", weight="bold", ha="center")
    ax.text(11.25, 3.55, "DECODER", color="#a45b00", weight="bold", ha="center")
    ax.text(13.75, 1.65, "character probabilities\nuntil <eos>", ha="center", fontsize=9)
    _save_diagram(fig, ax, out / "figure_05_task3_architecture.png", (0, 15.1), (0, 5.5))


def load_htr_splits(data_dir):
    train_images, train_texts = load_split(data_dir, "train")
    test_images, test_texts = load_split(data_dir, "test")
    _, val_indices = split_train_val(len(train_images))
    split_names = np.array(["train"] * len(train_images) + ["test"] * len(test_images), dtype=object)
    split_names[val_indices] = "val"
    texts = train_texts + test_texts
    sizes = []
    for image_bytes, text in zip(train_images + test_images, texts):
        with Image.open(io.BytesIO(image_bytes)) as image:
            sizes.append((image.width, image.height, len(text)))
    frame = pd.DataFrame(sizes, columns=["width", "height", "characters"])
    frame["split"] = split_names
    return train_images, train_texts, test_images, test_texts, frame


def plot_htr_samples(out, train_images, train_texts, seed):
    indices = np.random.default_rng(seed).choice(len(train_images), size=min(6, len(train_images)), replace=False)
    fig, axes = plt.subplots(len(indices), 1, figsize=(12, 1.5 * len(indices)))
    axes = np.atleast_1d(axes)
    for ax, index in zip(axes, indices):
        image = Image.open(io.BytesIO(train_images[index])).convert("L")
        ax.imshow(image, cmap="gray", aspect="auto")
        ax.set_title(train_texts[index], fontsize=8, loc="left")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out / "figure_03_htr_samples.png", dpi=180)
    plt.close(fig)


def plot_htr_length_distribution(out, frame):
    fig, ax = plt.subplots(figsize=(8, 4))
    for split in ("train", "val", "test"):
        ax.hist(
            frame.loc[frame["split"] == split, "characters"],
            bins=50,
            alpha=0.5,
            density=True,
            label=split,
        )
    ax.set_xlabel("Characters per line")
    ax.set_ylabel("Density")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "figure_04_htr_text_lengths.png", dpi=180)
    plt.close(fig)


def plot_learning_curves(out, task3_dir):
    histories = [pd.read_csv(task3_dir / "history.csv")]
    finetune_history = task3_dir / "fine_tuning_history.csv"
    if finetune_history.exists():
        histories.append(pd.read_csv(finetune_history))

    offsets = np.cumsum([0] + [len(history) for history in histories[:-1]])
    history = pd.concat(histories, ignore_index=True)
    epochs = np.arange(1, len(history) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(epochs, history["loss"], marker="o", label="Training loss")
    axes[0].plot(epochs, history["val_loss"], marker="o", label="Validation loss")
    axes[0].set_ylabel("Masked cross-entropy")
    axes[1].plot(epochs, history["val_cer"], marker="o", color="tab:red", label="Validation CER")
    axes[1].plot(epochs, history["val_wer"], marker="o", color="tab:purple", label="Validation WER")
    axes[1].set_ylabel("Error rate")

    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.25)
        ax.legend()
        for offset, phase in zip(offsets, histories):
            rates = phase["learning_rate"].to_numpy()
            for index in range(1, len(rates)):
                if not np.isclose(rates[index], rates[index - 1]):
                    ax.axvline(offset + index + 1, color="gray", linestyle=":", linewidth=1)
    if len(histories) > 1:
        for ax in axes:
            ax.axvline(offsets[1] + 0.5, color="black", linestyle="--", linewidth=1, alpha=0.6)
        axes[1].text(
            offsets[1] + 0.7,
            axes[1].get_ylim()[1] * 0.92,
            "Fine-tuning",
            fontsize=8,
            va="top",
        )
    fig.tight_layout()
    fig.savefig(out / "figure_06_training_curves.png", dpi=180)
    plt.close(fig)


def plot_predictions_and_attention(
    out, task3_dir, test_images, test_texts, sample_count, seed
):
    vocab = load_vocab(task3_dir / "vocab.json")
    train_model, encoder_model, decoder_model = build_models(len(vocab), "bahdanau")
    train_model_path = task3_dir / "best.weights.h5"
    if not train_model_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {train_model_path}")
    train_model.load_weights(train_model_path)
    selected = np.random.default_rng(seed).choice(
        len(test_images), size=min(sample_count, len(test_images)), replace=False
    )
    selected_images = [test_images[index] for index in selected]
    selected_texts = [test_texts[index] for index in selected]
    batch = tf.stack([load_image(image) for image in selected_images])
    token_ids, attention = greedy_decode(encoder_model, decoder_model, batch, MAX_DECODE_LEN)
    predictions = [decode_ids(row, vocab) for row in token_ids]
    pictures = [Image.open(io.BytesIO(image)).convert("L") for image in selected_images]

    fig, axes = plt.subplots(len(selected), 1, figsize=(12, 1.7 * len(selected)))
    axes = np.atleast_1d(axes)
    for ax, picture, reference, prediction in zip(axes, pictures, selected_texts, predictions):
        ax.imshow(picture, cmap="gray", aspect="auto")
        ax.set_title(f"Ground truth: {reference}\nPrediction: {prediction}", fontsize=8, loc="left")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out / "figure_07_test_predictions.png", dpi=180)
    plt.close(fig)

    if attention is None:
        raise ValueError("Bahdanau decoder did not return attention weights.")
    row = list(token_ids[0])
    generated_count = row.index(EOS) if EOS in row else len(row)
    generated_count = max(1, min(generated_count, 60))
    chars = ["space" if vocab[token] == " " else vocab[token] for token in row[:generated_count]]
    steps = attention.shape[2]
    picture = 1.0 - batch[0, ..., 0].numpy()
    fig, (image_ax, attention_ax) = plt.subplots(
        2,
        1,
        figsize=(12, 2.2 + 0.18 * generated_count),
        sharex=True,
        gridspec_kw={"height_ratios": [1, max(generated_count / 10, 1.5)]},
    )
    image_ax.imshow(picture, cmap="gray", aspect="auto", extent=[0, steps, 1, 0])
    image_ax.set_yticks([])
    image_ax.set_title(f"Prediction: {predictions[0]}", fontsize=9, loc="left")
    attention_ax.imshow(
        attention[0, :generated_count],
        cmap="viridis",
        aspect="auto",
        extent=[0, steps, generated_count, 0],
    )
    attention_ax.set_yticks(np.arange(generated_count) + 0.5)
    attention_ax.set_yticklabels(chars, fontsize=7)
    attention_ax.set_xlabel("Horizontal position in image (encoder step)")
    attention_ax.set_ylabel("Generated character")
    fig.tight_layout()
    fig.savefig(out / "figure_08_attention.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Recreate the figures used in the project report.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--task2-output-dir", type=Path, default=Path("outputs/task2/figures"))
    parser.add_argument("--task3-output-dir", type=Path, default=Path("outputs/task3/figures"))
    parser.add_argument("--task3-model-dir", type=Path, default=Path("outputs/task3/bahdanau"))
    parser.add_argument("--samples", type=int, default=6)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--skip-pm25",
        action="store_true",
        help="Skip Figure 1 when the UCI dataset cannot be fetched; other figures are still generated.",
    )
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be >= 1")
    args.task2_output_dir.mkdir(parents=True, exist_ok=True)
    args.task3_output_dir.mkdir(parents=True, exist_ok=True)

    if args.skip_pm25:
        print("Skipping Figure 1 (PM2.5 split).")
    else:
        plot_pm25_split(args.task2_output_dir)
    plot_task2_architecture(args.task2_output_dir)

    train_images, train_texts, test_images, test_texts, frame = load_htr_splits(args.data_dir)
    plot_htr_samples(args.task3_output_dir, train_images, train_texts, args.seed)
    plot_htr_length_distribution(args.task3_output_dir, frame)
    plot_task3_architecture(
        args.task3_output_dir,
        len(load_vocab(args.task3_model_dir / "vocab.json")),
    )
    plot_learning_curves(args.task3_output_dir, args.task3_model_dir)
    plot_predictions_and_attention(
        args.task3_output_dir,
        args.task3_model_dir,
        test_images,
        test_texts,
        args.samples,
        args.seed,
    )
    print(f"Task 2 figures saved to {args.task2_output_dir}")
    print(f"Task 3 figures saved to {args.task3_output_dir}")


if __name__ == "__main__":
    main()
