import json
from pathlib import Path

import keras
import numpy as np

from config import CER_SAMPLES, CLIPNORM, LEARNING_RATE, LR_PATIENCE, MAX_DECODE_LEN, PATIENCE, SEED, get_parser, run_dir
from data import build_vocab, encode_texts, load_train_val, make_dataset, make_image_dataset
from model import build_models, masked_accuracy, masked_loss, predict_texts
from test import save_results, scores


def main():
    parser = get_parser()
    parser.add_argument(
        "--epochs", type=int, default=1000,
        help="Maximum epochs; early stopping ends training after validation CER plateaus",
    )
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument(
        "--initial-weights", type=Path,
        help="Optional weights to continue fine-tuning from",
    )
    parser.add_argument(
        "--steps-per-execution", type=int, default=16,
        help="Số batch chạy liền trong mỗi lần gọi Python; giảm overhead mà không đổi model/loss",
    )
    parser.add_argument("--mixed-precision", action="store_true", help="Dùng float16 trên GPU, nhanh hơn trên T4")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    if args.steps_per_execution < 1:
        parser.error("--steps-per-execution phải >= 1")
    if args.epochs < 1 or args.learning_rate <= 0:
        parser.error("--epochs phải >= 1 và --learning-rate phải > 0")
    folder = run_dir(args)
    keras.utils.set_random_seed(args.seed)
    if args.mixed_precision:
        keras.mixed_precision.set_global_policy("mixed_float16")

    (train_imgs, train_texts), (val_imgs, val_texts) = load_train_val(args.data_dir, args.limit)
    vocab = build_vocab(train_texts, Path(args.output_dir) / "vocab.json")
    print("Số ảnh train / val:", len(train_imgs), len(val_imgs), "| số token:", len(vocab))
    train_ds = make_dataset(
        train_imgs, encode_texts(train_texts, vocab), args.batch_size, training=True, seed=args.seed
    )
    model, encoder, decoder = build_models(len(vocab), args.variant)
    model.compile(
        optimizer=keras.optimizers.Adam(args.learning_rate, clipnorm=CLIPNORM),
        loss=masked_loss,
        metrics=[masked_accuracy],
        steps_per_execution=args.steps_per_execution,
    )
    model.summary()
    if args.initial_weights:
        model.load_weights(args.initial_weights)

    cer_indices = np.random.default_rng(SEED).choice(
        len(val_imgs), size=min(CER_SAMPLES, len(val_imgs)), replace=False
    )
    cer_val_imgs = [val_imgs[i] for i in cer_indices]
    cer_val_texts = [val_texts[i] for i in cer_indices]
    cer_val_ds = make_dataset(
        cer_val_imgs, encode_texts(cer_val_texts, vocab), args.batch_size
    )
    cer_images = make_image_dataset(cer_val_imgs, 64).cache()

    def val_cer(epoch, logs):
        preds = predict_texts(encoder, decoder, cer_images, vocab, MAX_DECODE_LEN)
        result = scores(cer_val_texts, preds)
        logs["val_cer"], logs["val_wer"] = result["cer"], result["wer"]
        print(f"  val_cer={result['cer']:.4f}  nhãn: {cer_val_texts[0]}  |  đoán: {preds[0]}")

    weights = str(folder / "best.weights.h5")
    callbacks = [
        keras.callbacks.LambdaCallback(on_epoch_end=val_cer),
        keras.callbacks.ModelCheckpoint(weights, monitor="val_cer", mode="min", save_best_only=True,
                                        save_weights_only=True),
        keras.callbacks.EarlyStopping(monitor="val_cer", mode="min", patience=PATIENCE),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=LR_PATIENCE, min_lr=1e-6),
        keras.callbacks.CSVLogger(str(folder / "history.csv")),
    ]
    history = model.fit(
        train_ds, validation_data=cer_val_ds, epochs=args.epochs,
        callbacks=callbacks, verbose=2,
    )
    (folder / "training_config.json").write_text(
        json.dumps({
            "seed": args.seed,
            "max_epochs": args.epochs,
            "epochs_completed": len(history.history["loss"]),
            "early_stopping_patience": PATIENCE,
            "initial_learning_rate": args.learning_rate,
            "initial_weights": (
                str(args.initial_weights) if args.initial_weights else None
            ),
            "best_epoch": int(np.argmin(history.history["val_cer"])) + 1,
        }, indent=2),
        encoding="utf-8",
    )

    model.load_weights(weights)
    preds = predict_texts(encoder, decoder, make_image_dataset(val_imgs, 64), vocab, MAX_DECODE_LEN)
    save_results(folder, "val", val_texts, preds)


if __name__ == "__main__":
    main()
