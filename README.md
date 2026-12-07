# Final Project: Task 2 and Task 3

The project contains the forecasting and handwriting-recognition models reported in the final assignment.

## Architectures

| Task | Model | Comparison |
| --- | --- | --- |
| PM2.5 forecasting | GRU encoder (16) → GRU decoder (16) → optional dot-product attention → Dense(16, ReLU) → Dense(1) | GRU without attention; persistence forecast |
| Handwriting recognition | 6 Conv3×3 + BN/ReLU → BiLSTM encoder (2 × 128) → LSTM decoder (256) → Bahdanau attention → Dense(256, tanh) → character softmax (404) | Same network without attention |

Task 2 uses 12 hourly steps with 11 features to predict the next five PM2.5 values. Task 3 uses 64 × 1024 grayscale line images and a 404-token output vocabulary. `model.py` exposes only the Bahdanau model and its no-attention control.

## Run

Install dependencies with `pip install -r requirements.txt`. The VietHTR-Line Parquet files should be in `data/`.

Train and evaluate the Task 3 model (outputs go to `outputs/task3/bahdanau/` by default):

```bash
python3 train.py --data-dir data --variant bahdanau --seed 42
python3 test.py --data-dir data --variant bahdanau
```

Train the no-attention control with `--variant none`; its outputs go to `outputs/task3/none/`. Training selects checkpoints by CER on a fixed 512-line validation sample; final validation metrics are computed over the full validation split.

Train and evaluate both Task 2 variants on three seeds:

```bash
python3 task2_seq2seq.py --attention dot none --evaluate-test
```

The comparison uses the same GRU encoder-decoder with and without dot attention, plus persistence as a non-neural baseline. This command fetches the Beijing PM2.5 dataset (UCI dataset 381) and needs an Internet connection on first use.

## Reported comparisons

Task 2 metrics are pooled over the five forecast horizons. Both GRU variants are reported as mean ± standard deviation over three seeds; persistence is a fixed baseline. Task 2 artifacts are stored under `outputs/task2/`, separately from Task 3.

| Metric | GRU + dot attention | GRU without attention | Persistence |
| --- | ---: | ---: | ---: |
| R² / NSE | 0.8283 ± 0.0026 | 0.8229 ± 0.0076 | 0.7723 |
| MAE (µg/m³) | 20.32 ± 0.37 | 20.53 ± 0.76 | 22.00 |
| RMSE (µg/m³) | 32.52 ± 0.24 | 33.02 ± 0.72 | 37.45 |

Task 3 is evaluated with greedy decoding. Each model was trained once with seed 42.

| Model | Validation CER | Validation WER | Test CER | Test WER | Test line accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Bahdanau attention | 4.79% | 12.79% | 4.82% | 12.58% | 38.1% |
| No attention | 76.55% | 100.13% | 76.21% | 100.04% | 0.0% |

Regenerate these comparison tables with `python3 compare.py`. When all evaluation metrics are present under `outputs/task2/` and `outputs/task3/`, the script refreshes the tables from them; otherwise, it uses the tracked snapshots in `results/task2/` and `results/task3/`.

All generated files are grouped by task: `outputs/task2/` contains the GRU-dot, GRU-no-attention and persistence results plus Task 2 figures; `outputs/task3/` contains the Bahdanau and no-attention results plus Task 3 figures.

## Recreate report figures

```bash
python3 report_figures.py --data-dir data
```

Task 2 figures are saved to `outputs/task2/figures/`; Task 3 figures are saved to `outputs/task3/figures/`. The PM2.5 split plot fetches the UCI data; use `--skip-pm25` to regenerate the other figures offline.
