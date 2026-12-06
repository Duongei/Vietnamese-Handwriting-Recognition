import argparse
from pathlib import Path

IMG_H, IMG_W = 64, 1024

MAX_LEN = 160
MAX_DECODE_LEN = 200

VARIANTS = ["multihead", "luong", "bahdanau", "none"]
NUM_HEADS = 4
EMBED_DIM = 128
ENC_UNITS = 128
DEC_UNITS = 256
DROPOUT = 0.2

VAL_RATIO = 0.1
SEED = 42
LEARNING_RATE = 1e-3
CLIPNORM = 5.0
PATIENCE = 10
LR_PATIENCE = 2
CER_SAMPLES = 512


def get_parser():
    """Tham số dòng lệnh dùng chung cho mọi script."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True, help="Thư mục chứa train-*.parquet và test-*.parquet")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--variant", choices=VARIANTS, default="bahdanau")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--limit", type=int, default=0, help="Chỉ lấy N mẫu mỗi tập để chạy thử, 0 = dùng hết")
    return parser


def run_dir(args):
    path = Path(args.output_dir) / args.variant
    path.mkdir(parents=True, exist_ok=True)
    return path
