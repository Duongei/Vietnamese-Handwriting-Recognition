# Final Project: Task 2 và Task 3

Project triển khai Task 2 (dự báo chuỗi thời gian) và Task 3 (nhận dạng chữ viết tay).

## Kiến trúc tốt nhất

- **Task 2:** GRU Encoder–Decoder với dot-product cross-attention, dự báo 5 giá trị `pm2.5` tiếp theo từ 12 bước lịch sử. Kiến trúc được chọn theo pooled validation RMSE.
- **Task 3:** CNN kiểu VGG trích xuất đặc trưng ảnh, BiLSTM encoder, LSTM decoder và additive Bahdanau cross-attention. Decoder dùng trạng thái hiện tại làm query và đặc trưng encoder làm key/value. Kiến trúc được chọn theo validation CER.

Trong [model.py](model.py), `build_models` mặc định dùng Bahdanau. Các biến thể attention khác vẫn được giữ để đọc/đánh giá checkpoint cũ; lệnh train và test mặc định dùng kiến trúc tốt nhất.

## Task 2: Dự báo chuỗi thời gian

[`task2_seq2seq.py`](task2_seq2seq.py) tải Beijing PM2.5 từ UCI bằng `ucimlrepo` (dataset ID 381; cần Internet ở lần chạy đầu). Chạy mô hình tốt nhất trên ba seed:

```bash
python3 task2_seq2seq.py --evaluate-test
```

Kết quả gồm R², NSE, MAE và RMSE theo từng horizon và dữ liệu gộp. Checkpoint và history được lưu trong `outputs/task2/gru_dot/seed_<seed>/`.

## Task 3: Nhận dạng chữ viết tay

Dataset [VietHTR-Line](https://huggingface.co/datasets/5CD-AI/VietHTR-Line) cần có trong `data/`.

```bash
pip install -r requirements.txt
python3 train.py --data-dir data --variant bahdanau --seed 42
python3 test.py --data-dir data --variant bahdanau --output-dir outputs/task3_best_model
```

Training mặc định dừng sau 10 epoch liên tiếp không có CER validation tốt hơn (tối đa 1.000 epoch). Để tiếp tục fine-tune từ một checkpoint, thêm `--initial-weights <checkpoint>` và `--learning-rate <rate>`. Checkpoint được chọn theo CER trên tập validation cố định 512 dòng; CER cuối cùng được tính lại trên toàn bộ validation.

Để chạy baseline không attention đã có trong code:

```bash
python3 test.py --data-dir data --variant none
```

Có thể train độc lập ba seed bằng cách đặt `--output-dir` riêng cho mỗi seed:

```bash
for seed in 42 123 2025; do
    python3 train.py --data-dir data --variant bahdanau --seed "$seed" --output-dir "outputs/seeds/seed_$seed"
done
python3 test.py --data-dir data --variant bahdanau --seeds 42 123 2025 --output-dir outputs/seeds
```

## Kết quả hiện có

- **Task 2:** GRU + dot attention. Test mean ± std của ba seed: R²/NSE `0,8281 ± 0,0023`, MAE `20,31 ± 0,34`, RMSE `32,54 ± 0,22`.
- **Task 3:** Bahdanau, seed 42, fine-tuned từ checkpoint tốt nhất trước đó. Trên 5.925 dòng validation: CER `4,79%`, WER `12,79%`. Trên 1.000 dòng test: CER `4,82%`, WER `12,58%`, line accuracy `38,1%`. Lượt fine-tune được dừng theo yêu cầu sau 12 epoch; checkpoint tốt nhất là epoch 4. Model, vocabulary, history và metrics được lưu trong `outputs/task3_best_model/`.

Baseline Task 3 không attention có checkpoint và metrics đã lưu: validation CER `76,55%`, WER `100,13%`; test CER `76,21%`, WER `100,04%`. Đây là kết quả của một checkpoint, không phải mean của ba seed.

Task 2 báo cáo R², NSE, MAE và RMSE. Task 3 báo cáo CER, WER và line accuracy; các metric bổ sung trên độ dài chuỗi không đo độ đúng ký tự.
