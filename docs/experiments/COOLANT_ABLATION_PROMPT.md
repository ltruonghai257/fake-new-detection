# Prompt: COOLANT ablation experiments từ notebook đã chạy được

Sao chép toàn bộ prompt dưới đây cho coding agent khi đã có môi trường training, dữ liệu HDF5 và checkpoint gốc. **Không gán số liệu từ prompt này vào slide; chỉ dùng kết quả thực tế được lưu sau khi chạy.**

---

## Vai trò và mục tiêu

Bạn là ML engineer. Tạo một notebook ablation **chạy được ngay** từ notebook đã train thành công:

`notebooks/pipeline/train-coolant-final-with-changes.ipynb`

Mục tiêu: so sánh **GatedMLP/SwiGLU với MLP thông thường**, có kiểm soát activation, vị trí thay thế và số tham số. Đồng thời bổ sung **text-only/image-only baseline trên cùng split** nếu có thể tái sử dụng dữ liệu HDF5 hiện tại.

Ưu tiên kết quả thực nghiệm đúng và có thể tái lập; không thay đổi pipeline demo hay production model.

## Sự thật đã xác nhận từ code — giữ nguyên

- Dùng cùng file split đã có:
  - `processed_data/hdf5/coolant_train.h5`
  - `processed_data/hdf5/coolant_dev.h5`
  - `processed_data/hdf5/coolant_test.h5`
- Không resample/resplit. Ghi rõ đường dẫn và, nếu có thể, SHA-256 của 3 file split.
- `CONFIG["model"]["variant"] = "ResNetCOOLANT"`.
- `CONFIG["training"]["seed"] = 42`; batch size 32; grad accumulation 2; AdaBelief; LR `1e-3`; weight decay `1e-5`.
- Dataloader: `src.preprocessing.coolant.pair_dataset.create_coolant_dataloaders`.
- Training utilities: `make_coolant_pairs`, `make_detection_batch`, `soft_cross_entropy`.
- Model: `ResNetCOOLANT.from_config(CONFIG["model"], device=str(DEVICE))`.
- GatedMLP hiện tại ở `src/models/coolant_official.py:35`:
  `F.silu(gate_proj(x)) * up_proj(x)`, rồi `down_proj`; không bias, có dropout tùy config.
- `src/models/resnet_coolant.py` import `GatedMLP` từ `coolant_official` và patch các projection dựa vào `isinstance(proj, GatedMLP)`.
- Chọn checkpoint bằng **dev**, không chọn bằng test. Chỉ evaluate test sau khi chốt epoch/model từ dev.
- Notebook gốc có cell train tạm thời chạy `range(64, 79)` và các dòng khởi tạo history bị comment. **Không sao chép phần tạm này.** Experiment mới phải khởi tạo training sạch và in rõ `start_epoch=0`, `max_epochs`, seed, device.

## Nguyên tắc bắt buộc

1. **Không sửa notebook gốc hoặc model production.** Tạo `notebooks/pipeline/08_coolant_gated_mlp_ablations.ipynb` và, nếu cần, một module helper riêng dưới `src/models/ablations/`.
2. Không dùng test để chọn threshold, epoch, hyperparameter hay variant.
3. Giữ nguyên mọi cấu hình không thuộc ablation giữa các run: split, preprocessing, negative generation, optimizer, scheduler, effective batch, epochs, early stopping, seed và evaluation code.
4. Đánh dấu rõ `planned` / `running` / `completed` / `failed`. Không ghi metric dự kiến hoặc lấy metric của run khác.
5. Resume phải chứa đủ model, optimizer, scheduler, epoch, history, config, seed và RNG states; không ghi đè checkpoint giữa các variant.
6. Nếu không có GPU/dữ liệu trong phiên làm việc, chỉ smoke test bằng dữ liệu nhỏ và báo rõ **chưa train**. Không bịa kết quả.

## Phần A — Ablation GatedMLP ưu tiên chạy trước

Trước khi implement, in danh sách các module `GatedMLP` và vị trí của chúng bằng `named_modules()`. Ghi vào artifact `model_inventory.json`: tên module, in/out/hidden dims, số tham số, vai trò.

Tạo các variant sau:

### A1. `gated_swiglu_all`

- Baseline kiến trúc của notebook gốc.
- Dùng GatedMLP hiện tại tại **tất cả vị trí đang có GatedMLP**.
- Đây là run tham chiếu; nếu đã có checkpoint gốc tương thích 100% config, có thể đánh giá lại checkpoint gốc thay vì train lại, nhưng phải ghi rõ `reused_checkpoint` và kiểm chứng config/hash/split.

### A2. `plain_relu_all_parameter_matched`

- Thay mọi GatedMLP bằng MLP `Linear -> ReLU -> Dropout -> Linear` với cùng in/out dims.
- **Điều chỉnh hidden dimension để tổng số tham số xấp xỉ baseline**, không mặc định giữ cùng hidden dim.
- GatedMLP không bias có chi phí `2 * in * hidden_gated + hidden_gated * out` cho hai nhánh input projection và một output projection.
- Plain MLP có bias: `in * hidden_plain + hidden_plain + hidden_plain * out + out`.
- Chọn `hidden_plain` theo công thức trên để chênh lệch tham số nhỏ nhất; ghi số tham số trước/sau và % chênh lệch.
- Nếu projection chỉ có một nhánh input trong implementation thật, tính theo implementation thật, không áp công thức hai nhánh.

### A3. `plain_silu_all_parameter_matched`

- Giống A2 nhưng activation là SiLU.
- Mục đích: tách ảnh hưởng **gating** khỏi ảnh hưởng **ReLU → SiLU**.

### A4. `plain_relu_per_position`

- Với **mỗi vị trí GatedMLP** trong inventory, tạo một run chỉ thay vị trí đó bằng plain ReLU parameter-matched; giữ các vị trí khác dùng GatedMLP.
- Đặt tên theo module path, ví dụ `plain_relu_only__clip_module__text_projection`.
- Nếu quá nhiều vị trí cho thời gian hiện có, chạy các vị trí CLIP text/image projection trước; đánh dấu phần còn lại là `planned`, không kết luận đủ ablation.

### Smoke test bắt buộc trước full run

- Chạy forward/backward 1 batch cho mỗi loại module thay thế.
- Kiểm tra shape, finite loss, parameter count, `named_modules()`, optimizer có nhận đúng tham số.
- Kiểm tra checkpoint save/reload `strict=True` cho chính variant đó.
- Không patch sai nhánh chỉ vì kiểm tra `isinstance(proj, GatedMLP)` từ class gốc.

## Phần B — Text-only / image-only baselines trên cùng split

Chỉ implement sau khi A1–A3 chạy ổn. Không gọi zeroing ảnh/text trong COOLANT là baseline độc lập.

### B1. `phobert_mlp_text_only`

- Dùng `caption_features` đã lưu trong cùng HDF5.
- Vì đây là embedding đã trích xuất, gọi đúng là **text-embedding + MLP**, không gọi là fine-tuned PhoBERT nếu không load/fine-tune PhoBERT.
- Pool theo một chiến lược cố định, rồi MLP classifier. Nếu HDF5 không có attention mask, ghi rõ hạn chế của mean pooling.
- Nếu cần PhoBERT thật, phải có raw text và cùng article-level split; nếu thiếu dữ liệu thì dừng ở text-embedding baseline và ghi rõ.

### B2. `resnet_mlp_image_only`

- Dùng `image_features` 2048-d trong cùng HDF5, thêm MLP classifier.
- Đây là **ResNet-feature + MLP**, không phải fine-tuned ResNet50.

### Nhãn và metric cho baselines

- Kiểm tra cách `make_detection_batch` tạo nhãn và negative examples. Không gán nhãn mặc định từ index nếu chưa đọc code.
- Baselines phải so trên **cùng task, cùng danh sách mẫu/negative examples, cùng nhãn** với COOLANT. Nếu COOLANT evaluate theo cặp matched/mismatched nhưng bài toán slide là đúng/sai phát biểu, tách hai bảng kết quả và nói rõ không được so trực tiếp.
- Nếu không xây được cùng evaluation set một cách chặt chẽ, báo `blocked` và giải thích thiếu gì; không đưa baseline tự chế làm bằng chứng.

## Phần C — Seeds và thống kê

- Chạy tối thiểu A1, A2, A3 với seeds `[42, 43, 44]` nếu tài nguyên cho phép.
- Nếu chỉ kịp seed 42: ghi rõ **1 seed**, không dùng `mean ± std` hay tuyên bố ý nghĩa thống kê.
- Với ≥3 seed hoàn chỉnh: báo cáo mean ± std của test metric sau khi chọn checkpoint trên dev độc lập cho từng run.
- Nếu thêm bootstrap CI, bootstrap trên **tập test prediction đã cố định**, không dùng bootstrap để chọn model.

## Artifacts bắt buộc

Lưu dưới `artifacts/ablations/<experiment_name>/<variant>/seed_<seed>/`:

1. `config.json` — config đầy đủ, resolved paths, code commit hash.
2. `model_inventory.json` — vị trí thay thế và parameter counts.
3. `history.jsonl` — train/dev loss, accuracy, macro-F1 mỗi epoch.
4. `best_model.pth` — chọn bằng dev metric đã khai báo trước.
5. `test_metrics.json` — accuracy, macro-F1, precision/recall từng lớp, confusion matrix.
6. `predictions.parquet` hoặc `.csv` — sample ID, true label, predicted label, probabilities; không ghi ảnh lớn.
7. `status.json` — trạng thái, seed, start/end time, device, lỗi nếu có.
8. `summary.csv` ở thư mục gốc experiment — một dòng mỗi run thật sự hoàn thành.

Notebook phải in bảng cuối chỉ từ các artifact thật. Chưa chạy thì để `N/A`, không điền số mẫu.

## Kế hoạch chạy gấp

1. Đọc lại toàn bộ notebook gốc và source model/dataloader.
2. Tạo notebook ablation mới; giữ nguyên setup đã chứng minh được.
3. Smoke test A1, A2, A3 và một per-position variant.
4. Chạy A1, A2, A3 seed 42 trước; lưu artifact sau mỗi epoch/run.
5. Nếu còn thời gian, thêm seed 43, 44 rồi per-position.
6. Chạy B1/B2 chỉ khi bảo đảm cùng task và cùng evaluation samples.
7. Trả về danh sách run completed/failed, đường dẫn `summary.csv`, và câu kết luận giới hạn trong kết quả đo được.

## Tiêu chí nghiệm thu

- Có notebook mới, không ghi đè notebook gốc.
- Chạy `Run All` từ môi trường đã có dữ liệu không cần sửa thủ công ngoài `CONFIG`.
- Mỗi variant có cấu hình riêng, checkpoint riêng, log riêng.
- Có A2/A3 parameter-matched và ít nhất một per-position ablation rõ ràng.
- Không có metric không có artifact; không có tuyên bố “lọc nhiễu”, “cải thiện do gating” nếu chưa có bằng chứng thực nghiệm.

Bắt đầu bằng việc liệt kê các GatedMLP trong model và đề xuất diff tối thiểu. Sau đó implement notebook và chạy smoke test, không full train trước khi smoke test pass.
