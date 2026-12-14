# Kết quả chạy MLOps local — 11/12/2026

Đã đối chiếu báo cáo và log chạy Docker: `run-stack-retry.log`.

Các snapshot có thể kiểm tra trong repo: [`evidence/evaluation.json`](evidence/evaluation.json) và [`evidence/stack_verification.json`](evidence/stack_verification.json).

## Pipeline đã chạy

CSV thật → PySpark → split 4930/1056/1057 → CV/training → evaluation → MLflow Registry → FastAPI HTTP → monitoring.

MLflow: `telco-churn`, version **1**, alias **champion**. Model: **Gradient Boosting**, threshold **0.33**.

## Benchmark

CV PR-AUC là average precision trung bình 3 folds trên train. Các cột validation dùng cùng 1.056 khách hàng; ngưỡng được chọn theo F1 trên validation.

| Model | CV PR-AUC | Val PR-AUC | Val ROC-AUC | Val precision | Val recall | Val F1 |
|---|---:|---:|---:|---:|---:|---:|
| dummy | 0.2653 | 0.2652 | 0.5000 | 0.2652 | 1.0000 | 0.4192 |
| logistic_regression | 0.6544 | 0.6300 | 0.8456 | 0.5055 | 0.8250 | 0.6269 |
| decision_tree | 0.5897 | 0.6016 | 0.8281 | 0.5541 | 0.7321 | 0.6308 |
| random_forest | 0.6602 | 0.6322 | 0.8402 | 0.5328 | 0.7821 | 0.6339 |
| gaussian_nb | 0.6134 | 0.5816 | 0.8085 | 0.4744 | 0.8286 | 0.6034 |
| knn | 0.5558 | 0.5591 | 0.8179 | 0.5380 | 0.7071 | 0.6111 |
| adaboost | 0.6561 | 0.6372 | 0.8435 | 0.5064 | 0.8536 | 0.6356 |
| gradient_boosting | 0.6644 | 0.6501 | 0.8511 | 0.5558 | 0.7821 | 0.6499 |
| xgboost | 0.6684 | 0.6479 | 0.8489 | 0.5308 | 0.8321 | 0.6481 |

## Held-out test của model đã chọn

| Metric | Giá trị |
|---|---:|
| pr_auc | 0.6629 |
| roc_auc | 0.8379 |
| brier | 0.1382 |
| precision | 0.5652 |
| recall | 0.6940 |
| f1 | 0.6230 |
| tn | 626 |
| fp | 150 |
| fn | 86 |
| tp | 195 |

## Bằng chứng kiểm thử

- HTTP replay 300 khách hàng thuộc test; xác suất API khớp model load trực tiếp từ Registry.
- Version API khớp version 1 trong Registry; input sai và batch ngoài giới hạn trả HTTP 422.
- Prometheus scrape API thành công; histogram latency được xuất.
- API, MLflow, Streamlit, Prometheus, Grafana đều trả health thành công.
- 6 tests trong Docker pass: split, feature handling, schema, candidate pipelines, metrics và Streamlit render.
- Evidently xuất `reports/drift_observed.html` và `reports/drift_simulated.html`.
- SHAP xuất `reports/shap/beeswarm.png` và `reports/shap/waterfall.png`.

Giới hạn xác minh: Streamlit đã kiểm tra health và render; chưa tự động thao tác trình duyệt để submit form. Drift dùng replay dữ liệu test, không phải traffic sản xuất. Chưa có video demo, kiểm thử rollback hoặc tự động retraining.

## Mở demo

- Streamlit: http://localhost:8501
- API: http://localhost:8000/docs
- MLflow: http://localhost:5000
- Grafana: http://localhost:3000
- Prometheus: http://localhost:9090

Chạy lại toàn bộ: `sh scripts/run_stack.sh`. Khởi động các service đã build: `docker compose up -d mlflow api ui prometheus grafana`.
