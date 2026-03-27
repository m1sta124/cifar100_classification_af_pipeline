def get_s3_client():
    import boto3
    return boto3.client(
        "s3",
        endpoint_url="https://minio.minio.svc.cluster.local:443",
        aws_access_key_id="example",
        aws_secret_access_key="example3",
    )

def notify_telegram_on_model_complete(run_id: str, experiment_id: str, confusion_matrix_path: str = None):
    import os
    import requests
    import mlflow
    from mlflow.tracking import MlflowClient
    from datetime import datetime
    
    token = os.getenv("TELEGRAM_BOT_TOKEN", 'example')
    chat_id = os.getenv("TELEGRAM_CHAT_ID", 'example')

    if not token or not chat_id:
        print("Failed to notify. Token or chat_id is missing.")
        return

    client = MlflowClient()
    run = client.get_run(run_id)
    data = run.data
    params = data.params
    metrics = data.metrics
    tags = run.data.tags

    model_type = params.get("model", "unknown")
    epochs = params.get("epochs", "unknown")
    batch_size = params.get("batch_size", "unknown")
    lr = params.get("lr", "unknown")
    device = tags.get("device", "unknown")
    start_time = datetime.fromtimestamp(run.info.start_time / 1000.0).strftime("%Y-%m-%d %H:%M:%S")

    val_acc = float(metrics.get("val_accuracy", 0))
    val_f1 = float(metrics.get("val_f1_score", 0))

    run_url = f"{os.getenv('MLFLOW_UI_URL', 'http://mlflow-tracking.mlflow.svc.cluster.local:80')}/#/experiments/{experiment_id}/runs/{run_id}"
    public_url = f"{os.getenv('MLFLOW_UI_PUBLIC_URL', 'http://mlflow.ai.local')}/#/experiments/{experiment_id}/runs/{run_id}"
    
    # Сравнение с предыдущим запуском
    runs = client.search_runs(experiment_ids=[experiment_id], order_by=["start_time DESC"], max_results=5)
    compare_text = ""
    if len(runs) > 1:
        prev = runs[1].data.metrics
        prev_acc = float(prev.get("val_accuracy", 0))
        prev_f1 = float(prev.get("val_f1_score", 0))
        acc_diff = val_acc - prev_acc
        f1_diff = val_f1 - prev_f1
        compare_text = (
            f"🔁 *Δ Accuracy:* `{acc_diff:+.4f}`\n"
            f"🔁 *Δ F1-score:* `{f1_diff:+.4f}`"
        )

    
    caption = (
        f"✅ *Обучение модели завершено!*\n\n"
        f"🧠 *Model:* `{model_type}`\n"
        f"📅 *Timestamp:* `{start_time}`\n"
        f"🔢 *Epochs:* `{epochs}` | *Batch:* `{batch_size}` | *LR:* `{lr}`\n"
        f"🖥 *Device:* `{device}`\n\n"
        f"🎯 *Accuracy:* `{val_acc:.4f}`\n"
        f"📊 *F1-score:* `{val_f1:.4f}`\n"
        f"{compare_text}\n\n"
        f"[🔗 Открыть в MLflow]({public_url})\n"
        f"`Run ID: {run_id}`"
    )

    if confusion_matrix_path and os.path.exists(confusion_matrix_path):
        with open(confusion_matrix_path, "rb") as img:
            requests.post(
                f"https://api.telegram.org/bot{token}/sendPhoto",
                data={
                    "chat_id": chat_id,
                    "caption": caption,
                    "parse_mode": "Markdown"
                },
                files={"photo": img}
            )
    else:
        requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            data={
                "chat_id": chat_id,
                "text": caption,
                "parse_mode": "Markdown"
            }
        )