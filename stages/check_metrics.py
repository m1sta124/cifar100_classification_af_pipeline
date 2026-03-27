def check_mlflow_metrics(min_accuracy=0.5, max_loss=100.0, min_f1=0.5):
    import subprocess, sys
    subprocess.check_call([sys.executable, "-m", "pip", "install",
        "mlflow"
    ])

    import mlflow

    mlflow.set_tracking_uri("http://mlflow-tracking.mlflow.svc.cluster.local:80")
    client = mlflow.tracking.MlflowClient()
    experiment = client.get_experiment_by_name("cifar100_classification")
    run = client.search_runs(experiment.experiment_id, order_by=["start_time desc"])[0]

    metrics = client.get_run(run.info.run_id).data.metrics
    acc = metrics.get("val_accuracy", 0)
    loss = metrics.get("val_loss", 10)
    f1 = metrics.get("val_f1_score", 0)

    print(f"[check_metrics] val_accuracy={acc}, val_loss={loss}, val_f1_score={f1}")
    print(f"[thresholds] accuracy>={min_accuracy}, loss<={max_loss}, f1>={min_f1}")

    if acc >= min_accuracy and loss <= max_loss and f1 >= min_f1:
        return "infer_model"
    else:
        return "skip_infer"
