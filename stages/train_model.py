def train_and_log_model():
    import subprocess, sys
    subprocess.check_call([sys.executable, "-m", "pip", "install",
        "torch", "torchvision", "mlflow", "boto3", "scikit-learn", "matplotlib"
    ])

    import os
    import boto3
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, random_split
    from torchvision import datasets, transforms
    from torchvision.models import resnet18, ResNet18_Weights
    import mlflow.pytorch
    import numpy as np
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay
    import matplotlib.pyplot as plt
    from cifar10_classification.stages.utils import notify_telegram_on_model_complete

    # TODO Поправить логирование
    print("Starting model training...")
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"Device count: {torch.cuda.device_count()}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Настройки
    endpoint_url = "https://minio.minio.svc.cluster.local:443"
    bucket = "data"
    prefix = "cifar100/"
    local_data_path = "/tmp/cifar100"
    EPOCHS = 100
    PATIENCE = 20
    BATCH_SIZE = 256

    print("Creating local dir...")
    os.makedirs(local_data_path, exist_ok=True)
    
    print("Connecting to S3...")
    s3 = boto3.client("s3", endpoint_url=endpoint_url,
        aws_access_key_id="example",
        aws_secret_access_key="example",
        verify=False)

    print("Downloading dataset from S3...")
    objects = s3.list_objects_v2(Bucket=bucket, Prefix=prefix).get("Contents", [])
    for obj in objects:
        key = obj["Key"]
        rel_path = os.path.relpath(key, prefix)
        full_path = os.path.join(local_data_path, rel_path)
        os.makedirs(os.path.dirname(full_path), exist_ok=True)
        s3.download_file(bucket, key, full_path)
    print(f"Downloaded {len(objects)} files")

    print("Preparing data...")
    # transform = transforms.Compose([
    #     transforms.Resize(224),
    #     transforms.ToTensor(),
    #     transforms.Normalize((0.4914, 0.4822, 0.4465), 
    #                          (0.2023, 0.1994, 0.2010))
    # ])
    transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), 
                            (0.2023, 0.1994, 0.2010))
    ])

    dataset = datasets.CIFAR100(root=local_data_path, train=True, download=False, transform=transform)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    print("Model initialization...")
    weights = ResNet18_Weights.DEFAULT
    model = resnet18(weights=weights)
    model.fc = torch.nn.Linear(model.fc.in_features, 100)
    model = model.to(device)
    # optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
    optimizer = optim.SGD(model.parameters(), lr=0.015, momentum=0.9, weight_decay=5e-4)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    # scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    input_example = torch.randn(1, 3, 224, 224).numpy()

    mlflow.set_tracking_uri("http://mlflow-tracking.mlflow.svc.cluster.local:80")
    mlflow.set_experiment("cifar100_classification")

    best_val_loss = float("inf")
    counter = 0

    print("Training...")
    scaler = torch.cuda.amp.GradScaler()
    with mlflow.start_run():
        for epoch in range(EPOCHS):
            print(f"\nEpoch {epoch + 1}/{EPOCHS}")
            model.train()
            total_loss = 0
            for images, labels in train_loader:
                images, labels = images.to(device), labels.to(device)
                optimizer.zero_grad()
                
                # Блок AMP
                with torch.cuda.amp.autocast():
                    outputs = model(images)
                    loss = criterion(outputs, labels)

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                
                total_loss += loss.item()
            scheduler.step()
            print(f"Epoch {epoch + 1} complete. Total train loss: {total_loss:.4f}")
            mlflow.log_metric("train_loss", total_loss, step=epoch)

            print("Validating...")
            model.eval()
            all_preds, all_labels = [], []
            val_loss = 0.0
            with torch.no_grad():
                for images, labels in val_loader:
                    images, labels = images.to(device), labels.to(device)
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                    val_loss += loss.item()
                    preds = outputs.argmax(dim=1)
                    all_preds.extend(preds.cpu().numpy())
                    all_labels.extend(labels.cpu().numpy())

            acc = accuracy_score(all_labels, all_preds)
            prec = precision_score(all_labels, all_preds, average="macro")
            rec = recall_score(all_labels, all_preds, average="macro")
            f1 = f1_score(all_labels, all_preds, average="macro")

            print(f"val_loss={val_loss:.4f}, acc={acc:.4f}, f1={f1:.4f}")
            mlflow.log_metric("val_loss", val_loss, step=epoch)
            mlflow.log_metric("val_accuracy", acc, step=epoch)
            mlflow.log_metric("val_precision", prec, step=epoch)
            mlflow.log_metric("val_recall", rec, step=epoch)
            mlflow.log_metric("val_f1_score", f1, step=epoch)

            if val_loss < best_val_loss:
                print("New model is better then previous one according to val_loss!")
                best_val_loss = val_loss
                counter = 0
            else:
                counter += 1
                if counter >= PATIENCE:
                    print(f"Early stopping on epoch {epoch + 1}")
                    break

        print("Logging final metrics and artifacts...")
        mlflow.log_param("dataset", "cifar100")
        mlflow.log_param("epochs", epoch + 1)
        mlflow.log_param("lr", 0.001)
        mlflow.log_param("model", "ResNet18")
        mlflow.log_param("batch_size", BATCH_SIZE)
        mlflow.log_param("early_stopping_patience", PATIENCE)
        mlflow.set_tag("device", device.type)

        cm = confusion_matrix(all_labels, all_preds)
        plt.figure(figsize=(64, 64))
        disp = ConfusionMatrixDisplay(cm)
        disp.plot()
        plt.savefig("/tmp/confusion_matrix.png")
        mlflow.log_artifact("/tmp/confusion_matrix.png")

        save_path = "/tmp/pytorch_model"
        mlflow.pytorch.save_model(model, save_path, input_example=input_example)
        mlflow.log_artifacts(save_path, artifact_path="model")

        metrics_history = []
        metrics_history.append({
            "epoch": epoch + 1,
            "train_loss": total_loss,
            "val_loss": val_loss,
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1_score": f1
        })

        import pandas as pd
        df_metrics = pd.DataFrame(metrics_history)
        csv_path = "/tmp/metrics.csv"
        df_metrics.to_csv(csv_path, index=False)
        mlflow.log_artifact(csv_path)

        print("Sending Telegram notification...")
        notify_telegram_on_model_complete(
            run_id=mlflow.active_run().info.run_id,
            experiment_id=mlflow.active_run().info.experiment_id,
            confusion_matrix_path="/tmp/confusion_matrix.png"
        )

if __name__ == "__main__":
    train_and_log_model()