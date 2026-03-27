def infer_with_gradio():
    import subprocess, sys
    subprocess.check_call([sys.executable, "-m", "pip", "install",
        "torch", "torchvision", "mlflow", "gradio", "pillow"
    ])

    import torch
    import torchvision.transforms as transforms
    import mlflow.pytorch
    import gradio as gr
    from PIL import Image
    from torchvision.datasets import CIFAR100
    from mlflow.tracking import MlflowClient

    LABELS = CIFAR100(root="/tmp/cifar100", train=False, download=True).classes
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    mlflow.set_tracking_uri("http://mlflow-tracking.mlflow.svc.cluster.local:80")
    client = MlflowClient()

    experiment = client.get_experiment_by_name("cifar100_classification")
    run = client.search_runs(experiment.experiment_id, order_by=["start_time desc"])[0]

    model_uri = f"runs:/{run.info.run_id}/model"
    model = mlflow.pytorch.load_model(model_uri)

    model.to(device)
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2023, 0.1994, 0.2010))
    ])

    def predict(image):
        image = image.convert("RGB")
        tensor = transform(image).unsqueeze(0).to(device)
        with torch.no_grad():
            output = model(tensor)
            probs = torch.nn.functional.softmax(output, dim=1)
            return {LABELS[i]: float(probs[0][i]) for i in probs[0].topk(5).indices}

    ui = gr.Interface(
        fn=predict,
        inputs=gr.Image(type="pil"),
        outputs=gr.Label(num_top_classes=5),
        title="CIFAR-100 Classifier",
        description="Upload an image and get top-5 prediction from a ResNet18 model trained on CIFAR-100"
    )

    ui.launch(server_name="0.0.0.0", server_port=7860)

if __name__ == "__main__":
    infer_with_gradio()
