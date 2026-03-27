from airflow.datasets import Dataset
from airflow.decorators import dag, task
from datetime import datetime
import os

def fetch_and_upload_data():
    import subprocess, sys
    subprocess.check_call([sys.executable, "-m", "pip", "install",
        "torchvision",
        "boto3"
    ])

    import os
    import boto3
    from torchvision import datasets
    import shutil

    root = "/tmp/cifar100"
    shutil.rmtree(root, ignore_errors=True)
    os.makedirs(root, exist_ok=True)

    datasets.CIFAR100(root=root, download=True)

    s3 = boto3.client(
        "s3",
        endpoint_url="https://minio.minio.svc.cluster.local:443",
        aws_access_key_id="example",
        aws_secret_access_key="example",
        verify = False
    )

    bucket = "data"
    prefix = "cifar100/"

    try:
        s3.create_bucket(Bucket=bucket)
    except s3.exceptions.ClientError:
        pass

    for root_dir, _, files in os.walk(root):
        for file in files:
            full_path = os.path.join(root_dir, file)
            rel_path = os.path.relpath(full_path, root)
            s3_path = f"{prefix}{rel_path.replace(os.path.sep, '/')}"
            s3.upload_file(full_path, bucket, s3_path)
            print(f"Uploaded {s3_path}")
