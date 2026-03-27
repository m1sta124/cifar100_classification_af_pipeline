from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.python import BranchPythonOperator
from airflow.datasets import Dataset
from datetime import datetime
from airflow.providers.cncf.kubernetes.operators.pod import KubernetesPodOperator
from kubernetes.client import models as k8s 

from cifar100_classification.stages.fetch_data import fetch_and_upload_data
from cifar100_classification.stages.train_model import train_and_log_model
from cifar100_classification.stages.check_metrics import check_mlflow_metrics

cifar100_dataset = Dataset("s3://data/cifar100/")

default_args = {
    "owner": "airflow",
    "start_date": datetime(2024, 1, 1),
}

with DAG("cifar100_classification", default_args=default_args, schedule_interval=None, catchup=False) as dag:
    fetch_data = PythonOperator(
        task_id="data_preparation",
        python_callable=fetch_and_upload_data,
        outlets=[cifar100_dataset]
    )

    train_model = KubernetesPodOperator(
        task_id="train_model",
        name="train-model",
        namespace="airflow",
        image="registry.gitlab.ai.local/example/machinelearning/train-torch:v1.0.0",
        cmds=["python", "/opt/airflow/dags/cifar100_classification/stages/train_model.py"],
        get_logs=True,
        in_cluster=True,
        is_delete_operator_pod=True,
        on_finish_action="delete_succeeded_pod",
        container_resources={
            "requests": {"nvidia.com/gpu": "1"},
            "limits": {"nvidia.com/gpu": "1"}
        },
        image_pull_secrets=[k8s.V1LocalObjectReference(name="gitlab-regcred")],
        kubernetes_conn_id="kubernetes_default",
        volumes=[
            k8s.V1Volume(
                name="airflow-dags",
                persistent_volume_claim=k8s.V1PersistentVolumeClaimVolumeSource(claim_name="airflow-dags")
            )
        ],
        volume_mounts=[
            k8s.V1VolumeMount(
                name="airflow-dags",
                mount_path="/opt/airflow/dags",
                sub_path="repo/dags",
                read_only=True
            )
        ],
        env_vars={
            "PYTHONPATH": "/opt/airflow/dags"
        }
    )

    infer_model = KubernetesPodOperator(
        task_id="infer_model",
        name="gradio-ui",
        namespace="airflow",
        image="python:3.12",
        cmds=["python", "/opt/airflow/dags/cifar100_classification/stages/infer_gradio.py"],
        get_logs=True,
        in_cluster=True,
        is_delete_operator_pod=False,
        container_resources={
            "requests": {"nvidia.com/gpu": "1"},
            "limits": {"nvidia.com/gpu": "1"}
        },
        ports=[k8s.V1ContainerPort(container_port=7860)],
        kubernetes_conn_id="kubernetes_default",
        volumes=[
            k8s.V1Volume(
                name="airflow-dags",
                persistent_volume_claim=k8s.V1PersistentVolumeClaimVolumeSource(claim_name="airflow-dags")
            )
        ],
        volume_mounts=[
            k8s.V1VolumeMount(
                name="airflow-dags",
                mount_path="/opt/airflow/dags",
                sub_path="repo/dags",
                read_only=True
            )
        ],
        env_vars={
            "PYTHONPATH": "/opt/airflow/dags"
        }
    )

    check_metrics = BranchPythonOperator(
        task_id="check_metrics",
        python_callable=check_mlflow_metrics,
        op_kwargs={
            "min_accuracy": 0.5,
            "max_loss": 100.0,
            "min_f1": 0.5
        }
    )

    skip_infer = PythonOperator(
        task_id="skip_infer",
        python_callable=lambda: print("Model not meeting requirments - skipping inference.")
    )

    fetch_data >> train_model >> check_metrics
    check_metrics >> infer_model
    check_metrics >> skip_infer