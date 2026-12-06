import json
import os
from pathlib import Path
import time

import click
import mlflow
import mlflow.artifacts
import mlflow.pytorch
from mlflow.tracking import MlflowClient
import numpy as np
import onnxruntime as ort
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def _evaluate_test(
    model: torch.nn.Module, data_dir: str, batch_size: int = 64
) -> float:
    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
        ]
    )
    test_ds = datasets.OxfordIIITPet(
        root=data_dir, split="test", download=True, transform=transform
    )
    loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in loader:
            outputs = model(images)
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)
    return correct / total


@click.command()
@click.option("--model-name", default="oxford-pets-classifier", show_default=True)
@click.option("--data-dir", default="data", show_default=True)
@click.option("--output-dir", default="model", show_default=True)
def main(model_name: str, data_dir: str, output_dir: str) -> None:
    """Select best MLflow model version, evaluate once on test, and export to ONNX."""
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient()

    versions = client.search_model_versions(f"name='{model_name}'")
    if not versions:
        raise click.ClickException(f"No model versions found for '{model_name}'.")

    best_version = None
    best_val_acc = -1.0
    best_metrics = {}
    for mv in versions:
        metrics = client.get_run(mv.run_id).data.metrics
        val_acc = metrics.get("final_val_acc", metrics.get("val_acc", -1.0))
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_version = mv
            best_metrics = metrics

    model = mlflow.pytorch.load_model(f"runs:/{best_version.run_id}/model")
    model.to("cpu")
    model.eval()

    test_acc = _evaluate_test(model, data_dir)
    client.log_metric(best_version.run_id, "test_accuracy", test_acc)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / "model.onnx"

    dummy_input = torch.randn(1, 3, 224, 224)
    torch.onnx.export(
        model,
        (dummy_input,),
        str(onnx_path),
        opset_version=18,
        external_data=False,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
    )

    with torch.no_grad():
        torch_out = model(dummy_input).numpy()

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    t0 = time.perf_counter()
    ort_out = session.run(None, {input_name: dummy_input.numpy()})[0]
    latency_ms = (time.perf_counter() - t0) * 1000.0
    np.testing.assert_allclose(torch_out, ort_out, rtol=1e-3, atol=1e-4)

    size_mb = onnx_path.stat().st_size / (1024 * 1024)
    client.log_metric(best_version.run_id, "onnx_size_mb", size_mb)
    client.log_metric(best_version.run_id, "onnx_latency_ms", latency_ms)

    labels_src = mlflow.artifacts.download_artifacts(
        run_id=best_version.run_id, artifact_path="class_labels.json"
    )
    labels_data = json.loads(Path(labels_src).read_text(encoding="utf-8"))
    (out_dir / "class_labels.json").write_text(
        json.dumps(labels_data, indent=2), encoding="utf-8"
    )

    client.set_registered_model_alias(model_name, "champion", best_version.version)

    metadata = {
        "model_name": model_name,
        "version": best_version.version,
        "alias": "champion",
        "run_id": best_version.run_id,
        "val_accuracy": best_val_acc,
        "test_accuracy": test_acc,
        "onnx_size_mb": round(size_mb, 3),
        "metrics": best_metrics,
    }
    (out_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    click.echo(
        f"Exported {model_name} v{best_version.version} "
        f"(val_acc={best_val_acc:.4f}, test_acc={test_acc:.4f}) to {onnx_path}"
    )


if __name__ == "__main__":  # pragma: no cover
    main()  # pylint: disable=no-value-for-parameter
