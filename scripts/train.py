import os
from pathlib import Path
import random

import click
import matplotlib
import matplotlib.pyplot as plt
import mlflow
import mlflow.pytorch
import numpy as np
import optuna
import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, models, transforms

matplotlib.use("Agg")

MODEL_BUILDERS = {
    "mobilenet_v2": (
        models.mobilenet_v2,
        models.MobileNet_V2_Weights.IMAGENET1K_V1,
    ),
    "mobilenet_v3_small": (
        models.mobilenet_v3_small,
        models.MobileNet_V3_Small_Weights.IMAGENET1K_V1,
    ),
    "resnet18": (
        models.resnet18,
        models.ResNet18_Weights.IMAGENET1K_V1,
    ),
}


class ImageNetNorm(nn.Module):
    """Normalize [0, 1] RGB tensors with ImageNet mean and std inside the model."""

    def __init__(self):
        super().__init__()
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std


def set_seed(seed: int) -> None:
    """Fix Python, NumPy, and PyTorch random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(arch: str, num_classes: int, seed: int) -> nn.Module:
    """Create a frozen pretrained backbone with a new classifier head + ImageNetNorm."""
    set_seed(seed)
    builder, weights = MODEL_BUILDERS[arch]
    backbone = builder(weights=weights)
    for param in backbone.parameters():
        param.requires_grad = False

    if arch == "mobilenet_v2":
        backbone.classifier[1] = nn.Linear(
            backbone.classifier[1].in_features, num_classes
        )
    elif arch == "mobilenet_v3_small":
        backbone.classifier[3] = nn.Linear(
            backbone.classifier[3].in_features, num_classes
        )
    elif arch == "resnet18":
        backbone.fc = nn.Linear(backbone.fc.in_features, num_classes)

    return nn.Sequential(ImageNetNorm(), backbone)


def get_datasets(data_dir: str, seed: int):
    """Load Oxford-IIIT Pet trainval split and divide 80/20 into train and val."""
    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
        ]
    )
    full_ds = datasets.OxfordIIITPet(
        root=data_dir, split="trainval", download=True, transform=transform
    )
    n_train = int(0.8 * len(full_ds))
    n_val = len(full_ds) - n_train
    train_ds, val_ds = random_split(
        full_ds, [n_train, n_val], generator=torch.Generator().manual_seed(seed)
    )
    return train_ds, val_ds, list(full_ds.classes)


def _run_epoch(model, loader, criterion, optimizer, device, train: bool):
    model.train(train)
    total_loss, correct, total = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if train:
                optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            if train:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * labels.size(0)
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)
    return total_loss / total, correct / total


def train_model(
    arch: str,
    lr: float,
    batch_size: int,
    epochs: int,
    train_ds,
    val_ds,
    classes: list[str],
    seed: int,
    trial: optuna.Trial | None = None,
):
    """Train a model configuration, log metrics to MLflow, and return (model, val_acc, history)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = build_model(arch, len(classes), seed).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=lr
    )

    mlflow.log_params(
        {
            "model_arch": arch,
            "lr": lr,
            "batch_size": batch_size,
            "epochs": epochs,
            "seed": seed,
            "dataset": "OxfordIIITPet",
            "device": str(device),
        }
    )

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    for epoch in range(epochs):
        tr_loss, tr_acc = _run_epoch(
            model, train_loader, criterion, optimizer, device, train=True
        )
        va_loss, va_acc = _run_epoch(
            model, val_loader, criterion, optimizer, device, train=False
        )
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(va_acc)

        mlflow.log_metrics(
            {
                "train_loss": tr_loss,
                "train_acc": tr_acc,
                "val_loss": va_loss,
                "val_acc": va_acc,
            },
            step=epoch,
        )

        if trial is not None:
            trial.report(va_acc, step=epoch)
            if trial.should_prune():
                mlflow.set_tag("pruned", "true")
                raise optuna.TrialPruned()

    return model, va_acc, history


def _save_plot(history: dict, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(history["train_loss"], label="train")
    ax1.plot(history["val_loss"], label="val")
    ax1.set_title("Loss")
    ax1.legend()
    ax2.plot(history["train_acc"], label="train")
    ax2.plot(history["val_acc"], label="val")
    ax2.set_title("Accuracy")
    ax2.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


@click.command()
@click.option("--n-trials", default=4, show_default=True, type=int)
@click.option("--epochs", default=2, show_default=True, type=int)
@click.option("--best-epochs", default=3, show_default=True, type=int)
@click.option("--seed", default=42, show_default=True, type=int)
@click.option("--data-dir", default="data", show_default=True, type=str)
@click.option("--experiment-name", default="oxford-pets", show_default=True, type=str)
@click.option(
    "--model-name", default="oxford-pets-classifier", show_default=True, type=str
)
def main(
    n_trials: int,
    epochs: int,
    best_epochs: int,
    seed: int,
    data_dir: str,
    experiment_name: str,
    model_name: str,
):
    """Run Optuna hyperparameter search and register the best model in MLflow."""
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    train_ds, val_ds, classes = get_datasets(data_dir, seed)

    def objective(trial: optuna.Trial) -> float:
        arch = trial.suggest_categorical("model_arch", list(MODEL_BUILDERS.keys()))
        lr = trial.suggest_float("lr", 1e-4, 5e-3, log=True)
        batch_size = trial.suggest_categorical("batch_size", [32, 64])
        run_name = f"trial-{trial.number}-{arch}-bs{batch_size}"
        with mlflow.start_run(run_name=run_name, nested=True):
            _, val_acc, _ = train_model(
                arch, lr, batch_size, epochs, train_ds, val_ds, classes, seed, trial
            )
            return val_acc

    with mlflow.start_run(run_name="optuna-study"):
        mlflow.log_params(
            {
                "n_trials": n_trials,
                "trial_epochs": epochs,
                "best_epochs": best_epochs,
                "seed": seed,
                "architectures": ",".join(MODEL_BUILDERS.keys()),
            }
        )
        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=seed),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=2, n_warmup_steps=0),
        )
        study.optimize(objective, n_trials=n_trials)

        mlflow.log_metric("best_trial_val_acc", study.best_value)
        mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
        results_dir = Path("results")
        results_dir.mkdir(exist_ok=True)
        trials_csv = results_dir / "optuna_trials.csv"
        study.trials_dataframe().to_csv(trials_csv, index=False)
        mlflow.log_artifact(str(trials_csv))

        best = study.best_params
        best_run_name = f"best-{best['model_arch']}-bs{best['batch_size']}"
        with mlflow.start_run(run_name=best_run_name, nested=True):
            model, final_val_acc, history = train_model(
                best["model_arch"],
                best["lr"],
                best["batch_size"],
                best_epochs,
                train_ds,
                val_ds,
                classes,
                seed,
            )
            mlflow.log_metric("final_val_acc", final_val_acc)
            mlflow.log_dict({"classes": classes}, "class_labels.json")
            plot_path = Path("plots") / f"{best_run_name}.png"
            _save_plot(history, plot_path)
            mlflow.log_artifact(str(plot_path))
            mlflow.pytorch.log_model(
                model,
                name="model",
                registered_model_name=model_name,
                serialization_format="pickle",
            )


if __name__ == "__main__":  # pragma: no cover
    main()  # pylint: disable=no-value-for-parameter
