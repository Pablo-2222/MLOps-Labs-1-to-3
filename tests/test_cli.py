import json
from pathlib import Path
import pytest
from click.testing import CliRunner
from PIL import Image

from cli.cli import cli
from mylib.logic import DEFAULT_MODEL_DIR


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


@pytest.fixture
def sample_img_path(tmp_path: Path) -> Path:
    path = tmp_path / "sample.png"
    Image.new("RGB", (20, 20), color=(100, 100, 100)).save(path)
    return path


def test_cli_predict(runner: CliRunner, sample_img_path: Path):
    classes = json.loads(
        (DEFAULT_MODEL_DIR / "class_labels.json").read_text(encoding="utf-8")
    )["classes"]
    result = runner.invoke(cli, ["predict", str(sample_img_path)])
    assert result.exit_code == 0
    assert result.output.strip() in classes


def test_cli_predict_missing_file(runner: CliRunner, tmp_path: Path):
    result = runner.invoke(cli, ["predict", str(tmp_path / "missing.png")])
    assert result.exit_code != 0


def test_cli_resize(runner: CliRunner, sample_img_path: Path, tmp_path: Path):
    out_path = tmp_path / "out.png"
    result = runner.invoke(
        cli, ["resize", str(sample_img_path), "10", "12", "-o", str(out_path)]
    )
    assert result.exit_code == 0
    assert out_path.exists()
    with Image.open(out_path) as img:
        assert img.size == (10, 12)


def test_cli_resize_invalid(runner: CliRunner, sample_img_path: Path):
    result = runner.invoke(cli, ["resize", str(sample_img_path), "0", "10"])
    assert result.exit_code != 0


def test_cli_brightness(runner: CliRunner, sample_img_path: Path, tmp_path: Path):
    out_path = tmp_path / "bright.png"
    result = runner.invoke(
        cli, ["brightness", str(sample_img_path), "-f", "1.5", "-o", str(out_path)]
    )
    assert result.exit_code == 0
    assert out_path.exists()


def test_cli_brightness_invalid(runner: CliRunner, sample_img_path: Path):
    result = runner.invoke(cli, ["brightness", str(sample_img_path), "-f", "-1"])
    assert result.exit_code != 0
