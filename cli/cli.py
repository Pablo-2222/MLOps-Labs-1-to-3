from pathlib import Path
import click
from PIL import Image, UnidentifiedImageError

from mylib.logic import ImageClassifier, adjust_brightness, resize_image


def _open_image(path: str) -> Image.Image:
    try:
        with Image.open(path) as img:
            return img.convert("RGB")
    except (FileNotFoundError, UnidentifiedImageError, OSError) as exc:
        raise click.ClickException(f"Cannot open image '{path}': {exc}") from exc


@click.group()
def cli():
    """Image classifier and preprocessing CLI."""


@cli.command()
@click.argument("image_path", type=click.Path(exists=False))
def predict(image_path: str):
    """Predict the class of an image."""
    img = _open_image(image_path)
    classifier = ImageClassifier()
    click.echo(classifier.predict(img))


@cli.command()
@click.argument("image_path", type=click.Path(exists=False))
@click.argument("width", type=int)
@click.argument("height", type=int)
@click.option("-o", "--output", type=click.Path(), default=None)
def resize(image_path: str, width: int, height: int, output: str | None):
    """Resize an image to WIDTH x HEIGHT."""
    img = _open_image(image_path)
    try:
        out_img = resize_image(img, width, height)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    dest = (
        Path(output)
        if output
        else Path(image_path).with_stem(f"{Path(image_path).stem}_resized")
    )
    out_img.save(dest)
    click.echo(f"Saved resized image ({width}x{height}) to {dest}")


@cli.command()
@click.argument("image_path", type=click.Path(exists=False))
@click.option("-f", "--factor", type=float, default=1.2, show_default=True)
@click.option("-o", "--output", type=click.Path(), default=None)
def brightness(image_path: str, factor: float, output: str | None):
    """Adjust image brightness."""
    img = _open_image(image_path)
    try:
        out_img = adjust_brightness(img, factor)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    dest = (
        Path(output)
        if output
        else Path(image_path).with_stem(f"{Path(image_path).stem}_bright")
    )
    out_img.save(dest)
    click.echo(f"Saved brightness-adjusted image to {dest}")


if __name__ == "__main__":
    cli()
