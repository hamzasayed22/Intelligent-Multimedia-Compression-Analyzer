"""Image input, grayscale conversion, and reconstructed-image saving."""

from pathlib import Path
from PIL import Image


SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def load_grayscale(path):
    path = Path(path)
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported image format: {path.suffix}")
    with Image.open(path) as image:
        grayscale = image.convert("L")
        return grayscale.copy()


def image_to_bytes(image):
    grayscale = image.convert("L")
    return grayscale.tobytes(), grayscale.width, grayscale.height


def bytes_to_image(data, width, height):
    if len(data) != width * height:
        raise ValueError("Pixel data length does not match image dimensions.")
    return Image.frombytes("L", (width, height), data)


def save_image(image, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format="PNG")
    return path
