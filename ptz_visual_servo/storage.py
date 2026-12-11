"""Persist inspection images and publish complete template generations."""

import shutil
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import cv2
import numpy as np


def write_image(path: Path, image: np.ndarray, params=None) -> None:
    try:
        written = cv2.imwrite(str(path), image, params) if params is not None else cv2.imwrite(str(path), image)
    except cv2.error as exc:
        raise OSError(f"Cannot write image {path}: {exc}") from exc
    if not written:
        raise OSError(f"Cannot write image {path}")


@contextmanager
def template_generation(spec_dir: Path):
    """Publish the new manifest only after every referenced image is in place."""
    with TemporaryDirectory(prefix=".teach-", dir=spec_dir) as temp_dir:
        staging = Path(temp_dir)
        images = staging / f"refs-{uuid4().hex}"
        images.mkdir()
        manifest = staging / "target_spec.json"
        yield images, manifest

        published_images = spec_dir / images.name
        # Path.replace uses os.replace, on the same filesystem as the manifest.
        images.replace(published_images)
        try:
            manifest.replace(spec_dir / "target_spec.json")
        except OSError:
            shutil.rmtree(published_images)
            raise
