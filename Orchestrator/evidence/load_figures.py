"""Load local figure images and record which evidence each image belongs to."""

import hashlib
from io import BytesIO
from pathlib import Path

from PIL import Image


def load_image(path):
    """Read one source file and return independent RGB pixels with their checksum."""
    content = path.read_bytes()
    with BytesIO(content) as buffer, Image.open(buffer) as original:
        image = original.convert('RGB')
    # The checksum must describe the same bytes that produced the model's pixels.
    return image, hashlib.sha256(content).hexdigest()


def image_path(value, image_root):
    """Resolve a local image path without fetching URLs."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError('The figure needs a local image_path')
    if '://' in value or value.lower().startswith(('data:', 'file:')):
        raise ValueError('Image URLs are unsupported; provide a local image_path')
    path = Path(value).expanduser()
    return (path if path.is_absolute() else image_root / path).resolve()


def load_images(evidence_items, image_root, max_images=8):
    """Load available figure images in evidence order and record every figure's outcome."""
    if type(max_images) is not int or max_images < 1:
        raise ValueError('max_images must be a positive integer')
    image_root = Path(image_root).expanduser().resolve()
    images, records = [], []
    for item in evidence_items:
        if item['modality'] != 'figure':
            continue
        record = {'citation_id': item['citation_id'], 'status': 'unavailable'}
        records.append(record)
        if len(images) >= max_images:
            record['reason'] = f'The limit of {max_images} images has been reached'
            continue
        try:
            path = image_path(item['content'].get('image_path'), image_root)
            record['path'] = str(path)
            image, digest = load_image(path)
        except (OSError, ValueError, RuntimeError, Image.DecompressionBombError) as error:
            record['reason'] = f'{type(error).__name__}: {error}'
            continue
        images.append(image)
        record.update(status='loaded', image_index=len(images), sha256=digest,
                      width=image.width, height=image.height)
    return images, records
