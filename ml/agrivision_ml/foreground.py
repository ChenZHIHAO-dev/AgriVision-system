"""Offline U2Net-P saliency, kept separate from validated leaf segmentation.

The optional ONNX dependency belongs to the experiment environment. A mask is a
candidate transformation, never proof that an image is a leaf or is healthy.
Preprocessing follows rembg's U2netpSession; original RGB images are retained.
"""
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image


def normalized_input(image):
    pixels = np.asarray(image.convert('RGB').resize((320, 320), Image.Resampling.LANCZOS), dtype=np.float32)
    pixels /= max(float(pixels.max()), 1e-6)
    pixels = (pixels - np.array([.485, .456, .406], dtype=np.float32)) / np.array([.229, .224, .225], dtype=np.float32)
    return np.ascontiguousarray(pixels.transpose(2, 0, 1)[None])


def saliency_mask(output):
    value = np.asarray(output)
    if value.shape != (1, 1, 320, 320) or not np.isfinite(value).all():
        raise ValueError('Saliency output must be finite 1 x 1 x 320 x 320')
    value = value[0, 0].astype(np.float32)
    lower, upper = float(value.min()), float(value.max())
    if upper - lower < 1e-8:
        raise ValueError('Constant saliency output cannot supply a foreground mask')
    scaled = np.clip((value - lower) / (upper - lower), 0, 1)
    return Image.fromarray((scaled * 255).astype(np.uint8))


def composite(image, mask):
    """Apply a soft mask in memory; never overwrite or re-encode the source."""
    if mask.mode != 'L' or mask.size != (320, 320):
        raise ValueError('Expected the original soft 320 x 320 grayscale mask')
    rgb = image.convert('RGB')
    alpha = mask.resize(rgb.size, Image.Resampling.LANCZOS)
    return Image.composite(rgb, Image.new('RGB', rgb.size, (124, 116, 104)), alpha)


class SaliencyForeground:
    """Only a pinned local graph and explicit CPU execution are accepted."""

    def __init__(self, weights, expected_sha256, *, threads=2):
        if type(threads) is not int or threads < 1:
            raise ValueError('Positive CPU thread count required')
        path = Path(weights).resolve()
        with path.open('rb') as stream:
            actual = hashlib.file_digest(stream, 'sha256').hexdigest()
        if actual != expected_sha256:
            raise ValueError('Foreground graph identity differs')
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.session = ort.InferenceSession(str(path), sess_options=options, providers=['CPUExecutionProvider'])
        if self.session.get_providers() != ['CPUExecutionProvider']:
            raise RuntimeError('Foreground pilot must remain CPU-only')
        inputs = self.session.get_inputs()
        if len(inputs) != 1 or inputs[0].shape != [1, 3, 320, 320] or inputs[0].type != 'tensor(float)':
            raise ValueError('Unexpected U2Net-P graph input contract')
        self.input_name = inputs[0].name
        self.weights_sha256 = actual

    def predict(self, image):
        outputs = self.session.run(None, {self.input_name: normalized_input(image)})
        if not outputs:
            raise ValueError('Foreground graph produced no mask')
        mask = saliency_mask(outputs[0])
        values = np.asarray(mask)
        return mask, {'model_sha256': self.weights_sha256, 'foreground_fraction_at_half': float((values >= 128).mean()),
                      'scope': 'generic_saliency_candidate; not validated leaf segmentation',
                      'auto_screened_pending_human': True}
