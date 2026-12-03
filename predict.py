"""Run inference for handwritten digit images using a saved MNIST model."""

import math
from numbers import Real
import torch
import pickle
from itertools import islice
from PIL import Image, ImageOps
from torchvision import transforms

from model import load_model

NUM_CLASSES = 10
DEFAULT_BATCH_SIZE = 32
MAX_BATCH_SIZE = 1024
MAX_INPUT_IMAGE_PIXELS = 16 * 1024 * 1024


def preprocess_image(image_path, invert=False):
    """Convert an image to the 28x28 grayscale tensor expected by the model.

    Set invert=True for scans with dark ink on a light background when the
    trained model expects the usual MNIST light-digit-on-dark-background style.
    """
    with Image.open(image_path) as source_image:
        if source_image.width * source_image.height > MAX_INPUT_IMAGE_PIXELS:
            raise ValueError("Digit image exceeds the supported 16 Mi-pixel budget.")
        # Composite transparent pixels onto the model's dark background before
        # grayscale conversion. Otherwise hidden RGB values can become visible
        # and make transparent PNGs appear inverted or unexpectedly bright.
        rgba_image = ImageOps.exif_transpose(source_image).convert("RGBA")
        background_color = (255, 255, 255, 255) if invert else (0, 0, 0, 255)
        background = Image.new("RGBA", rgba_image.size, background_color)
        image = Image.alpha_composite(background, rgba_image).convert("L")
        if invert:
            image = ImageOps.invert(image)
        # Preserve the digit's aspect ratio and center it on the model canvas.
        # Stretching a wide or tall scan to 28x28 can distort the digit shape.
        image = ImageOps.contain(image, (28, 28), Image.Resampling.LANCZOS)
        canvas = Image.new("L", (28, 28), color=0)
        offset = ((28 - image.width) // 2, (28 - image.height) // 2)
        canvas.paste(image, offset)
        image = canvas

    return transforms.ToTensor()(image).unsqueeze(0)


def _validate_top_k(top_k):
    """Require a candidate count that fits the ten MNIST output classes."""
    if (
        not isinstance(top_k, int)
        or isinstance(top_k, bool)
        or not 1 <= top_k <= NUM_CLASSES
    ):
        raise ValueError(f"top_k must be an integer between 1 and {NUM_CLASSES}.")


def _validate_min_confidence(value):
    if value is not None and (isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or not 0 <= value <= 1):
        raise ValueError("min_confidence must be a finite number from 0 to 1.")


def _rank_predictions(probabilities, top_k, min_confidence=None):
    count = min(top_k, probabilities.numel())
    digits = torch.argsort(probabilities, descending=True, stable=True)[:count]
    scores = probabilities[digits]
    candidates = [
        {"digit": int(digit), "confidence": float(score)}
        for digit, score in zip(digits.tolist(), scores.tolist())
    ]
    result = {
        "predicted_digit": candidates[0]["digit"],
        "confidence": candidates[0]["confidence"],
        "top_predictions": candidates,
    }
    if min_confidence is not None:
        result.update(min_confidence=float(min_confidence), accepted=result["confidence"] >= min_confidence)
    return result


def _validate_logits(output, expected_shape):
    """Reject malformed or non-finite model output before applying softmax."""
    if not torch.is_tensor(output) or not output.is_floating_point():
        raise ValueError("Model logits must be a real floating-point tensor.")
    if output.ndim != 2 or tuple(output.shape) != expected_shape:
        raise ValueError(f"Model must return logits with shape {expected_shape}.")
    if not torch.isfinite(output).all():
        raise ValueError("Model returned non-finite logits.")


def predict(image_path, model_path="model.pth", top_k=3, invert=False, print_report=True, min_confidence=None):
    """Return the predicted digit, confidence, and top-k candidate probabilities."""
    _validate_min_confidence(min_confidence)
    _validate_top_k(top_k)

    model = load_model(model_path)
    tensor_image = preprocess_image(image_path, invert=invert)
    with torch.no_grad():
        output = model(tensor_image)
        _validate_logits(output, (1, 10))
        result = _rank_predictions(torch.softmax(output, dim=1)[0], top_k, **({"min_confidence": min_confidence} if min_confidence is not None else {}))

    if print_report:
        print(f"Predicted Digit: {result['predicted_digit']}")
        print(f"Confidence: {result['confidence']:.3f}")
        if min_confidence is not None:
            print("Accepted:", result["accepted"])
        if len(result["top_predictions"]) > 1:
            alternatives = ", ".join(
                f"{item['digit']} ({item['confidence']:.3f})"
                for item in result["top_predictions"]
            )
            print(f"Top candidates: {alternatives}")
    return result


def _validate_batch_size(batch_size):
    """Require a positive integer to keep batch inference memory bounded."""
    if (
        not isinstance(batch_size, int)
        or isinstance(batch_size, bool)
        or not 1 <= batch_size <= MAX_BATCH_SIZE
    ):
        raise ValueError(f"batch_size must be a positive integer no greater than {MAX_BATCH_SIZE}.")


def iter_predictions(
    image_paths,
    model_path="model.pth",
    top_k=3,
    invert=False,
    batch_size=DEFAULT_BATCH_SIZE,
    min_confidence=None,
):
    """Yield predictions in bounded chunks without retaining all results."""
    if isinstance(image_paths, (str, bytes)):
        raise ValueError("image_paths must be an iterable of image paths, not a single string.")
    _validate_min_confidence(min_confidence)
    _validate_top_k(top_k)
    _validate_batch_size(batch_size)
    iterator = iter(image_paths)
    chunk_paths = list(islice(iterator, batch_size))
    if not chunk_paths:
        raise ValueError("image_paths must contain at least one image path.")
    model = load_model(model_path)
    while chunk_paths:
        with torch.no_grad():
            batch = torch.cat([preprocess_image(path, invert=invert) for path in chunk_paths], dim=0)
            output = model(batch)
            _validate_logits(output, (len(chunk_paths), NUM_CLASSES))
            probabilities = torch.softmax(output, dim=1)
            chunk_results = [_rank_predictions(row, top_k, **({"min_confidence": min_confidence} if min_confidence is not None else {})) for row in probabilities]
        yield from chunk_results
        chunk_paths = list(islice(iterator, batch_size))


def predict_batch(image_paths, model_path="model.pth", top_k=3, invert=False, batch_size=DEFAULT_BATCH_SIZE, min_confidence=None):
    """Return all predictions; use iter_predictions for streaming consumption."""
    return list(iter_predictions(image_paths, **({"min_confidence": min_confidence} if min_confidence is not None else {}), model_path=model_path, top_k=top_k, invert=invert, batch_size=batch_size))


def read_image_manifest(path):
    import os
    import stat
    from pathlib import Path
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise ValueError("Image manifest must be a regular file")
        with os.fdopen(descriptor, "rb") as handle:
            descriptor = None
            raw = handle.read(1024 * 1024 + 1)
    finally:
        if descriptor is not None:
            os.close(descriptor)
    if len(raw) > 1024 * 1024:
        raise ValueError("Image manifest exceeds 1 MiB")
    paths = [line.strip() for line in raw.decode("utf-8-sig").splitlines() if line.strip()]
    if not paths or len(paths) > 10000:
        raise ValueError("Image manifest must contain 1–10000 paths")
    parent = Path(path).resolve().parent
    return [str((parent / item).resolve()) for item in paths]


def main(argv=None):
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Predict the digit shown in an image.")
    parser.add_argument("image_path", nargs="?", help="Path to an image containing a handwritten digit")
    parser.add_argument("--model", default="model.pth", help="Path to the trained model weights")
    parser.add_argument("--top-k", type=int, default=3, help="Number of ranked candidates to return")
    parser.add_argument(
        "--invert",
        action="store_true",
        help="Invert light backgrounds with dark ink to match MNIST image polarity",
    )
    parser.add_argument("--json", action="store_true", help="Print only the structured digit prediction as JSON")
    parser.add_argument("--images-file", help="Read a bounded UTF-8 image-path manifest and stream JSONL predictions")
    parser.add_argument("--batch-size", type=int, help="Model batch size for manifest predictions")
    parser.add_argument("--min-confidence", type=float, help="Tag predictions meeting this inclusive softmax-confidence threshold (0..1)")
    args = parser.parse_args(argv)
    if (args.image_path is None) == (args.images_file is None):
        parser.error("Provide an image path or --images-file, not both")
    if args.batch_size is not None and args.images_file is None:
        parser.error("--batch-size requires --images-file")
    try:
        _validate_top_k(args.top_k)
        _validate_min_confidence(args.min_confidence)
    except ValueError as exc:
        parser.error(str(exc))
    if args.images_file is not None:
        try:
            batch_size = args.batch_size if args.batch_size is not None else DEFAULT_BATCH_SIZE
            _validate_batch_size(batch_size)
            paths = read_image_manifest(args.images_file)
        except (OSError, UnicodeError, ValueError) as exc:
            parser.error(str(exc))
        try:
            for path, result in zip(paths, iter_predictions(paths, **({"min_confidence": args.min_confidence} if args.min_confidence is not None else {}), model_path=args.model, top_k=args.top_k, invert=args.invert, batch_size=batch_size)):
                print(json.dumps({"path": path, "prediction": result}, allow_nan=False))
        except (OSError, ValueError, RuntimeError, EOFError, pickle.UnpicklingError, Image.DecompressionBombError) as exc:
            parser.exit(1, f"Error predicting manifest: {exc}\n")
        return 0
    try:
        result = predict(args.image_path, **({"min_confidence": args.min_confidence} if args.min_confidence is not None else {}), model_path=args.model, top_k=args.top_k, invert=args.invert, **({"print_report": False} if args.json else {}))
    except (OSError, ValueError, RuntimeError, EOFError, pickle.UnpicklingError, Image.DecompressionBombError) as exc:
        parser.exit(1, f"Error predicting digit: {exc}\n")
    if args.json:
        print(json.dumps(result, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

