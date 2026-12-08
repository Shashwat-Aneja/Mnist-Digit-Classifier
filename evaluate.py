# evaluate.py
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from model import load_model
from predict import _validate_logits, _validate_top_k

def validate_evaluation_batch(images, labels):
    if not torch.is_tensor(images) or images.dtype != torch.float32 or images.ndim not in (3, 4) or tuple(images.shape[1:]) not in ((28, 28), (1, 28, 28)) or not torch.isfinite(images).all():
        raise ValueError("Evaluation images must be finite float32 digit batches shaped N x 28 x 28 or N x 1 x 28 x 28")
    if not torch.is_tensor(labels) or labels.ndim != 1 or labels.dtype not in (torch.int32, torch.int64) or len(labels) != len(images) or not len(labels) or ((labels < 0) | (labels > 9)).any():
        raise ValueError("Evaluation labels must align with images and contain digit indexes 0 through 9")
    return labels.to(torch.int64)


def evaluate_model(model_path="model.pth", test_loader=None, print_report=True, max_samples=None, allow_download=True, top_k=None, probability_metrics=False, calibration_bins=None):
    if calibration_bins is not None and (isinstance(calibration_bins, bool) or not isinstance(calibration_bins, int) or not 1 <= calibration_bins <= 100):
        raise ValueError("calibration_bins must be an integer from 1 to 100")
    if not isinstance(probability_metrics, bool):
        raise ValueError("probability_metrics must be a boolean")
    if top_k is not None:
        _validate_top_k(top_k)
    if not isinstance(allow_download, bool):
        raise ValueError("allow_download must be a boolean")
    if max_samples is not None and (isinstance(max_samples, bool) or not isinstance(max_samples, int) or not 1 <= max_samples <= 1_000_000):
        raise ValueError("max_samples must be an integer from 1 to 1000000")
    model = load_model(model_path)
    if test_loader is None:
        transform = transforms.Compose([transforms.ToTensor()])
    
        test_data = datasets.MNIST(root=".", train=False, transform=transform, download=allow_download)
        test_loader = DataLoader(test_data, batch_size=64)

    calibration = [[0, 0.0, 0] for _ in range(calibration_bins or 0)]
    brier_sum = 0.0
    top_k_correct = 0
    negative_log_likelihood = 0.0
    correct = 0
    total = 0
    confusion = torch.zeros((10, 10), dtype=torch.int64)

    with torch.no_grad():
        for images, labels in test_loader:
            labels = validate_evaluation_batch(images, labels)
            if max_samples is not None:
                remaining = max_samples - total
                images, labels = images[:remaining], labels[:remaining]
            outputs = model(images)
            _validate_logits(outputs, (len(labels), 10))
            if labels.ndim != 1 or labels.dtype not in (torch.int32, torch.int64) or ((labels < 0) | (labels > 9)).any():
                raise ValueError("Evaluation labels must be digit indexes from 0 to 9")
            loss = torch.nn.functional.cross_entropy(outputs.to(torch.float64), labels, reduction="sum")
            negative_log_likelihood += float(loss)
            if probability_metrics:
                probabilities = torch.softmax(outputs.to(torch.float64), dim=1)
                targets = torch.nn.functional.one_hot(labels, num_classes=10).to(torch.float64)
                brier_sum += float(((probabilities - targets) ** 2).sum())
            _, predicted = torch.max(outputs, 1)
            if calibration_bins is not None:
                confidence = torch.softmax(outputs.to(torch.float64), dim=1).max(dim=1).values
                for score, prediction, label in zip(confidence.tolist(), predicted.tolist(), labels.tolist()):
                    bucket = min(int(score * calibration_bins), calibration_bins - 1)
                    calibration[bucket][0] += 1
                    calibration[bucket][1] += score
                    calibration[bucket][2] += int(prediction == label)
            if top_k is not None:
                ranked = torch.argsort(outputs, dim=1, descending=True, stable=True)[:, :top_k]
                top_k_correct += int((ranked == labels[:, None]).any(dim=1).sum())
            confusion += torch.bincount(labels.to(torch.int64) * 10 + predicted, minlength=100).reshape(10, 10)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            if max_samples is not None and total >= max_samples:
                break

    if total == 0:
        raise ValueError("Evaluation dataset contains no samples")

    accuracy = 100 * correct / total
    if print_report:
        print(f"Test Accuracy: {accuracy:.2f}%")
    rows = []
    for digit in range(10):
        support = int(confusion[digit].sum())
        predicted_count = int(confusion[:, digit].sum())
        true_positive = int(confusion[digit, digit])
        rows.append({"digit": digit, "support": support, "predicted_count": predicted_count,
                     "precision": true_positive / predicted_count if predicted_count else None,
                     "recall": true_positive / support if support else None,
                     "f1": 2 * true_positive / (support + predicted_count) if support + predicted_count else None})
    supported = [row["recall"] for row in rows if row["support"]]
    summary = {"negative_log_likelihood": negative_log_likelihood / total, "accuracy": accuracy, "samples": total, "correct": correct, "confusion_matrix": confusion.tolist(),
            "per_class": rows, "balanced_accuracy_percent": 100 * sum(supported) / len(supported),
            "macro_f1": sum(row["f1"] for row in rows if row["support"]) / len(supported),
            "weighted_f1": sum(row["f1"] * row["support"] for row in rows if row["support"]) / total}
    if top_k is not None:
        summary.update(top_k=top_k, top_k_correct=top_k_correct, top_k_accuracy=100 * top_k_correct / total)
        if print_report:
            print(f"Top-{top_k} Accuracy: {summary['top_k_accuracy']:.2f}%")
    if calibration_bins is not None:
        rows = [{"lower": i / calibration_bins, "upper": (i + 1) / calibration_bins, "count": count,
                 "mean_confidence": confidence / count if count else None,
                 "accuracy": correct / count if count else None}
                for i, (count, confidence, correct) in enumerate(calibration)]
        summary["calibration_bins"] = rows
        summary["expected_calibration_error"] = sum(abs(correct - confidence) for count, confidence, correct in calibration) / total
        if print_report:
            print(f"Expected Calibration Error: {summary['expected_calibration_error']:.6f}")
            print("Confidence bin | Samples | Accuracy | Mean confidence")
            for index, row in enumerate(rows):
                closing = "]" if index == calibration_bins - 1 else ")"
                label = f"[{row['lower']:.3f}, {row['upper']:.3f}{closing}"
                accuracy_text = f"{row['accuracy']:.6f}" if row['accuracy'] is not None else "N/A"
                confidence_text = f"{row['mean_confidence']:.6f}" if row['mean_confidence'] is not None else "N/A"
                print(f"{label} | {row['count']} | {accuracy_text} | {confidence_text}")
    if probability_metrics:
        summary["brier_score"] = brier_sum / total
        if print_report:
            print(f"Brier Score: {summary['brier_score']:.6f}")
    if max_samples is not None:
        summary.update(sample_limit=max_samples, limit_reached=total >= max_samples)
    return summary

def main(argv=None):
    import argparse
    import json
    parser = argparse.ArgumentParser(description="Evaluate digit accuracy and per-class diagnostics")
    parser.add_argument("--model", default="model.pth")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--max-samples", type=int, help="Evaluate only the first N loader samples (1..1000000)")
    parser.add_argument("--no-download", action="store_true", help="Require an already cached MNIST dataset")
    parser.add_argument("--top-k", type=int, help="Include sample-weighted top-k accuracy (1..10) with stable digit tie ordering")
    parser.add_argument("--probability-metrics", action="store_true", help="Include sample-weighted multiclass Brier score (sum over 10 classes, range 0..2)")
    parser.add_argument("--calibration-bins", type=int, help="Include 1..100 equal-width confidence bins and sample-weighted ECE (fractions, not percentages)")
    args = parser.parse_args(argv)
    if args.calibration_bins is not None and not 1 <= args.calibration_bins <= 100:
        parser.error("--calibration-bins must be from 1 to 100")
    if args.top_k is not None:
        try:
            _validate_top_k(args.top_k)
        except ValueError as exc:
            parser.error(str(exc))
    if args.max_samples is not None and not 1 <= args.max_samples <= 1_000_000:
        parser.error("--max-samples must be from 1 to 1000000")
    result = evaluate_model(args.model, **({"calibration_bins": args.calibration_bins} if args.calibration_bins is not None else {}), **({"probability_metrics": True} if args.probability_metrics else {}), **({"top_k": args.top_k} if args.top_k is not None else {}), **({"allow_download": False} if args.no_download else {}), print_report=not args.json, **({"max_samples": args.max_samples} if args.max_samples is not None else {}))
    if args.json:
        print(json.dumps(result, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

