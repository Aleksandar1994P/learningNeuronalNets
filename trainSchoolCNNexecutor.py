"""Run the trained CNN on every image in a folder."""
import argparse
import re
from pathlib import Path

import numpy as np
from PIL import Image

from trainSchoolCNN import initialize_network, load_weights


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}
LABEL_PATTERN = re.compile(r"_label_(\d+)", re.IGNORECASE)
IMAGE_SIZE = (28, 28)


def load_image(image_path):
    with Image.open(image_path) as image:
        image = image.convert("L").resize(IMAGE_SIZE, Image.Resampling.LANCZOS)
        pixels = np.asarray(image, dtype=np.float32) / 255.0

    if pixels.shape != IMAGE_SIZE:
        raise ValueError(f"Expected image shape {IMAGE_SIZE}, got {pixels.shape}")

    border = np.concatenate((pixels[0, :], pixels[-1, :], pixels[:, 0], pixels[:, -1]))
    if border.mean() > 0.5:
        pixels = 1.0 - pixels
    return pixels


def predict_image(input_image, conv_neurons, dense_neurons, output_neurons):
    kernels = np.asarray(
        [[connection.weight for connection in current_neuron.weights]
         for current_neuron in conv_neurons],
        dtype=np.float32,
    ).reshape(16, 3, 3)
    conv_biases = np.asarray([current_neuron.bias for current_neuron in conv_neurons])

    patches = np.lib.stride_tricks.sliding_window_view(input_image, (3, 3))
    conv_output = np.tensordot(kernels, patches, axes=([1, 2], [2, 3]))
    conv_output += conv_biases[:, None, None]

    pool_output = conv_output.reshape(16, 13, 2, 13, 2).max(axis=(2, 4))
    pool_output = np.maximum(pool_output, 0)
    flattened_output = pool_output.reshape(-1)

    dense_weights = np.asarray(
        [[connection.weight for connection in current_neuron.weights]
         for current_neuron in dense_neurons],
        dtype=np.float32,
    )
    dense_biases = np.asarray([current_neuron.bias for current_neuron in dense_neurons])
    dense_output = np.maximum(dense_weights @ flattened_output + dense_biases, 0)

    output_weights = np.asarray(
        [[connection.weight for connection in current_neuron.weights]
         for current_neuron in output_neurons],
        dtype=np.float32,
    )
    output_biases = np.asarray([current_neuron.bias for current_neuron in output_neurons])
    output = output_weights @ dense_output + output_biases

    exp_output = np.exp(output - np.max(output))
    probabilities = exp_output / np.sum(exp_output)
    predicted_digit = int(np.argmax(probabilities))
    return predicted_digit, float(probabilities[predicted_digit])


def extract_label(image_path):
    match = LABEL_PATTERN.search(image_path.stem)
    return int(match.group(1)) if match else None


def run_folder(image_folder, weights_path, limit=None):
    image_paths = sorted(
        path for path in image_folder.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if limit is not None:
        image_paths = image_paths[:limit]

    if not image_paths:
        raise ValueError(f"No supported images found in: {image_folder}")

    conv_neurons, dense_neurons, output_neurons = initialize_network()
    load_weights(weights_path, conv_neurons, dense_neurons, output_neurons)

    correct = 0
    labeled_count = 0
    for image_path in image_paths:
        predicted_digit, confidence = predict_image(
            load_image(image_path), conv_neurons, dense_neurons, output_neurons
        )
        actual_digit = extract_label(image_path)
        actual_text = "?" if actual_digit is None else str(actual_digit)
        result = "correct" if actual_digit == predicted_digit else "wrong" if actual_digit is not None else ""
        if actual_digit is not None:
            labeled_count += 1
            correct += actual_digit == predicted_digit

        print(
            f"{image_path.name}: predicted={predicted_digit} "
            f"confidence={confidence:.3f} actual={actual_text} {result}"
        )

    print(f"Processed {len(image_paths)} image(s).")
    if labeled_count:
        print(f"Accuracy: {correct}/{labeled_count} ({correct / labeled_count:.2%})")


def main():
    project_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Run the trained CNN on a folder of images.")
    parser.add_argument(
        "image_folder",
        nargs="?",
        type=Path,
        default="C:\\Users\\Pls\\Desktop\\numbers-master\\numbers-master\\0001_CH4M\\7",
        help="Folder containing digit images (default: mnist_images)",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=project_dir / "mnist_output" / "cnn_weights.npz",
        help="Path to CNN weights (default: mnist_output/cnn_weights.npz)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process only the first N images",
    )
    args = parser.parse_args()

    if not args.image_folder.is_dir():
        parser.error(f"Image folder does not exist: {args.image_folder}")
    if not args.weights.is_file():
        parser.error(f"Weights file does not exist: {args.weights}")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")

    run_folder(args.image_folder, args.weights, args.limit)


if __name__ == "__main__":
    main()
