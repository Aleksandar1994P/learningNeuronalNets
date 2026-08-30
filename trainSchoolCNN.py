'''
Input (28×28)
    ↓
Conv2D (16 filters, 3×3) + ReLU
    ↓
MaxPool2D (2×2)
    ↓

Flatten
    ↓
Dense (32 units) + ReLU
    ↓
Dense (10 units) + Softmax
    ↓
Output
'''
import gzip
import os
import struct
import sys
import urllib.request

import numpy as np
from PIL import Image


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def relu(x):
    return max(0, x)


lr = 0.001


class weight:
    def __init__(self, value):
        self.weight = value
        self.updated_weight = value
        self.error = 0

    def update(self, error, input_value):
        self.error = error
        self.updated_weight = self.weight - lr * error * input_value

    def set_new_weight(self):
        self.weight = self.updated_weight


def apply_weight_updates(conv_neurons, dense_neurons, output_neurons):
    for neurons in (conv_neurons, dense_neurons, output_neurons):
        for neuron in neurons:
            for connection in neuron.weights:
                connection.set_new_weight()


class neuron:
    def __init__(self, weights, bias, activation="sigmoid"):
        self.weights = [weight(value) for value in weights]
        self.bias = bias
        self.activation = activation
        self.output = 0

    def feedforward(self, inputs):
        total = np.dot([connection.weight for connection in self.weights], inputs) + self.bias
        self.input_sum = total
        if self.activation == "relu":
            self.output = relu(total)
        elif self.activation == "linear":
            self.output = total
        else:
            self.output = sigmoid(total)
        return self.output
    
input_shape = (28, 28)  # Grayscale images


def load_mnist_dataset():
    try:
        from tensorflow.keras.datasets import mnist as tf_mnist

        return tf_mnist.load_data()
    except Exception:
        data_dir = os.path.join(os.getcwd(), "mnist_data")
        os.makedirs(data_dir, exist_ok=True)

        files = {
            "train_images": "train-images-idx3-ubyte.gz",
            "train_labels": "train-labels-idx1-ubyte.gz",
            "test_images": "t10k-images-idx3-ubyte.gz",
            "test_labels": "t10k-labels-idx1-ubyte.gz",
        }

        base_url = "https://storage.googleapis.com/cvdf-datasets/mnist/"
        for filename in files.values():
            local_path = os.path.join(data_dir, filename)
            if not os.path.exists(local_path):
                urllib.request.urlretrieve(base_url + filename, local_path)

        def _read_images(path):
            with gzip.open(path, "rb") as handle:
                data = handle.read()
            magic, num_items, rows, cols = struct.unpack(">IIII", data[:16])
            if magic != 2051:
                raise ValueError(f"Unexpected magic number {magic} for images")
            return np.frombuffer(data[16:], dtype=np.uint8).reshape(num_items, rows, cols)

        def _read_labels(path):
            with gzip.open(path, "rb") as handle:
                data = handle.read()
            magic, num_items = struct.unpack(">II", data[:8])
            if magic != 2049:
                raise ValueError(f"Unexpected magic number {magic} for labels")
            return np.frombuffer(data[8:], dtype=np.uint8)

        x_train = _read_images(os.path.join(data_dir, files["train_images"]))
        y_train = _read_labels(os.path.join(data_dir, files["train_labels"]))
        x_test = _read_images(os.path.join(data_dir, files["test_images"]))
        y_test = _read_labels(os.path.join(data_dir, files["test_labels"]))
        return (x_train, y_train), (x_test, y_test)



def initialize_network():
    conv_neurons = [
        neuron(np.random.randn(9) * 0.1, 0, activation="linear")
        for _ in range(16)
    ]

    dense_neurons = [
        neuron(np.random.randn(16 * 13 * 13) * 0.1, 0, activation="relu")
        for _ in range(32)
    ]

    output_neurons = [
        neuron(np.random.randn(32) * 0.1, 0, activation="linear")
        for _ in range(10)
    ]

    return conv_neurons, dense_neurons, output_neurons


def save_weights(file_path, conv_neurons, dense_neurons, output_neurons):
    os.makedirs(os.path.dirname(file_path) or ".", exist_ok=True)

    conv_weights = np.array([
        [connection.weight for connection in neuron.weights]
        for neuron in conv_neurons
    ], dtype=np.float32)
    conv_biases = np.array([neuron.bias for neuron in conv_neurons], dtype=np.float32)

    dense_weights = np.array([
        [connection.weight for connection in neuron.weights]
        for neuron in dense_neurons
    ], dtype=np.float32)
    dense_biases = np.array([neuron.bias for neuron in dense_neurons], dtype=np.float32)

    output_weights = np.array([
        [connection.weight for connection in neuron.weights]
        for neuron in output_neurons
    ], dtype=np.float32)
    output_biases = np.array([neuron.bias for neuron in output_neurons], dtype=np.float32)

    np.savez(
        file_path,
        conv_weights=conv_weights,
        conv_biases=conv_biases,
        dense_weights=dense_weights,
        dense_biases=dense_biases,
        output_weights=output_weights,
        output_biases=output_biases,
    )
    return file_path


def load_weights(file_path, conv_neurons, dense_neurons, output_neurons):
    data = np.load(file_path)

    for idx, neuron in enumerate(conv_neurons):
        for j, connection in enumerate(neuron.weights):
            value = float(data["conv_weights"][idx, j])
            connection.weight = value
            connection.updated_weight = value
        neuron.bias = float(data["conv_biases"][idx])

    for idx, neuron in enumerate(dense_neurons):
        for j, connection in enumerate(neuron.weights):
            value = float(data["dense_weights"][idx, j])
            connection.weight = value
            connection.updated_weight = value
        neuron.bias = float(data["dense_biases"][idx])

    for idx, neuron in enumerate(output_neurons):
        for j, connection in enumerate(neuron.weights):
            value = float(data["output_weights"][idx, j])
            connection.weight = value
            connection.updated_weight = value
        neuron.bias = float(data["output_biases"][idx])

    return conv_neurons, dense_neurons, output_neurons


def forward_and_backprop(input_image, true_digit, conv_neurons, dense_neurons, output_neurons):
    conv_output = np.zeros((16, 26, 26), dtype=np.float32)
    for i in range(16):
        for j in range(26):
            for k in range(26):
                input_patch = input_image[j:j + 3, k:k + 3]
                conv_output[i, j, k] = conv_neurons[i].feedforward(input_patch.flatten())

    pool_output = np.zeros((16, 13, 13), dtype=np.float32)
    pool_indices = np.full((16, 13, 13, 2), -1, dtype=np.int64)
    for i in range(16):
        for j in range(13):
            for k in range(13):
                pool_window = conv_output[i, j * 2:j * 2 + 2, k * 2:k * 2 + 2]
                winning_index = np.unravel_index(np.argmax(pool_window), pool_window.shape)
                winning_value = pool_window[winning_index]
                if winning_value > 0:
                    pool_output[i, j, k] = winning_value
                    pool_indices[i, j, k] = (j * 2 + winning_index[0], k * 2 + winning_index[1])

    flattened_output = pool_output.flatten()

    dense_output = np.array([
        current_neuron.feedforward(flattened_output)
        for current_neuron in dense_neurons
    ])

    output = np.array([
        current_neuron.feedforward(dense_output)
        for current_neuron in output_neurons
    ])
    exp_output = np.exp(output - np.max(output))
    softmax_output = exp_output / np.sum(exp_output)
    predicted_digit = int(np.argmax(softmax_output))

    true_label = np.zeros(10, dtype=np.float32)
    true_label[true_digit] = 1.0

    brier_score = np.mean((softmax_output - true_label) ** 2)
    brier_grad = 2.0 * (softmax_output - true_label) / len(true_label)
    output_delta = brier_grad * softmax_output * (1.0 - softmax_output)

    for j, neuron in enumerate(output_neurons):
        neuron.error = output_delta[j]
        for m, connection in enumerate(neuron.weights):
            connection.update(neuron.error, dense_output[m])
        neuron.bias -= lr * neuron.error

    for j, neuron in enumerate(dense_neurons):
        downstream_error = sum(
            output_neurons[n].weights[j].weight * output_neurons[n].error
            for n in range(len(output_neurons))
        )

        hidden_delta = downstream_error * (1.0 if neuron.output > 0 else 0.0)

        neuron.error = hidden_delta
        for m, connection in enumerate(neuron.weights):
            connection.update(hidden_delta, flattened_output[m])
        neuron.bias -= lr * hidden_delta

    dense_grad = np.zeros_like(flattened_output, dtype=np.float32)
    for j, neuron in enumerate(dense_neurons):
        for m, connection in enumerate(neuron.weights):
            dense_grad[m] += neuron.error * connection.weight

    pool_grad = dense_grad.reshape((16, 13, 13))
    conv_grad = np.zeros_like(conv_output, dtype=np.float32)
    for i in range(16):
        for j in range(13):
            for k in range(13):
                r, c = pool_indices[i, j, k]
                if r != -1 and c != -1:
                    conv_grad[i, r, c] += pool_grad[i, j, k]

    for filter_idx in range(16):
        kernel_grad = np.zeros(9, dtype=np.float32)
        for y in range(26):
            for x in range(26):
                patch = input_image[y:y + 3, x:x + 3].flatten()
                kernel_grad += patch * conv_grad[filter_idx, y, x]

        for w_idx, connection in enumerate(conv_neurons[filter_idx].weights):
            connection.update(kernel_grad[w_idx], 1.0)
        conv_neurons[filter_idx].bias -= lr * np.sum(conv_grad[filter_idx])

    apply_weight_updates(conv_neurons, dense_neurons, output_neurons)

    return {
        "predicted_digit": predicted_digit,
        "true_digit": true_digit,
        "brier_score": float(brier_score),
        "softmax_output": softmax_output,
        "true_label": true_label,
    }


def train_on_samples(sample_indices=None, seed=42, save_path="mnist_output/cnn_weights.npz", brier_window=50):
    np.random.seed(seed)
    conv_neurons, dense_neurons, output_neurons = initialize_network()
    (_, _), (x_test, y_test) = load_mnist_dataset()
    recent_brier_scores = []
    recent_correct_flags = []

    if sample_indices is None:
        sample_indices = list(range(len(x_test)))

    for sample_index in sample_indices:
        input_image = x_test[sample_index].astype(np.float32) / 255.0
        true_digit = int(y_test[sample_index])
        metrics = forward_and_backprop(input_image, true_digit, conv_neurons, dense_neurons, output_neurons)

        correct = metrics["predicted_digit"] == metrics["true_digit"]
        recent_brier_scores.append(metrics["brier_score"])
        recent_correct_flags.append(correct)
        if len(recent_brier_scores) > brier_window:
            recent_brier_scores.pop(0)
            recent_correct_flags.pop(0)
        avg_recent_brier = sum(recent_brier_scores) / len(recent_brier_scores)
        correct_count_last_window = sum(recent_correct_flags)
        recent_accuracy = correct_count_last_window / len(recent_correct_flags)

        print(
            f"sample={sample_index:>4} "
            f"pred={metrics['predicted_digit']} "
            f"target={metrics['true_digit']} "
            f"correct={str(correct).lower()} "
            f"brier={metrics['brier_score']:.6f} "
            f"avg_last_{len(recent_brier_scores)}={avg_recent_brier:.6f} "
            f"acc_last_{len(recent_correct_flags)}={recent_accuracy:.3f} "
            f"hits_last_{len(recent_correct_flags)}={correct_count_last_window}"
        )

    save_path = save_weights(save_path, conv_neurons, dense_neurons, output_neurons)
    print(f"Saved weights to: {save_path}")
    return conv_neurons, dense_neurons, output_neurons


if __name__ == "__main__":
    train_on_samples(sample_indices=list(range(100000)))


