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



def run_forward_only_session(sample_index=0, seed=42):
    (_, _), (x_test, y_test) = load_mnist_dataset()
    input_image = x_test[sample_index].astype(np.float32) / 255.0

    np.random.seed(seed)
    true_digit = int(y_test[sample_index])
    print("Forward-only session (no backprop)")
    print("Using MNIST sample index", sample_index)
    print("Actual digit in the image:", true_digit)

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
    print("Predicted digit:", predicted_digit)
    print("Softmax Output:", softmax_output)
    print("True Label (One-hot):", true_label)
    print("Brier Score:", brier_score)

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

    # Backpropagation start
    for k in range(len(net) - 2, 0, -1):
        for j in range(len(net[k])):
            downstream_error = sum(
                net[k + 1][n].weights[j].weight *
                net[k + 1][n].weights[j].error
                for n in range(len(net[k + 1]))
            )

            delta = downstream_error * sigmoid_derivative(net[k][j].input_sum)

            for m in range(len(net[k][j].weights)):
                net[k][j].weights[m].update(delta, net[k - 1][m].output)

            net[k][j].bias -= lr * delta


if __name__ == "__main__":
    run_forward_only_session()


