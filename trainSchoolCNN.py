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
import numpy as np
from tensorflow.keras.datasets import mnist


input_shape = (28, 28)  # Grayscale images

# Load MNIST handwritten digit images from Keras
(_, _), (x_test, y_test) = mnist.load_data()
sample_index = 0
input_image = x_test[sample_index].astype(np.float32) / 255.0
print("Using MNIST sample index", sample_index, "label", y_test[sample_index])

conv_filters = (16,3,3)  # 16 filters, each of size 3x3
conv_weights = np.random.randn(*conv_filters) * 0.1  # initialize conv filter weights

# create a sample input image and a 3x3 patch from it

conv_output = np.zeros((16, 26, 26))  # Output shape after convolution
for i in range(16):
    for j in range(26):  # 28 - 3 + 1 = 26 possible positions for the filter
        for k in range(26):
            input_patch = input_image[j:j+3, k:k+3]
            filter_weights = conv_weights[i]
            dot_product = np.sum(filter_weights * input_patch)
            conv_output[i, j, k] = dot_product  # Store the result in the conv output

# Max Pooling (2x2)
pool_output = np.zeros((16, 13, 13))  # Output shape after pooling
for i in range(16):
    for j in range(13):  # 26 / 2 = 13 possible positions for the pooling window
        for k in range(13):
            pool_output[i, j, k] = np.max(conv_output[i, j*2:j*2+2, k*2:k*2+2])  # Max pooling

# Flatten the output
flattened_output = pool_output.flatten()  # Shape will be (16*13*13,)

# Dense layer (32 units)
dense_weights = np.random.randn(32, flattened_output.size) * 0.1  # Initialize dense layer weights
dense_output = np.dot(dense_weights, flattened_output)  # Linear transformation
# ReLU activation
dense_output = np.maximum(0, dense_output)
# Output layer (10 units)
output_weights = np.random.randn(10, dense_output.size) * 0.1  # Initialize output layer weights
output = np.dot(output_weights, dense_output)  # Linear transformation
# Softmax activation
exp_output = np.exp(output - np.max(output))  # For numerical stability
softmax_output = exp_output / np.sum(exp_output)  # Softmax probabilities
print("Softmax Output:", softmax_output)

#lLoss calculation (cross-entropy)
true_label = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 1])  # Example true label (one-hot encoded)
loss = -np.sum(true_label * np.log(softmax_output + 1e-10))  # Cross-entropy loss
print("Cross-Entropy Loss:", loss)


