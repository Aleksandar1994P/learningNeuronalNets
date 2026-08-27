
import numpy as np

pass_threshold = 13

def to_binary_results(grades, threshold=pass_threshold):
    return np.array([1 if grade >= threshold else 0 for grade in grades], dtype=np.int64)

study_hours = [2, 2, 2, 3, 2, 2, 2, 2, 2, 2, 2, 3, 1, 2, 3, 1, 3, 2, 1, 1, 2, 1, 2, 2, 3, 1, 1, 1, 2, 2, 2, 2, 2, 2, 1, 1, 3, 3, 3, 1, 2, 1, 2, 1, 2, 2, 2, 4, 2, 2, 2, 2, 1, 1, 1, 2, 2, 2, 2, 2, 2, 1, 2, 3, 2, 2, 4, 4, 2, 4, 4, 4, 2, 1, 2, 2, 4, 4, 1, 2, 1, 3, 2, 2, 2, 2, 2, 3, 2, 2, 3, 1, 2, 2, 4, 4, 1, 2, 1, 3, 1, 3, 1, 2, 2, 4, 4, 3, 4, 3, 1, 3, 2, 1, 2, 2, 2, 1, 2, 1, 2, 4, 2, 1, 2, 1, 2, 2, 1, 3, 3, 2, 1, 1, 1, 1, 1, 1, 2, 3, 2, 2, 1, 3, 1, 1, 2, 1, 1, 4, 2, 3, 1, 3, 1, 1, 2, 1, 2, 2, 2, 1, 1, 1, 1, 3, 1, 1, 2, 1, 1, 1, 2, 1, 1, 2, 1, 1, 2, 1, 2, 2, 2, 2, 1, 2, 2, 2, 2, 2, 2, 2, 1, 2, 2, 2, 2, 2, 2, 2, 1, 2, 2, 2, 2, 2, 2, 1, 1, 2, 1, 1, 1, 2, 2, 2, 2, 1, 4, 3, 2, 2, 1, 3, 4, 2, 2, 2, 1, 2, 2, 2, 1, 3, 2, 3, 2, 2, 3, 2, 2, 2, 2, 3, 2, 2, 2, 2, 2, 3, 2, 1, 2, 2, 2, 1, 1, 1, 2, 3, 1, 2, 1, 2, 1, 3, 2, 2, 2, 1, 1, 2, 3, 3, 2, 3, 1, 2, 1, 1, 2, 1, 1, 2, 1, 1, 1, 1, 2, 4, 2, 2, 3, 3, 2, 2, 2, 1, 4, 2, 2, 2, 3, 3, 3, 1, 2, 2, 2, 2, 2, 2, 4, 2, 2, 2, 2, 2, 2, 1, 2, 3, 2, 1, 1, 1, 1, 4, 2, 2, 2, 2, 3, 3, 3, 2, 2, 3, 4, 3, 1, 2, 2, 4, 1, 2, 1, 3, 3, 4, 3, 1, 2, 2, 2, 2, 1, 3, 1, 3, 2, 2, 2, 1, 1, 2, 2, 2, 1, 3, 2, 1, 2, 3, 3, 3, 3, 3, 1, 1, 3, 3, 1, 4, 1, 2, 3, 1, 2, 2, 4, 3, 2, 4, 2, 2, 2, 2, 3]
absences = [4, 2, 6, 0, 0, 6, 0, 2, 0, 0, 2, 0, 0, 0, 0, 6, 10, 2, 2, 6, 0, 0, 0, 2, 2, 6, 8, 0, 2, 4, 0, 2, 0, 0, 4, 4, 0, 4, 2, 8, 16, 8, 0, 0, 14, 4, 6, 2, 4, 2, 0, 0, 4, 0, 0, 2, 0, 8, 0, 2, 0, 0, 0, 0, 0, 2, 0, 0, 0, 6, 2, 0, 2, 0, 4, 0, 0, 1, 0, 14, 0, 2, 4, 2, 2, 4, 6, 4, 6, 6, 2, 6, 0, 2, 2, 4, 6, 0, 4, 2, 12, 0, 2, 16, 0, 10, 4, 4, 8, 2, 4, 4, 12, 10, 4, 6, 4, 6, 14, 2, 0, 6, 2, 4, 0, 2, 0, 0, 8, 4, 0, 10, 8, 6, 2, 12, 4, 12, 2, 4, 2, 0, 2, 10, 8, 4, 0, 6, 2, 6, 24, 0, 4, 2, 4, 22, 0, 0, 2, 6, 6, 16, 0, 0, 6, 2, 6, 0, 0, 14, 6, 4, 0, 0, 8, 4, 2, 2, 0, 10, 0, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 4, 8, 4, 4, 0, 0, 32, 8, 6, 0, 0, 10, 6, 6, 0, 16, 0, 0, 8, 4, 16, 30, 0, 2, 4, 0, 21, 6, 14, 2, 4, 2, 0, 4, 15, 0, 10, 6, 2, 16, 10, 4, 0, 0, 12, 0, 9, 4, 4, 2, 0, 2, 0, 0, 0, 0, 0, 2, 0, 0, 4, 0, 18, 16, 14, 26, 6, 4, 10, 4, 2, 14, 16, 8, 4, 4, 8, 0, 7, 4, 2, 2, 10, 10, 10, 7, 4, 2, 12, 8, 0, 8, 4, 4, 2, 0, 0, 2, 2, 0, 4, 2, 4, 4, 4, 2, 0, 2, 8, 2, 2, 2, 2, 0, 8, 6, 0, 8, 4, 12, 16, 10, 2, 2, 8, 6, 6, 15, 6, 2, 8, 0, 0, 10, 22, 18, 2, 0, 12, 10, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 8, 2, 8, 9, 0, 4, 2, 14, 0, 2, 2, 12, 2, 2, 4, 0, 0, 0, 0, 0, 0, 2, 0, 4, 2, 0, 0, 2, 0, 6, 8, 0, 6, 8, 0, 4, 0, 0, 6, 18, 0] 
previous_grade = [11, 11, 13, 14, 13, 12, 12, 13, 16, 12, 14, 12, 13, 12, 14, 17, 13, 14, 8, 12, 13, 12, 13, 10, 11, 11, 12, 11, 12, 11, 11, 15, 14, 12, 12, 11, 14, 13, 12, 13, 11, 11, 15, 10, 11, 11, 12, 17, 12, 12, 13, 14, 9, 12, 12, 13, 14, 15, 13, 15, 16, 10, 13, 13, 12, 15, 12, 9, 10, 15, 11, 9, 11, 13, 11, 11, 11, 13, 9, 11, 11, 9, 11, 12, 12, 11, 11, 15, 10, 9, 11, 13, 13, 14, 12, 13, 11, 12, 13, 13, 9, 16, 13, 10, 16, 10, 10, 14, 10, 15, 14, 11, 10, 17, 9, 14, 15, 14, 11, 13, 14, 13, 12, 13, 11, 9, 11, 10, 14, 12, 11, 9, 10, 12, 12, 13, 9, 11, 11, 14, 9, 13, 11, 11, 11, 9, 10, 14, 9, 11, 8, 13, 11, 13, 11, 7, 12, 10, 11, 12, 11, 9, 11, 9, 10, 13, 9, 13, 8, 8, 10, 10, 10, 8, 8, 6, 9, 8, 8, 7, 10, 17, 12, 16, 9, 17, 9, 13, 14, 11, 12, 9, 9, 11, 10, 12, 18, 13, 15, 13, 9, 14, 13, 9, 12, 11, 11, 10, 12, 15, 13, 11, 15, 10, 14, 12, 15, 13, 13, 9, 11, 15, 13, 12, 12, 12, 13, 11, 11, 16, 9, 10, 13, 12, 10, 12, 13, 9, 16, 8, 18, 11, 10, 15, 12, 13, 13, 13, 9, 12, 16, 10, 13, 10, 8, 7, 8, 8, 14, 10, 11, 13, 9, 7, 9, 14, 14, 15, 12, 14, 15, 11, 14, 11, 9, 10, 16, 10, 12, 8, 9, 12, 8, 11, 8, 13, 12, 10, 12, 15, 10, 10, 12, 12, 11, 13, 16, 10, 11, 12, 15, 10, 11, 12, 12, 8, 16, 11, 11, 12, 9, 12, 16, 13, 17, 14, 16, 12, 9, 12, 12, 15, 8, 10, 10, 11, 13, 17, 13, 12, 13, 12, 18, 13, 15, 17, 16, 18, 19, 15, 15, 13, 14, 17, 18, 15, 13, 7, 16, 18, 10, 15, 10, 10, 12, 12, 16, 15, 12, 15, 12, 10, 11, 12, 15, 14, 12, 12, 9, 10, 8, 10, 13, 11, 18, 14, 14, 14, 18, 10, 12, 14, 12, 11, 10, 9, 15, 14, 11, 9, 13, 13, 13, 14, 14, 12, 16, 12, 12] 
result = [11, 11, 12, 14, 13, 13, 13, 13, 17, 13, 14, 13, 12, 13, 15, 17, 14, 14, 7, 12, 14, 12, 14, 10, 10, 12, 12, 11, 13, 12, 11, 15, 15, 12, 12, 11, 14, 13, 12, 12, 10, 11, 15, 10, 11, 11, 13, 17, 13, 12, 13, 16, 9, 12, 13, 12, 15, 16, 14, 16, 16, 16, 10, 13, 12, 16, 12, 10, 11, 15, 11, 10, 11, 14, 11, 11, 11, 13, 10, 11, 12, 9, 11, 13, 12, 12, 11, 15, 11, 10, 11, 13, 12, 14, 12, 13, 11, 12, 13, 13, 8, 16, 12, 10, 16, 10, 10, 14, 11, 14, 14, 11, 10, 18, 10, 14, 16, 15, 11, 14, 14, 13, 13, 13, 11, 9, 11, 11, 15, 13, 12, 8, 11, 13, 12, 14, 11, 11, 11, 15, 10, 13, 12, 11, 11, 10, 10, 14, 9, 11, 9, 13, 11, 13, 11, 6, 12, 10, 11, 13, 11, 8, 11, 0, 10, 13, 11, 13, 8, 10, 11, 11, 1, 10, 9, 8, 10, 8, 8, 8, 11, 18, 13, 17, 10, 18, 10, 13, 15, 11, 14, 10, 11, 13, 11, 13, 17, 14, 16, 14, 11, 16, 14, 10, 13, 12, 12, 10, 12, 16, 14, 12, 16, 11, 15, 12, 15, 13, 13, 8, 12, 15, 13, 12, 12, 12, 13, 11, 11, 15, 10, 10, 13, 13, 11, 12, 14, 10, 16, 8, 17, 11, 11, 16, 12, 13, 13, 14, 9, 12, 16, 10, 13, 10, 10, 7, 8, 9, 15, 10, 11, 13, 8, 8, 10, 15, 14, 15, 12, 15, 15, 12, 15, 11, 10, 11, 16, 11, 13, 5, 10, 11, 7, 10, 6, 12, 13, 10, 13, 17, 11, 11, 14, 14, 13, 14, 16, 10, 12, 12, 15, 11, 12, 13, 13, 9, 16, 14, 12, 14, 10, 12, 16, 13, 18, 15, 16, 12, 10, 12, 13, 15, 10, 10, 11, 10, 13, 18, 13, 14, 14, 12, 18, 14, 15, 17, 16, 18, 19, 15, 15, 13, 14, 17, 17, 15, 13, 8, 16, 18, 11, 15, 11, 11, 15, 14, 17, 17, 15, 17, 14, 10, 13, 14, 17, 17, 13, 14, 11, 11, 9, 10, 13, 10, 17, 15, 14, 13, 17, 10, 13, 15, 11, 12, 10, 10, 15, 15, 12, 12, 14, 14, 15, 15, 16, 13, 17, 14, 14]


binary_results = to_binary_results(result)


test_study_hours = [3, 3, 3, 3, 2, 2, 1, 1, 3, 2, 2, 2, 3, 2, 2, 3, 1, 2, 3, 1, 1, 2, 1, 2, 1, 2, 1, 1, 2, 1, 2, 3, 2, 1, 1, 4, 2, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 1, 3, 1, 2, 2, 2, 3, 3, 2, 2, 1, 4, 3, 2, 1, 2, 3, 1, 2, 1, 2, 1, 2, 2, 2, 1, 1, 1, 3, 1, 1, 2, 1, 1, 1, 1, 2, 1, 2, 1, 3, 3, 1, 1, 2, 2, 1, 2, 1, 1, 4, 2, 1, 1, 1, 4, 4, 3, 1, 2, 3, 1, 2, 2, 2, 2, 1, 1, 2, 2, 1, 2, 2, 2, 2, 2, 4, 2, 3, 1, 3, 1, 1, 1, 2, 2, 2, 1, 2, 4, 1, 3, 2, 1, 2, 3, 1, 1, 2, 2, 1, 2, 2, 2, 2, 2, 1, 1, 3, 1, 2, 1, 1, 1, 2, 2, 1, 1, 1, 1, 1, 1, 2, 1, 1, 2, 1, 1, 1, 1, 2, 2, 1, 1, 2, 1, 1, 1, 3, 2, 2, 1, 1, 2, 2, 1, 2, 2, 1, 2, 2, 1, 1, 1, 2, 3, 2, 2, 1, 4, 2, 2, 2, 2, 3, 2, 2, 2, 2, 1, 3, 2, 2, 2, 2, 2, 3, 1, 1, 2, 1, 3, 1, 3, 3, 2, 2, 2, 2, 2, 1, 2, 1, 1, 3, 2, 1, 3, 2, 2, 1, 1]
test_absences = [1, 4, 5, 4, 1, 4, 5, 3, 5, 3, 2, 4, 4, 3, 4, 3, 5, 5, 2, 4, 4, 4, 5, 1, 5, 5, 2, 5, 5, 1, 2, 5, 5, 5, 5, 1, 4, 2, 2, 3, 4, 3, 5, 2, 2, 5, 4, 5, 3, 4, 1, 1, 5, 4, 4, 4, 2, 2, 3, 1, 5, 2, 2, 2, 5, 5, 5, 4, 2, 4, 3, 1, 5, 4, 4, 3, 4, 5, 3, 1, 5, 2, 3, 4, 1, 1, 4, 3, 2, 3, 4, 2, 1, 3, 5, 3, 4, 4, 5, 1, 5, 1, 5, 3, 5, 1, 5, 3, 3, 5, 1, 1, 4, 5, 1, 3, 3, 2, 2, 1, 2, 5, 2, 3, 5, 2, 5, 5, 3, 5, 5, 3, 1, 5, 3, 5, 5, 5, 5, 5, 1, 1, 5, 5, 5, 5, 5, 5, 2, 3, 5, 5, 1, 4, 5, 4, 3, 5, 5, 5, 4, 2, 5, 1, 5, 5, 5, 5, 5, 3, 3, 4, 5, 1, 5, 4, 2, 5, 2, 3, 3, 5, 5, 5, 3, 5, 3, 5, 4, 5, 3, 5, 1, 4, 4, 1, 5, 4, 4, 1, 1, 4, 2, 3, 5, 2, 2, 5, 2, 3, 4, 1, 4, 2, 5, 5, 5, 3, 4, 5, 3, 1, 3, 3, 5, 1, 4, 5, 3, 3, 1, 1, 4, 3, 2, 1, 1, 2, 5, 3, 5, 3, 4, 1, 5, 5, 1, 5, 2, 5]
test_previous_grade = [12, 16, 14, 13, 12, 15, 16, 11, 13, 12, 11, 14, 17, 15, 17, 10, 15, 10, 18, 17, 14, 11, 17, 10, 13, 11, 12, 10, 10, 17, 8, 11, 11, 10, 6, 14, 9, 10, 7, 11, 11, 16, 0, 9, 13, 9, 10, 9, 11, 10, 16, 13, 15, 11, 10, 8, 8, 10, 14, 11, 10, 9, 10, 12, 14, 11, 11, 8, 9, 13, 12, 12, 12, 11, 14, 8, 11, 13, 8, 10, 7, 9, 9, 10, 10, 10, 7, 10, 10, 9, 9, 9, 11, 8, 10, 9, 9, 13, 14, 11, 13, 16, 7, 12, 8, 14, 13, 11, 9, 11, 9, 17, 17, 9, 7, 6, 6, 8, 16, 14, 5, 7, 8, 10, 8, 6, 9, 14, 14, 9, 9, 11, 10, 10, 7, 15, 12, 11, 14, 13, 11, 10, 11, 9, 11, 9, 11, 9, 15, 11, 10, 18, 13, 14, 9, 11, 11, 14, 10, 9, 13, 12, 9, 9, 13, 0, 9, 10, 7, 0, 11, 8, 8, 9, 5, 9, 11, 11, 10, 9, 9, 10, 9, 8, 8, 6, 11, 7, 8, 6, 10, 10, 8, 13, 12, 13, 18, 17, 18, 0, 11, 13, 13, 8, 12, 0, 10, 0, 18, 11, 10, 11, 0, 14, 11, 10, 12, 14, 13, 17, 15, 12, 14, 13, 10, 16, 8, 10, 5, 10, 11, 8, 17, 11, 8, 14, 16, 9, 18, 7, 15, 8, 7, 17, 9, 9, 11, 15, 12, 10, 11]
test_result = [17, 17, 14, 13, 15, 16, 11, 13, 12, 12, 15, 17, 15, 17, 10, 15, 11, 18, 17, 14, 11, 17, 10, 13, 11, 12, 10, 11, 17, 9, 11, 11, 10, 7, 14, 11, 10, 8, 12, 12, 16, 0, 9, 14, 8, 11, 9, 11, 9, 17, 13, 15, 11, 11, 8, 8, 9, 15, 11, 13, 10, 11, 14, 14, 12, 11, 8, 11, 14, 13, 13, 12, 12, 16, 10, 11, 14, 8, 11, 8, 10, 10, 11, 9, 11, 8, 11, 10, 10, 9, 10, 10, 9, 10, 10, 9, 13, 14, 10, 14, 16, 7, 13, 9, 14, 13, 11, 10, 10, 9, 18, 17, 10, 7, 8, 7, 10, 16, 15, 8, 0, 8, 10, 8, 6, 8, 16, 14, 10, 9, 11, 9, 10, 8, 16, 12, 10, 14, 12, 11, 10, 11, 11, 12, 8, 12, 8, 16, 11, 11, 18, 13, 13, 10, 12, 10, 13, 11, 10, 10, 13, 10, 10, 12, 0, 10, 9, 9, 0, 9, 8, 8, 9, 7, 10, 10, 10, 11, 11, 10, 9, 10, 8, 7, 0, 11, 8, 0, 8, 9, 10, 7, 14, 13, 14, 18, 17, 18, 0, 11, 14, 14, 10, 13, 0, 10, 0, 18, 12, 11, 12, 0, 15, 11, 10, 12, 15, 14, 18, 15, 13, 15, 13, 9, 16, 9, 10, 0, 10, 12, 9, 17, 12, 9, 14, 16, 9, 19, 0, 16, 0, 0, 15, 11, 10, 10, 16, 9, 10, 11]

binary_test_result = to_binary_results(test_result)

# normalize factors for raw inputs (used instead of applying sigmoid to inputs)
np.random.seed(1)
max_study = max(study_hours + test_study_hours)
max_absence = max(absences + test_absences)
max_prev = max(previous_grade + test_previous_grade)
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
    def __init__(self, weights, bias):
        self.weights = [weight(value) for value in weights]
        self.bias = bias
        self.output = 0
        self.error = 0

    def feedforward(self, inputs):
        total = np.dot([connection.weight for connection in self.weights], inputs) + self.bias
        self.input_sum = total
        self.output = sigmoid(total)
        return self.output

class input_neuron(neuron):
    def __init__(self):
        super().__init__([], 0)

    def set_input(self, value):
        self.output = value

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    sig = 1 / (1 + np.exp(-x))
    return sig * (1 - sig)

net = [
    [input_neuron(), input_neuron(), input_neuron()],
    [neuron(list(np.random.uniform(-0.5, 0.5, 3)), float(np.random.uniform(-0.5, 0.5))),
     neuron(list(np.random.uniform(-0.5, 0.5, 3)), float(np.random.uniform(-0.5, 0.5))),
     neuron(list(np.random.uniform(-0.5, 0.5, 3)), float(np.random.uniform(-0.5, 0.5))),
     neuron(list(np.random.uniform(-0.5, 0.5, 3)), float(np.random.uniform(-0.5, 0.5)))],
    [neuron(list(np.random.uniform(-0.5, 0.5, 4)), float(np.random.uniform(-0.5, 0.5))),
     neuron(list(np.random.uniform(-0.5, 0.5, 4)), float(np.random.uniform(-0.5, 0.5)))],
    [neuron(list(np.random.uniform(-0.5, 0.5, 2)), float(np.random.uniform(-0.5, 0.5)))]
]
def print_weights(network):
    for layer_idx, layer in enumerate(network):
        print(f"Layer {layer_idx}:")
        for neuron_idx, n in enumerate(layer):
            if hasattr(n, 'weights'):
                print(f"  Neuron {neuron_idx}: weights={[connection.weight for connection in n.weights]}, bias={n.bias}")
            else:
                print(f"  Item {neuron_idx}: {n}")


def main():
    total_error = 0.0
    max_accuracy = 0.0
    train_correct = 0
    train_count = 0
    print_weights(net)
    for i in range(1000000):
        target = binary_results[i % len(binary_results)]
        # use normalized raw inputs (don't apply sigmoid to inputs)
        net[0][0].set_input(study_hours[i % len(study_hours)] / max_study)
        net[0][1].set_input(absences[i % len(absences)] / max_absence)
        net[0][2].set_input(previous_grade[i % len(previous_grade)] / max_prev)
        # feedforward
        '''
        net[1][0].feedforward(net[0])
        net[1][1].feedforward(net[0])
        net[1][2].feedforward(net[0])
        net[1][3].feedforward(net[0])
        net[2][0].feedforward([net[1][0].output, net[1][1].output, net[1][2].output, net[1][3].output])
        net[2][1].feedforward([net[1][0].output, net[1][1].output, net[1][2].output, net[1][3].output])
        net[3][0].feedforward([net[2][0].output, net[2][1].output])
        '''
        ## this is at the same time as the above three lines, but more general for any number of layers and neurons
        for k in range(len(net[1])):
            net[1][k].feedforward([current_neuron.output for current_neuron in net[0]])

        for k in range(2, len(net)):
            for j in range(len(net[k])):
                net[k][j].feedforward([neuron.output for neuron in net[k-1]])

        # calculate the error
        #error = (net[3][0].output - target) ** 2
        error = - (target * np.log(net[3][0].output + 1e-15) + (1 - target) * np.log(1 - net[3][0].output + 1e-15))  # Binary Cross-Entropy Loss
        total_error += error

        pred = 1 if net[3][0].output >= 0.5 else 0
        if pred == target:
            train_correct += 1
        train_count += 1

        # backpropagation
        #d_error_d_output = 2 * (net[3][0].output - target)
        d_error_d_output =  (net[3][0].output - target) / (net[3][0].output * (1 - net[3][0].output) + 1e-15)  # derivative of BCE with sigmoid output
        d_output_d_input = sigmoid_derivative(net[3][0].input_sum)
        d_error_d_input = d_error_d_output * d_output_d_input

        for j in range(2):
            net[3][0].weights[j].update(d_error_d_input, net[2][j].output)
        net[3][0].bias -= lr * d_error_d_input

        for k in range(len(net) - 2, 0, -1):
            for j in range(len(net[k])):
                downstream_error = sum(
                    net[k + 1][n].weights[j].weight *
                    net[k + 1][n].weights[j].error
                    for n in range(len(net[k + 1]))
                )

                delta = downstream_error * sigmoid_derivative(net[k][j].input_sum)
                net[k][j].error = delta

                for m in range(len(net[k][j].weights)):
                    net[k][j].weights[m].update(delta, net[k - 1][m].output)

                net[k][j].bias -= lr * delta

        # Commit staged weight updates.
        for layer in net[1:]:
            for current_neuron in layer:
                for connection in current_neuron.weights:
                    connection.set_new_weight()

            

        ''' MANUAL BACKPROPAGATION (for reference, not used in the current implementation)
        # backpropagate to hidden layer 2
        d_error_d_hidden2_0 = d_error_d_input * net[3][0].weights[0].weight #
        d_error_d_hidden2_1 = d_error_d_input * net[3][0].weights[1].weight
        d_hidden2_0_d_input = sigmoid_derivative(net[2][0].input_sum) #
        d_hidden2_1_d_input = sigmoid_derivative(net[2][1].input_sum)
        d_error_d_input_hidden2_0 = d_error_d_hidden2_0 * d_hidden2_0_d_input #
        d_error_d_input_hidden2_1 = d_error_d_hidden2_1 * d_hidden2_1_d_input
        net[2][0].weights[0].update(d_error_d_input_hidden2_0, net[1][0].output) #
        net[2][0].weights[1].update(d_error_d_input_hidden2_0, net[1][1].output)
        net[2][0].weights[2].update(d_error_d_input_hidden2_0, net[1][2].output)
        net[2][0].weights[3].update(d_error_d_input_hidden2_0, net[1][3].output)
        net[2][0].bias -= lr * d_error_d_input_hidden2_0
        net[2][1].weights[0].update(d_error_d_input_hidden2_1, net[1][0].output)
        net[2][1].weights[1].update(d_error_d_input_hidden2_1, net[1][1].output)
        net[2][1].weights[2].update(d_error_d_input_hidden2_1, net[1][2].output)
        net[2][1].weights[3].update(d_error_d_input_hidden2_1, net[1][3].output)
        net[2][1].bias -= lr * d_error_d_input_hidden2_1
        
        # backpropagate to hidden layer 1
        d_error_d_hidden1_0 = d_error_d_input_hidden2_0 * net[2][0].weights[0].weight + d_error_d_input_hidden2_1 * net[2][1].weights[0].weight
        d_error_d_hidden1_1 = d_error_d_input_hidden2_0 * net[2][0].weights[1].weight + d_error_d_input_hidden2_1 * net[2][1].weights[1].weight
        d_error_d_hidden1_2 = d_error_d_input_hidden2_0 * net[2][0].weights[2].weight + d_error_d_input_hidden2_1 * net[2][1].weights[2].weight
        d_error_d_hidden1_3 = d_error_d_input_hidden2_0 * net[2][0].weights[3].weight + d_error_d_input_hidden2_1 * net[2][1].weights[3].weight
        d_hidden1_0_d_input = sigmoid_derivative(net[1][0].input_sum)
        d_hidden1_1_d_input = sigmoid_derivative(net[1][1].input_sum)
        d_hidden1_2_d_input = sigmoid_derivative(net[1][2].input_sum)
        d_hidden1_3_d_input = sigmoid_derivative(net[1][3].input_sum)
        d_error_d_input_hidden1_0 = d_error_d_hidden1_0 * d_hidden1_0_d_input
        d_error_d_input_hidden1_1 = d_error_d_hidden1_1 * d_hidden1_1_d_input
        d_error_d_input_hidden1_2 = d_error_d_hidden1_2 * d_hidden1_2_d_input
        d_error_d_input_hidden1_3 = d_error_d_hidden1_3 * d_hidden1_3_d_input

        # update weights for hidden layer 1 (connections from input layer net[0])
        for j in range(3):
            net[1][0].weights[j].update(d_error_d_input_hidden1_0, net[0][j])
            net[1][1].weights[j].update(d_error_d_input_hidden1_1, net[0][j])
            net[1][2].weights[j].update(d_error_d_input_hidden1_2, net[0][j])
            net[1][3].weights[j].update(d_error_d_input_hidden1_3, net[0][j])
        net[1][0].bias -= lr * d_error_d_input_hidden1_0
        net[1][1].bias -= lr * d_error_d_input_hidden1_1
        net[1][2].bias -= lr * d_error_d_input_hidden1_2
        net[1][3].bias -= lr * d_error_d_input_hidden1_3
        '''
        # update the weights and bias

        if i % 400 == 0:
            # Validation: use up to 250 samples from the end of the dataset (if available)
            total_samples = len(binary_test_result)
            if total_samples == 0:
                print("No data available for validation.")
            else:
                val_loss = 0.0
                correct = 0
                for vi in range(0, total_samples):
                    target = binary_test_result[vi]
                    inp = [test_study_hours[vi] / max_study,
                        test_absences[vi] / max_absence,
                        test_previous_grade[vi] / max_prev]
                    for input_index, value in enumerate(inp):
                        net[0][input_index].set_input(value)
                    # feedforward
                    input_outputs = [current_neuron.output for current_neuron in net[0]]
                    net[1][0].feedforward(input_outputs)
                    net[1][1].feedforward(input_outputs)
                    net[1][2].feedforward(input_outputs)
                    net[1][3].feedforward(input_outputs)
                    net[2][0].feedforward([net[1][0].output, net[1][1].output, net[1][2].output, net[1][3].output])
                    net[2][1].feedforward([net[1][0].output, net[1][1].output, net[1][2].output, net[1][3].output])
                    out = net[3][0].feedforward([net[2][0].output, net[2][1].output])
                    val_loss += (out - target) ** 2
                    pred = 1 if out >= 0.5 else 0
                    if pred == target:
                        correct += 1
                val_loss /= total_samples
                val_acc = correct / total_samples
                train_acc = train_correct / train_count if train_count else 0.0
                print(f"Validation on {total_samples} samples: MSE={val_loss:.6f}, Val Accuracy={val_acc:.4f}, Train Accuracy={train_acc:.4f} at iteration {i}, Train MSE={total_error/(400):.6f}")
                max_accuracy = max(max_accuracy, val_acc)
                total_error = 0.0
                train_correct = 0
                train_count = 0
    print_weights(net)
    print(f"Max validation accuracy achieved: {max_accuracy:.4f}")
    print("Predictions:")
    for i in range(len(binary_results)):     
            net[0][0].set_input(study_hours[i % len(study_hours)] / max_study)
            net[0][1].set_input(absences[i % len(absences)] / max_absence)
            net[0][2].set_input(previous_grade[i % len(previous_grade)] / max_prev)
        # feedforward
            input_outputs = [current_neuron.output for current_neuron in net[0]]
            net[1][0].feedforward(input_outputs)
            net[1][1].feedforward(input_outputs)
            net[1][2].feedforward(input_outputs)
            net[1][3].feedforward(input_outputs)
            net[2][0].feedforward([net[1][0].output, net[1][1].output, net[1][2].output, net[1][3].output])
            net[2][1].feedforward([net[1][0].output, net[1][1].output, net[1][2].output, net[1][3].output])
            output = net[3][0].feedforward([net[2][0].output, net[2][1].output])
            print(f"Test case {i}: Predicted={output:.4f}, Actual={binary_results[i]}")
main()
