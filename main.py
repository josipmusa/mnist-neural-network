import time
from torchvision import datasets, transforms
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)


class Layer:
    def __init__(self, num_neurons, num_inputs_per_neuron, activation):
        self.weights = np.random.randn(num_inputs_per_neuron, num_neurons) * 0.01
        self.weights = self.weights.astype(np.float32)
        self.biases = np.zeros((1, num_neurons), dtype=np.float32)
        self.activation_name = activation
        self.outputs = None
        self.inputs = None

    def forward(self, inputs):
        self.inputs = inputs
        Z = np.dot(inputs, self.weights) + self.biases
        A = self._activate(Z)
        self.outputs = A
        return self.outputs

    def backward(self, previous_error, learning_rate):
        delta = previous_error * self._activation_derivative()

        weight_gradient_descent = np.dot(self.inputs.T, delta)
        bias_gradient_descent = np.sum(delta, axis=0, keepdims=True)

        self.weights -= learning_rate * weight_gradient_descent
        self.biases -= learning_rate * bias_gradient_descent

        return self._calculate_error_loss(delta)

    def _activation_derivative(self):
        if self.activation_name == "relu":
            return (self.outputs > 0).astype(float)
        elif self.activation_name == "softmax":
            return np.ones_like(
                self.outputs)  # softmax + cross entropy is a special case where the derivative + cross entropy comes out to delta, so no need to calculate it, just return 1s to keep result same
        else:
            raise ValueError(f"Unknown activation function: {self.activation_name}")

    def _activate(self, Z):
        if self.activation_name == "relu":
            return np.maximum(0, Z)
        elif self.activation_name == "softmax":
            Z_shifted = Z - np.max(Z, axis=1, keepdims=True)
            exp_Z = np.exp(np.clip(Z_shifted, -500, 500))
            return exp_Z / np.sum(exp_Z, axis=1, keepdims=True)
        else:
            raise ValueError(f"Unknown activation function: {self.activation_name}")

    def _calculate_error_loss(self, delta):
        return np.dot(delta, self.weights.T)


class NeuralNetwork:
    def __init__(self, layers, learning_rate=0.0005, epochs=10):
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.loss_history = []
        self.layers = []

        for i in range(len(layers) - 1):
            activation = "relu" if i < len(layers) - 2 else "softmax"
            self.layers.append(Layer(layers[i + 1], layers[i], activation))

    def train(self, X, Y, batch_size=128):
        for epoch in range(self.epochs):
            X_shuffled, Y_shuffled = self._shuffle_training_set(X, Y)
            total_loss = 0

            for start in range(0, X.shape[0], batch_size):
                end = start + batch_size
                X_batch = X_shuffled[start:end]
                Y_batch = Y_shuffled[start:end]

                activations = self._forward_pass(X_batch)

                output_error_loss = activations - Y_batch  # this stays the same as mse with cross-entropy + softmax because of the math
                batch_loss = self._cross_entropy_loss(Y_batch, activations)
                total_loss += batch_loss * X_batch.shape[0]

                self._backward_pass(output_error_loss)

            epoch_loss = total_loss / X.shape[0]
            self.loss_history.append(epoch_loss)
            print(f"Epoch {epoch}, Cross-Entropy Loss: {epoch_loss}")

    def predict(self, X):
        return self._forward_pass(X)

    def _forward_pass(self, X):
        activations = X
        for layer in self.layers:
            activations = layer.forward(activations)
        return activations

    def _backward_pass(self, output_error_loss):
        previous_error = output_error_loss
        for i in reversed(range(len(self.layers))):
            previous_error = self.layers[i].backward(previous_error, self.learning_rate)
        return previous_error

    def _cross_entropy_loss(self, y_true, y_pred):
        eps = 1e-15
        y_pred = np.clip(y_pred.astype(np.float32), eps, 1 - eps)
        return -np.sum(y_true * np.log(y_pred)) / y_true.shape[0]

    def _shuffle_training_set(self, X, Y):
        n_samples = X.shape[0]
        indices = np.arange(n_samples)
        np.random.shuffle(indices)
        return X[indices], Y[indices]


def _visualize(neural_network, predicted_classes, true_classes, X_test):
    plt.figure(figsize=(8, 5))
    plt.plot(neural_network.loss_history, marker='o')
    plt.xlabel('Epoch')
    plt.ylabel('Cross-Entropy Loss')
    plt.title('Training Loss Curve')
    plt.grid(True)
    plt.savefig("loss_curve.png")
    plt.close()

    num_samples = 10
    indices = np.random.choice(X_test.shape[0], num_samples, replace=False)

    plt.figure(figsize=(15, 4))
    for i, idx in enumerate(indices):
        plt.subplot(2, 5, i + 1)
        plt.imshow(X_test[idx].reshape(28, 28), cmap='gray')
        plt.title(f"True: {true_classes[idx]}\nPred: {predicted_classes[idx]}")
        plt.axis('off')
    plt.suptitle("Sample MNIST Predictions")
    plt.tight_layout()
    plt.savefig("sample_predictions.png")  # Save to file
    plt.close()


def _data_cleanup(mnist_train, mnist_test):
    X_train = mnist_train.data.numpy().astype(np.float32)
    X_test = mnist_test.data.numpy().astype(np.float32)
    X_train = X_train.reshape(X_train.shape[0], -1)
    X_test = X_test.reshape(X_test.shape[0], -1)

    X_train /= 255.0
    X_test /= 255.0
    return X_train, X_test


def main():
    mnist_train = datasets.MNIST(root='data', train=True, download=True, transform=transforms.ToTensor())
    mnist_test = datasets.MNIST(root='data', train=False, download=True, transform=transforms.ToTensor())

    num_classes = 10
    X_train, X_test = _data_cleanup(mnist_train, mnist_test)
    y_train = mnist_train.targets.numpy()
    y_train_one_hot = np.eye(num_classes)[y_train]
    y_test = mnist_test.targets.numpy()
    y_test_one_hot = np.eye(num_classes)[y_test]

    layers = [784, 128, 10]
    neural_network = NeuralNetwork(layers)
    neural_network.train(X_train, y_train_one_hot)

    predictions = neural_network.predict(X_test)
    predicted_classes = np.argmax(predictions, axis=1)
    true_classes = np.argmax(y_test_one_hot, axis=1)
    accuracy = np.mean(predicted_classes == true_classes)
    print(f"Test Accuracy: {accuracy * 100:.2f}%")

    _visualize(neural_network, predicted_classes, true_classes, X_test)


if __name__ == "__main__":
    start_time = time.time()
    main()
    end_time = time.time()
    print(f"Processing took: {end_time - start_time:.2f}s")
