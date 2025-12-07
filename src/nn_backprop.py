import numpy as np


class NeuralNetwork:
    def __init__(self, input_size, hidden_size, output_size=1, learning_rate=0.01):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.learning_rate = learning_rate

        self.W1 = np.random.randn(input_size, hidden_size) * np.sqrt(2.0 / input_size)
        self.b1 = np.zeros((1, hidden_size))
        self.W2 = np.random.randn(hidden_size, output_size) * np.sqrt(2.0 / hidden_size)
        self.b2 = np.zeros((1, output_size))

        self.losses = []

    def sigmoid(self, z):
        return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

    def sigmoid_derivative(self, a):
        return a * (1 - a)

    def forward(self, X):
        self.z1 = np.dot(X, self.W1) + self.b1
        self.a1 = self.sigmoid(self.z1)
        self.z2 = np.dot(self.a1, self.W2) + self.b2
        self.a2 = self.sigmoid(self.z2)

        return self.a2

    def backward(self, X, y, output):
        m = X.shape[0]

        d_output = output - y
        d_W2 = (1 / m) * np.dot(self.a1.T, d_output)
        d_b2 = (1 / m) * np.sum(d_output, axis=0, keepdims=True)

        d_hidden = np.dot(d_output, self.W2.T) * self.sigmoid_derivative(self.a1)
        d_W1 = (1 / m) * np.dot(X.T, d_hidden)
        d_b1 = (1 / m) * np.sum(d_hidden, axis=0, keepdims=True)

        self.W2 -= self.learning_rate * d_W2
        self.b2 -= self.learning_rate * d_b2
        self.W1 -= self.learning_rate * d_W1
        self.b1 -= self.learning_rate * d_b1

    def compute_loss(self, y, output):
        m = y.shape[0]
        epsilon = 1e-7
        output_clipped = np.clip(output, epsilon, 1 - epsilon)
        loss = (
            -1
            / m
            * np.sum(y * np.log(output_clipped) + (1 - y) * np.log(1 - output_clipped))
        )
        return loss

    def train(self, X, y, epochs=100, batch_size=32):
        m = X.shape[0]

        for epoch in range(epochs):
            permutation = np.random.permutation(m)
            X_shuffled = X[permutation]
            y_shuffled = y[permutation]

            for i in range(0, m, batch_size):
                X_batch = X_shuffled[i : i + batch_size]
                y_batch = y_shuffled[i : i + batch_size]

                output = self.forward(X_batch)
                self.backward(X_batch, y_batch, output)

            full_output = self.forward(X)
            loss = self.compute_loss(y, full_output)
            self.losses.append(loss)

            if epoch % 10 == 0:
                print(f"Epoch {epoch}, Loss: {loss:.4f}")

    def predict(self, X):
        output = self.forward(X)
        return (output > 0.5).astype(int)

    def predict_proba(self, X):
        return self.forward(X)
