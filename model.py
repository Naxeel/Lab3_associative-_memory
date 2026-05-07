from typing import Dict, List, Tuple

import numpy as np


class Autoencoder:
    def __init__(self, input_size: int, hidden_size: int, bottleneck_size: int, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        self.w1 = rng.normal(0, 0.25, (input_size, hidden_size))
        self.b1 = np.zeros(hidden_size)
        self.w2 = rng.normal(0, 0.25, (hidden_size, bottleneck_size))
        self.b2 = np.zeros(bottleneck_size)
        self.w3 = rng.normal(0, 0.25, (bottleneck_size, hidden_size))
        self.b3 = np.zeros(hidden_size)
        self.w4 = rng.normal(0, 0.25, (hidden_size, input_size))
        self.b4 = np.zeros(input_size)

    @staticmethod
    def _tanh(x: np.ndarray) -> np.ndarray:
        return np.tanh(x)

    @staticmethod
    def _dtanh(x: np.ndarray) -> np.ndarray:
        t = np.tanh(x)
        return 1.0 - t * t

    @staticmethod
    def _sigmoid(x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-x))

    @staticmethod
    def _dsigmoid(out: np.ndarray) -> np.ndarray:
        return out * (1.0 - out)

    def forward(self, x: np.ndarray) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        z1 = x @ self.w1 + self.b1
        a1 = self._tanh(z1)
        z2 = a1 @ self.w2 + self.b2
        code = self._tanh(z2)
        z3 = code @ self.w3 + self.b3
        a3 = self._tanh(z3)
        z4 = a3 @ self.w4 + self.b4
        out = self._sigmoid(z4)
        cache = {"x": x, "z1": z1, "a1": a1, "z2": z2, "code": code, "z3": z3, "a3": a3, "out": out}
        return out, cache

    def train(
        self, x_input: np.ndarray, y_target: np.ndarray, epochs: int = 5000, lr: float = 0.08
    ) -> List[float]:
        losses = []
        n = x_input.shape[0]
        for epoch in range(epochs):
            out, c = self.forward(x_input)
            err = out - y_target
            loss = float(np.mean(err * err))
            losses.append(loss)

            d_out = (2.0 / n) * err
            d_z4 = d_out * self._dsigmoid(c["out"])

            d_w4 = c["a3"].T @ d_z4
            d_b4 = np.sum(d_z4, axis=0)

            d_a3 = d_z4 @ self.w4.T
            d_z3 = d_a3 * self._dtanh(c["z3"])
            d_w3 = c["code"].T @ d_z3
            d_b3 = np.sum(d_z3, axis=0)

            d_code = d_z3 @ self.w3.T
            d_z2 = d_code * self._dtanh(c["z2"])
            d_w2 = c["a1"].T @ d_z2
            d_b2 = np.sum(d_z2, axis=0)

            d_a1 = d_z2 @ self.w2.T
            d_z1 = d_a1 * self._dtanh(c["z1"])
            d_w1 = c["x"].T @ d_z1
            d_b1 = np.sum(d_z1, axis=0)

            self.w4 -= lr * d_w4
            self.b4 -= lr * d_b4
            self.w3 -= lr * d_w3
            self.b3 -= lr * d_b3
            self.w2 -= lr * d_w2
            self.b2 -= lr * d_b2
            self.w1 -= lr * d_w1
            self.b1 -= lr * d_b1

            if epoch % 1000 == 0:
                print(f"epoch={epoch:4d} loss={loss:.6f}")
        return losses

    def reconstruct(self, x: np.ndarray) -> np.ndarray:
        out, _ = self.forward(x)
        return out

    def compress(self, x: np.ndarray) -> np.ndarray:
        z1 = x @ self.w1 + self.b1
        a1 = self._tanh(z1)
        z2 = a1 @ self.w2 + self.b2
        return self._tanh(z2)

    def decompress(self, code: np.ndarray) -> np.ndarray:
        z3 = code @ self.w3 + self.b3
        a3 = self._tanh(z3)
        z4 = a3 @ self.w4 + self.b4
        return self._sigmoid(z4)
