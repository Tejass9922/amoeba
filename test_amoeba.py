import unittest
import numpy as np
from amoeba import Tensor, AdamW, causal_attention


def dense(q, k, v):
    scores = q @ k.T / np.sqrt(q.shape[1])
    scores[np.triu_indices(len(q), 1)] = -np.inf
    weights = np.exp(scores-scores.max(axis=1, keepdims=True))
    return (weights/weights.sum(axis=1, keepdims=True)) @ v


class TestAttention(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(317)
        self.x = [self.rng.normal(size=(11, d)) for d in (7, 7, 5)]

    def test_mask_and_edges(self):
        for scale in [1, 35]:
            x = [a*scale for a in self.x]
            for b in [1, 4, 11, 20]:
                out = causal_attention(*map(Tensor, x), block=b)
                np.testing.assert_allclose(out.data, dense(*x), atol=1e-10)

    def test_attention_vjp(self):
        g = self.rng.normal(size=(11, 5))
        inputs = list(map(Tensor, self.x))
        causal_attention(*inputs, block=3).backward(g)
        for i, a in enumerate(self.x):
            for _ in range(5):
                perturb = self.rng.normal(size=a.shape)
                def objective(h):
                    args = self.x.copy()
                    args[i] = a + h*perturb
                    return np.sum(g*dense(*args))
                fd = (objective(1e-5)-objective(-1e-5))/2e-5
                self.assertAlmostEqual(fd, (inputs[i].grad*perturb).sum(), places=7)

    def test_shared_projection(self):
        x = Tensor(self.x[0])
        b = Tensor(np.zeros(7))
        w = Tensor(np.eye(7))
        y = x @ w + b
        loss = causal_attention(y, y, y, block=4).mse(self.x[1])
        loss.backward()
        grad = b.grad.copy()
        loss.backward()
        np.testing.assert_allclose(b.grad, grad)
        def objective(h):
            a = x.data + h*grad
            return np.mean((dense(a,a,a)-self.x[1])**2)
        self.assertAlmostEqual((objective(1e-5)-objective(-1e-5))/2e-5, grad@grad, places=7)

    def test_fit(self):
        x = Tensor(self.x[0])
        w = Tensor(np.zeros((7, 5)))
        opt = AdamW([w], lr=.04)
        losses = []
        for _ in range(80):
            loss = causal_attention(x, x, x @ w, block=4).mse(x.data[:, :5])
            losses.append(float(loss.data))
            loss.backward()
            opt.step()
        self.assertLess(losses[-1], .2*losses[0])


if __name__ == '__main__':
    unittest.main()
