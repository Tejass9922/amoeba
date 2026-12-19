"""CPU reference for reverse-mode autodiff and tiled causal attention."""
import numpy as np


def reduce_to(g, shape):
    while g.ndim > len(shape):
        g = g.sum(0)
    for axis, n in enumerate(shape):
        if n == 1:
            g = g.sum(axis, keepdims=True)
    return g


def transpose(x):
    return x.swapaxes(-1, -2)


class Tensor:
    def __init__(self, data, parents=(), vjp=None):
        self.data = np.asarray(data, dtype=np.float64)
        self.grad = np.zeros_like(self.data)
        self.parents, self.vjp = parents, vjp

    def __add__(self, other):
        return Tensor(self.data + other.data, (self, other), lambda g: (g, g))

    def __matmul__(self, other):
        x, y = self.data, other.data
        if min(x.ndim, y.ndim) < 2:
            raise ValueError("matmul requires matrices or batches of matrices")
        return Tensor(x @ y, (self, other), lambda g: (g @ transpose(y), transpose(x) @ g))

    def mse(self, target):
        diff = self.data - target
        return Tensor(np.mean(diff**2), (self,), lambda g: (2*g*diff/diff.size,))

    def backward(self, seed=None):
        order, seen = [], set()

        def visit(node):
            if node in seen:
                return
            seen.add(node)
            for parent in node.parents:
                visit(parent)
            order.append(node)

        visit(self)
        for node in order:
            node.grad.fill(0)
        if seed is None and self.data.size != 1:
            raise ValueError("supply a cotangent for non-scalar outputs")
        self.grad[...] = 1 if seed is None else seed
        for node in reversed(order):
            if node.parents:
                for parent, g in zip(node.parents, node.vjp(node.grad), strict=True):
                    parent.grad += reduce_to(g, parent.data.shape)


def causal_attention(query, key, value, block=64):
    """Single-head self-attention with online normalization and tiled VJP."""
    q, k, v = query.data, key.data, value.data
    if (q.ndim != 2 or v.ndim != 2 or q.shape != k.shape or
            len(v) != len(q) or min(q.shape) < 1 or block < 1):
        raise ValueError("expected Q,K [N,D], V [N,Dv], and positive block size")
    n, d = q.shape
    scale = d**-0.5
    out = np.zeros_like(v)
    log_z = np.empty((n, 1))

    def tiles(i):
        rows = np.arange(i.start, i.stop)
        for start in range(0, i.stop, block):
            j = slice(start, min(i.stop, start+block))
            s = (q[i] @ k[j].T)*scale
            s[rows[:, None] < np.arange(j.start, j.stop)] = -np.inf
            yield j, s

    chunks = [slice(a, min(n, a+block)) for a in range(0, n, block)]
    for i in chunks:
        m = np.full_like(log_z[i], -np.inf)
        z = np.zeros_like(m)
        for j, s in tiles(i):
            peak = np.maximum(m, s.max(1, keepdims=True))
            rescale = np.exp(m-peak)
            weights = np.exp(s-peak)
            out[i] = out[i]*rescale + weights @ v[j]
            z = z*rescale + weights.sum(1, keepdims=True)
            m = peak
        out[i] /= z
        log_z[i] = m + np.log(z)

    def vjp(g):
        dq, dk, dv = np.zeros_like(q), np.zeros_like(k), np.zeros_like(v)
        delta = (g*out).sum(1, keepdims=True)
        for i in chunks:
            for j, s in tiles(i):
                p = np.exp(s-log_z[i])
                ds = p * (g[i] @ v[j].T - delta[i]) * scale
                dq[i] += ds @ k[j]
                dk[j] += ds.T @ q[i]
                dv[j] += p.T @ g[i]
        return dq, dk, dv

    return Tensor(out, (query, key, value), vjp)


class AdamW:
    def __init__(self, params, lr=1e-3, decay=0.01):
        self.params = list(dict.fromkeys(params))
        self.lr, self.decay, self.t = lr, decay, 0
        self.state = [(np.zeros_like(p.data), np.zeros_like(p.data)) for p in self.params]

    def step(self):
        self.t += 1
        for p, (m, v) in zip(self.params, self.state):
            m[:] = .9*m + .1*p.grad
            v[:] = .999*v + .001*p.grad**2
            p.data *= 1-self.lr*self.decay
            p.data -= self.lr*(m/(1-.9**self.t))/(np.sqrt(v/(1-.999**self.t))+1e-8)
