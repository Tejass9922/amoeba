# Amoeba

Amoeba implements reverse-mode automatic differentiation, tiled causal self-attention and AdamW in NumPy.

## Attention

The forward pass maintains a running maximum and normalization factor for each query row. The backward pass reconstructs each block of attention probabilities from the saved log normalizers. This avoids storing the full sequence-by-sequence attention matrix.

For sequence length N, tile width B and fixed head dimensions, attention uses O(N + B²) storage and O(N²) arithmetic.

## Usage

Install the dependencies with Python 3.10 or later.

```bash
python -m pip install -r requirements.txt
python -m unittest -v
```

Queries and keys have shape `[sequence, head_dim]`. Values can use a different feature dimension. The backward pass accumulates contributions from shared parameters and resets gradients between calls.

## References

- [FlashAttention](https://arxiv.org/abs/2205.14135)
- [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101)
