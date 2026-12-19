# Amoeba · CPU reference

A new standalone reconstruction of a subset of Amoeba. The original framework's C++ and CUDA implementation is outside this release.

The single-head causal attention operator maintains a running row maximum and normalizer. Backpropagation reconstructs probabilities by tile from saved log normalizers. For sequence length N, fixed head dimensions and tile width B, attention uses O(N + B²) storage and O(N²) arithmetic. NumPy provides the matrix operations. This implementation targets numerical validation on CPU.

## Run

Use Python 3.10+ with NumPy installed.

    python -m unittest -v

The suite compares against separately implemented dense attention, tests non-divisible tiles and large logits, checks directional derivatives of Q, K and V, and trains a projection with AdamW. Gradient buffers reset on each backward pass. Keep parameters unchanged between forward and backward. Inputs use float64 with [sequence, channels] layout.

## References

- [FlashAttention](https://arxiv.org/abs/2205.14135)
- [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101)
