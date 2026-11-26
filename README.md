# nnrust

a small feed-forward neural network written from scratch in rust using only the standard library.

## layout

- `src/matrix.rs` - 2d row-major matrix and basic math
- `src/rng.rs` - xoshiro256 generator, normal draws, shuffle
- `src/activation.rs` - linear, relu, leaky relu, sigmoid, tanh, softmax
- `src/loss.rs` - mean squared error, binary cross-entropy, softmax cross-entropy
- `src/layer.rs` - dense layer and inverted dropout
- `src/optimizer.rs` - sgd with momentum and adam / adamw
- `src/network.rs` - sequential model, mini-batch training loop, finite-difference gradient check
- `src/serialize.rs` - binary save and load with a 64-bit checksum
- `src/datasets.rs` - xor, 3-class spiral, and sine wave generators
- `src/main.rs` - runs the three demos

## usage

run all demos:

```bash
cargo run --release
```

run one demo (`xor`, `spiral`, or `sine`):

```bash
cargo run --release -- spiral
```

run the test suite:

```bash
cargo test
```

## license

mit, see `LICENSE`.
