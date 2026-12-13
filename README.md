# NieR

NieR is a Rust neural-network crate for composing tensor layers, evaluating losses, and training sequential models. It provides dense, convolutional, recurrent, normalization, pooling, attention, transformer, and positional-encoding layers, plus optimizers and learning-rate schedules.

## Workspace dependencies

NieR uses **TZoR** for tensor storage, operations, devices, and automatic differentiation. Keep a TZoR checkout available at the sibling path expected by this crate's `Cargo.toml` (currently `../Tensors`). **DfPr** provides dataset loading and preprocessing for applications that feed data into NieR; it is a companion crate and is not currently a direct dependency in NieR's manifest. Clone both crates when setting up the full local project, and make sure the local paths in the crate manifests point to those checkouts.

NieR's manifest also refers to the `Utilities` and `Metrics` crates used for device/random support and metric loss calculation.

## Quick start

```rust
use NeuralNets::{Activation, Initializer, Loss, Sequential};
use NeuralNets::optim::Optimizer;
use Tensors::{dtype::F32, tensor::Tensor};
use Utilities::{device::Device::Device, random::Random::Rng};

fn main() -> NeuralNets::Result<()> {
    let mut rng = Rng::seed(7);
    let mut model = Sequential::<F32>::new_on(Device::Cpu);
    model.emplace_dense(2, 8, Activation::Relu, Initializer::He, &mut rng)?
         .emplace_dense(8, 1, Activation::Sigmoid, Initializer::Xavier, &mut rng)?;

    let x = Tensor::<F32>::from_vec(vec![0.0, 1.0, 1.0, 0.0], &[2, 2])?;
    let y = Tensor::<F32>::from_vec(vec![1.0, 0.0], &[2, 1])?;
    let mut optimizer = Optimizer::adam(F32::from_f32(0.001))?;
    let loss = model.train_on_batch(&x, &y, Loss::BinaryCrossEntropy, &mut optimizer)?;
    println!("batch loss: {loss:?}");
    Ok(())
}
```

The exact tensor constructors and device types come from TZoR and Utilities. Most NieR fallible APIs use `NeuralNets::Result<T>`, which is an alias for TZoR's `TensorError` result.

## Guides

- [Model building and training](docs/model.md): `Sequential`, inference, training, fit options, embeddings, class-index targets, and validation.
- [Common types and layer dispatch](docs/common.md): activation, initializer, loss and training enums/types, `Layer`, initialization, and shared helpers.
- [Basic layers](docs/basic-layers.md): dense, normalization, residual, dropout, identity, reshape, and learned PReLU layers.
- [Convolution and pooling](docs/cnn.md): 1D/2D convolution, transposed convolution, and pooling APIs.
- [Recurrent, attention, and transformer layers](docs/sequence-layers.md): LSTM, GRU, attention, multi-head attention, transformer encoder, token embeddings, and positional encodings.
- [Losses](docs/loss.md): loss formulas, gradient helpers, metrics, and one-hot encoding.
- [Optimizers and schedules](docs/optim.md): optimizer kinds, state, gradient clipping, and learning-rate schedules.

## Tensor shapes at a glance

| Operation | Expected input shape |
| --- | --- |
| Dense, normalization, PReLU | `[..., features]` (at least two dimensions for feature-aware validation) |
| Conv1d and 1D pooling | `[batch, channels, length]` |
| Conv2d and 2D pooling | `[batch, channels, height, width]` |
| LSTM and GRU | `[batch, sequence, input_features]` |
| Attention, multi-head attention, transformer | `[batch, sequence, embed_dim]` |
| Token embedding IDs | any shape of `i32`; output appends `embed_dim` |

## Source map

| Path | API area |
| --- | --- |
| `src/nn.rs` | Sequential model composition, inference, training, evaluation |
| `src/layer.rs`, `src/common.rs` | Layer dispatch, activations, initialization and common types |
| `src/layers/` | Basic, convolutional, recurrent, attention, positional and embedding layers |
| `src/loss.rs` | Loss computation and class-label conversion |
| `src/optim.rs` | Optimizers and learning-rate schedules |
