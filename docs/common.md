# Common types and layer dispatch

The modules `common`, `layer`, and `layers` define the shared vocabulary for all NieR networks. Tensor and device types are supplied by TZoR and Utilities.

## Result and errors

```rust
pub type Result<T> = std::result::Result<T, Tensors::error::TensorError>;
```

NieR uses TZoR's `TensorError` for invalid dimensions, incompatible shapes/devices, and underlying tensor failures. Use `?` to propagate these errors. Many argument validation failures are represented as `TensorError::InvalidShape`.

## Activation

`Activation` selects an elementwise activation used by layers with fused activation and by `Layer::Activation`:

`None`, `Linear`, `Relu`, `LeakyRelu(f64)`, `Sigmoid`, `Tanh`, `Gelu`, `Elu(f64)`, `Selu`, `SiLu`, `Softplus`, `Mish`, `Softsign`, `HardSigmoid`, `HardTanh { min: f64, max: f64 }`, `Softmax`.

`validate_activation(activation) -> Result<()>` checks finite, nonnegative LeakyReLU/ELU coefficients and finite increasing HardTanh bounds. Softmax is applied by the layer activation helper along its configured feature axis.

## Initializer

`Initializer` selects parameter initialization: `He`, `Kaimang`, `Xavier`, `Glorot`, `Normal`, `Uniform { bound }`, `KaimingUniform`, `HeUniform`, `KaimingNormal`, `HeNormal`, `XavierUniform`, `GlorotUniform`, `LeCunNormal`, `LeCunUniform`, `Zeros`, `Ones`, and `Constant(f64)`. `initialize(shape, fan_in, fan_out, initializer, rng) -> Result<Tensor<T>>` is the public generic initializer helper. Random strategies consume the supplied Utilities RNG. `Kaimang` is the spelling used by the current API.

## Loss selector

`Loss` variants: `MeanSquaredError`, `MeanAbsoluteError`, `BinaryCrossEntropy`, `CategoricalCrossEntropy`, `BinaryCrossEntropyWithLogits`, `CategoricalCrossEntropyWithLogits`, `Huber { delta }`, `SmoothL1`, `KullbackLeibler`, `Hinge`, and `PoissonNll`. See [Losses](loss.md) for target shape/range expectations and helper function signatures.

## FitOptions and EpochMetrics

```rust
pub struct FitOptions { pub epochs: usize, pub batch_size: usize, pub shuffle: bool, pub seed: u64 }
pub struct EpochMetrics { pub epoch: usize, pub loss: f64, pub samples: usize }
```

`FitOptions::default()` sets `{ epochs: 100, batch_size: 32, shuffle: true, seed: 42 }`. `EpochMetrics` reports the epoch index, mean loss, and examples processed. These types are re-exported at the crate root.

## Layer enum

`layer::Layer<T: Float>` is the runtime-dispatch enum used by `Sequential`. Variants are `Dense`, `Conv1d`, `Conv2d`, `ConvTranspose1d`, `ConvTranspose2d`, `Dropout`, `Identity`, `Unflatten`, `LayerNorm`, `RMSNorm`, `BatchNorm1d`, `PRelu`, `Residual(Box<ResidualBlock<T>>)`, `Activation`, `Flatten`, `MaxPool2d`, `AvgPool2d`, `MaxPool1d`, `AvgPool1d`, `AdaptiveMaxPool1d`, `AdaptiveAvgPool1d`, `AdaptiveMaxPool2d`, `AdaptiveAvgPool2d`, `GlobalAvgPool1d`, `GlobalMaxPool1d`, `GlobalAvgPool2d`, `GlobalMaxPool2d`, `Lstm`, `Gru`, `Attention`, `MultiHeadAttention`, `Transformer`, `SinusoidalPositionalEncoding`, `RotaryPositionalEncoding`, and `Layer(Box<Layer<T>>)`. `layers::spec::TokenEmbedding<T>` is configured separately on `Sequential` rather than represented as a `Layer` variant.

Public `Layer<T>` methods:

| Signature | Description |
| --- | --- |
| `unwrapped(&self) -> &Self` | Follow nested `Layer` wrappers until the underlying layer. |
| `params(&self) -> Vec<Tensor<T>>` | Return cloned handles for trainable tensors in layer-defined order. |
| `param_count(&self) -> usize` | Total number of scalar parameters. |
| `set_params(&mut self, params: &[Tensor<T>]) -> Result<()>` | Replace this layer's parameters, validating expected count, shapes, and devices where implemented. |
| `input_size(&self) -> Option<usize>` | Known input feature/channel width, when available. |
| `output_size(&self, input_features: Option<usize>) -> Option<usize>` | Known output width, or the given width for shape-preserving layers. |
| `forward(&self, input: &Tensor<T>) -> Result<Tensor<T>>` | Apply the layer. Expected rank depends on variant; see family guides. |
| `forward_graph(&mut self, input: &Comp<T>, training: bool, rng: &mut Rng) -> Result<(Comp<T>, Vec<Comp<T>>)>` | Build an autograd graph and return graph nodes for trainable parameters. The training flag and RNG are used by graph layers that support training behavior. |

## Shared public helpers

| Signature | Behavior |
| --- | --- |
| `valid_unit(x: f64) -> bool` | True for finite `0 <= x < 1`. |
| `valid_positive(x: f64) -> bool` | True for finite `x > 0`. |
| `valid_nonnegative(x: f64) -> bool` | True for finite `x >= 0`. |
| `validate_feature_input(input, features, name) -> Result<()>` | Requires rank at least 2 and final dimension equal to `features`. |
| `flatten(input) -> Result<Tensor<T>>` | Preserve dimension 0 as batch and reshape remaining dimensions to one feature axis; requires rank at least 2. |
| `validate_activation(activation) -> Result<()>` | Validate parameterized activation configuration. |
| `initialize(shape, fan_in, fan_out, initializer, rng) -> Result<Tensor<T>>` | Create a tensor with the selected initializer. |
| `set_wt_b(weight: &mut Tensor<T>, bias: &mut Tensor<T>, params: &[Tensor<T>]) -> Result<()>` | Shared setter for a two-tensor weight/bias pair. |
| `validate_pool(kernel, stride) -> Result<()>` | Require positive 2D pooling kernel and stride components. |
| `validate_conv1d_input(input, channels) -> Result<()>` | Require `[batch, channels, length]` with matching channels. |
| `layers::spec::validate_token_indices(token_ids, vocab_sz) -> Result<Vec<usize>>` | Validate token IDs and return flattened usize indexes. |

The CNN-specific validation helpers live in `layers::cnn`; token index validation lives in `layers::spec`.

## Module and root exports

Public modules are `common`, `layer`, `layers`, `loss`, `nn`, and `optim`. The crate root re-exports the common types (`Activation`, `EpochMetrics`, `FitOptions`, `Initializer`, `Loss`, `Result`), basic and CNN layers, LSTM/GRU, positional encodings, `Sequential`/`NeuralNetwork`, and optimizer types. Attention types and `TokenEmbedding` are accessed through `NeuralNets::layers::attention` and `NeuralNets::layers::spec` (or their `NeuralNets::layers` re-exports). Loss functions are accessed through `NeuralNets::loss`.
