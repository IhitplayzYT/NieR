# Basic layers

Basic layers are defined in `layers::basic` and re-exported from `layers`. Feature-wise layers operate on tensors whose last dimension is the feature width (usually `[batch, features]`); higher ranks are accepted by dense, layer norm, RMS norm, and PReLU where the implementation supports them.

## Types and signatures

| Type (aliases) | Construction and public methods |
| --- | --- |
| `Identity` | `Identity::new() -> Self`; `param_count(&self) -> usize` (always zero). Forward returns the input unchanged. |
| `Unflatten` | Fields `dim: isize`, `unflattened_size: Vec<usize>`; `new(dim, unflattened_size) -> Result<Self>`; `param_count()`. The replacement dimensions must be nonempty and nonzero. |
| `Dense<T>` (`Linear<T>`) | Fields `weights`, `bias`, `activation`; constructors `new(input_size, output_size, activation, initializer, rng)`, `new_on(..., device)`, `new_with_initializers(input_size, output_size, activation, weight_init, bias_init, rng, device)`; `input_size()`, `output_size()`, `param_count()`, `to_device(&mut self, device)`, `with_device(self, device)`, `set_params(weights, bias)`, `set_parameters(&[Tensor<T>])`, `forward(&Tensor<T>)`. |
| `LayerNorm<T>` | Fields `features`, `weight`, `bias`, `epsilon`; `new(features, epsilon, device)`, `set_params(&mut self, features, epsilon)`, `to_device`, `with_device`, `input_size`, `output_size`, `param_count`. `set_params` resets affine values to ones/zeros. |
| `BatchNorm1d<T>` (`BatchNorm<T>`, `BatchNorm1D<T>`) | Fields `features`, `weight`, `bias`, `running_mean`, `running_var`, `epsilon`, `momentum`; `new(features, epsilon, momentum, device)`, `to_device`, `with_device`, `input_size`, `output_size`, `param_count`. Forward requires exactly `[batch, features]` and uses the running statistics. |
| `Dropout` | Field `probability`; `new(probability) -> Result<Self>`, `with_prob(self, probability) -> Self`, `param_count()`. `new` requires finite `0 <= probability < 1`; `with_prob` directly assigns without revalidation. Note: dispatch currently applies identity and does not mask values. |
| `ResidualBlock<T>` (`Skip<T>`, `Residual<T>`) | Field `layers: Vec<Layer<T>>`; `new(layers) -> Result<Self>`, `param_count()`. Forward runs its child layers and adds their result to the original input; shape must permit the residual addition. |
| `PRelu<T>` (`Prelu<T>`) | Fields `features`, `weight`; `new(features, device)`, `to_device`, `with_device`, `param_count`. The learned negative slope is per feature. |
| `RmsNorm<T>` (`RMSNorm<T>`) | Fields `features`, `weight`, `epsilon`; `new(features, epsilon, device)`, `to_device`, `with_device`, `set_params(weight)`, `param_count`. |

The aliases are type aliases, so they have the same constructors and methods as their canonical type. For all device-aware constructors, `Device` is `Utilities::device::Device::Device` and `Rng` is `Utilities::random::Random::Rng`.

## Dense example

```rust
use NeuralNets::{Activation, Initializer};
use NeuralNets::layers::basic::Dense;
use Tensors::dtype::F32;
use Utilities::{device::Device::Device, random::Random::Rng};

let mut rng = Rng::seed(5);
let layer = Dense::<F32>::new_on(4, 2, Activation::Relu, Initializer::He, &mut rng, Device::Cpu)?;
let scores = layer.forward(&input)?; // input shape: [batch, 4]
```

## Normalization and device movement

`LayerNorm::new(features, epsilon, device)` and `RmsNorm::new(features, epsilon, device)` initialize scales to one and offsets (where present) to zero. `BatchNorm1d::new` similarly initializes running mean to zero and running variance to one. Each provides `to_device(&mut self, device) -> Result<()>` and consuming `with_device(self, device) -> Result<Self>` to move parameters. Keep model inputs and parameters on the same device.

## Parameter ordering

`Dense` exposes `[weights, bias]`; `LayerNorm` and `BatchNorm1d` expose `[weight, bias]`; `RmsNorm` and `PRelu` expose `[weight]`. `ResidualBlock` concatenates child parameter sequences in layer order. The public tensor fields can be modified directly, but doing so bypasses shape/device checks; prefer the setter methods.
