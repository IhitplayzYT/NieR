# Convolution and pooling

CNN APIs are in `layers::cnn` and re-exported through `layers`. Convolutions use channel-first layouts: Conv1d input is `[batch, in_channels, length]`; Conv2d input is `[batch, in_channels, height, width]`.

## Convolution layers

| Type (aliases) | Constructor | Other public methods |
| --- | --- | --- |
| `Conv1d<T>` (`Conv1D<T>`) | `new(in_channels, out_channels, kernel_size, stride, padding, activation, initializer, rng, device) -> Result<Self>` | `forward(input)`, `set_parameters(&[weight,bias])`, `set_params(weight,bias)`, `with_stride`, `to_device`, `with_device`, `param_count`. Fields include channels, kernel/stride/padding, weights, bias, activation. |
| `Conv2d<T>` (`Conv2D<T>`) | `new(in_channels, out_channels, kernel: (usize,usize), stride, padding, activation, initializer, rng, device) -> Result<Self>` | `forward`, `set_parameters`, `set_params`, `sym_stride`, `sym_kernel`, `sym_pad`, `with_sym_stride`, `with_sym_kernel`, `with_sym_pad`, `with_stride`, `to_device`, `with_device`, `param_count`. |
| `ConvTranspose1d<T>` (`ConvTranspose1D<T>`) | `new(in_channels, out_channels, kernel_size, stride, padding, activation, initializer, rng, device) -> Result<Self>` | `forward`, `set_parameters`, `set_params`, `with_stride`, `to_device`, `with_device`, `param_count`. |
| `ConvTranspose2d<T>` (`ConvTranspose2D<T>`) | `new(in_channels, out_channels, kernel, stride, padding, activation, initializer, rng, device) -> Result<Self>` | `forward`, `set_parameters`, `set_params`, `with_stride`, `sym_stride`, `sym_kernel`, `sym_pad`, `with_sym_stride`, `with_sym_kernel`, `with_sym_pad`, `to_device`, `with_device`, `param_count`. |

For all convolution constructors, `rng` is `&mut Utilities::random::Random::Rng`, and `device` is `Utilities::device::Device::Device`. Weights and bias can also be set using the explicit methods; tensor count, shape, and device must match the layer. The `param_count` values include weights and biases.

## Fixed pooling

| Type (aliases) | Constructor and fields | Configuration methods |
| --- | --- | --- |
| `MaxPool1d` (`MaxPool1D`) | `new(kernel_size, stride, padding) -> Result<Self>`; public fields `kernel_size`, `stride`, `padding`. | `with_kernel`, `with_stride`, `with_padding`, `set_params(kernel: Option<usize>, stride: Option<usize>, padding: Option<usize>)`, `param_count`. |
| `AvgPool1d` (`AvgPool1D`) | `new(kernel_size, stride, padding, count_pad) -> Result<Self>`; fields add `count_pad`. | Same setters/builders as MaxPool1d plus `with_pad_count`; `set_params` also accepts `pad_count: Option<bool>`. |
| `MaxPool2d` (`MaxPool2D`) | `new(kernel, stride, padding) -> Result<Self>`; fields are 2D tuples. | `with_kernel`, `with_stride`, `with_padding`, `sym_stride`, `sym_kernel`, `sym_pad`, matching `with_sym_*`, `set_params` with optional tuples, `param_count`. |
| `AvgPool2d` (`AvgPool2D`) | `new(kernel, stride, padding, count_pad) -> Result<Self>`; fields add `count_pad`. | Same as MaxPool2d plus `with_pad_count`; `set_params` also accepts optional count flag. |

Padding and stride semantics follow the corresponding tensor operations in TZoR. Pooling constructors validate positive kernels and strides. `param_count()` is zero for all pools.

## Adaptive pooling

All adaptive pools expose `output_size` and `new(output_size) -> Result<Self>`, rejecting zero output dimensions. Each has `param_count() -> usize` (zero):

- `AdaptiveMaxPool1d` (`AdaptiveMaxPool1D`) and `AdaptiveAvgPool1d` (`AdaptiveAvgPool1D`): scalar `usize` output length.
- `AdaptiveMaxPool2d` (`AdaptiveMaxPool2D`) and `AdaptiveAvgPool2d` (`AdaptiveAvgPool2D`): `(height, width)` output size.

Global variants have no configuration or parameters and are represented directly in `Layer`: `GlobalAvgPool1d`, `GlobalMaxPool1d`, `GlobalAvgPool2d`, and `GlobalMaxPool2d`.

## Public validation helpers

```rust
pub fn validate_pool(kernel: (usize, usize), stride: (usize, usize)) -> Result<()>
pub fn validate_conv1d_input<T: Float>(input: &Tensor<T>, channels: usize) -> Result<()>
```

`validate_conv1d_input` requires rank three and the expected channel dimension. The shared layer dispatcher reports dimension mismatch through `NeuralNets::Result`.

## Sequential builder shortcuts

`Sequential` offers the `emplace_*`, default `add_*`, and prebuilt `append_*` variants for Conv1d/2d and transposed Conv1d/2d. It also provides `add_*`/`append_*`/`emplace_*` families for fixed and adaptive pools and the four global pools. The `add_*` convolution helpers use ReLU and KaimingUniform weights; explicit `emplace_*` helpers accept activation and initializer. Pool helper parameters mirror the constructors above. `add_avg_pool1d` and `add_avg_pool2d` set `count_pad = true`; use `emplace_*` or append a configured layer to choose the flag.
