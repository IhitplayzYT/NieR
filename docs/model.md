# Model building and training

`nn::Sequential<T>` (also exported as `NeuralNetwork<T>` and `NN<T>`) stores an ordered list of `Layer<T>` values and an optional token embedding. `T` is a floating element type from TZoR. Methods that create layers return `Result<&mut Self>`, so calls can be chained.

```rust
use NeuralNets::{Activation, Initializer, Sequential};
use Tensors::dtype::F32;
use Utilities::{device::Device::Device, random::Random::Rng};

let mut rng = Rng::seed(42);
let mut model = Sequential::<F32>::new_on(Device::Cpu);
model.emplace_dense(4, 16, Activation::Relu, Initializer::He, &mut rng)?
     .emplace_dense(16, 3, Activation::Softmax, Initializer::Xavier, &mut rng)?;
```

## Construction and inspection

| Signature | Description |
| --- | --- |
| `Sequential::new() -> Self` | Empty CPU model. |
| `Sequential::new_on(device: Device) -> Self` | Empty model on a TZoR device. |
| `Sequential::new_from(layers: &[Layer<T>], tok_emb: Option<TokenEmbedding<T>>) -> Self` | Clone prebuilt layers and optional embedding; infer device from embedding or first parameter. |
| `set_seed(&mut self, seed: u64)` | Reset the model's internal random generator. |
| `layer_count(&self) -> usize`, `is_empty(&self) -> bool` | Count layers (including embedding) or test emptiness. |
| `layers(&self) -> &[Layer<T>]`, `layers_mut(&mut self) -> &mut [Layer<T>]` | Borrow stored layers. |
| `embedding(&self) -> Option<&TokenEmbedding<T>>`, `device(&self) -> Device` | Inspect embedding and device. |
| `input_size(&self) -> Option<usize>`, `output_size(&self) -> Option<usize>` | Infer a feature width when supported; flattening or shape-changing layers may make the result unknown. |
| `params(&self) -> Vec<Tensor<T>>`, `param_count(&self) -> usize` | Clone parameter handles in embedding-then-layer order, and sum their element counts. |
| `set_parameters(&mut self, parameters: &[Tensor<T>]) -> Result<()>` | Replace parameters in the same order. Shapes/devices must match. |
| `add_layer(&mut self, layer: Layer<T>) -> Result<&mut Self>`, `add_layers(&mut self, layers: Vec<Layer<T>>) -> Result<&mut Self>` | Append a layer or sequence; checks neighboring known feature widths. |

Layer constructors are grouped below. For most supported layer types, `emplace_*` accepts explicit activation/initializer/RNG settings, `add_*` uses the convenience defaults, and `append_*` accepts an already constructed layer. Exact method names and parameters are recorded in each layer guide.

## Forward pass and prediction

| Signature | Behavior |
| --- | --- |
| `forward(&self, input: &Tensor<T>) -> Result<Tensor<T>>` | Apply stored layers in order. |
| `predict(&self, input: &Tensor<T>) -> Result<Tensor<T>>` | Alias for `forward`. |
| `predict_classes(&self, input: &Tensor<T>) -> Result<Tensor<i32>>` | Argmax over the final class axis. |
| `accuracy(&self, input: &Tensor<T>, target: &Tensor<T>) -> Result<f64>` | Compare predicted and target class indexes. |
| `forward_tokens(&self, token_ids: &Tensor<i32>) -> Result<Tensor<T>>` | Embed integer token IDs, then run later layers. Requires an embedding. |
| `predict_tokens(&self, token_ids: &Tensor<i32>) -> Result<Tensor<T>>` | Alias for `forward_tokens`. |
| `validate_input(&self, input: &Tensor<T>) -> Result<()>` | Check input feature width against the first known layer. |
| `validate_dataset_pair(&self, input: &Tensor<T>, target: &Tensor<T>) -> Result<()>` | Validate input and leading batch dimensions. |

## Embeddings

`emplace_embedding(vocabulary_size, embedding_dim, initializer, rng)`, `add_embedding(embed)`, and `attach_embedding(embed)` install one `TokenEmbedding<T>`. IDs are `i32`, nonnegative, and less than the vocabulary size. A model with embeddings uses `forward_tokens` and token-specific training methods. The embedding table is included first in the model parameter list.

## Training and evaluation signatures

| Signature | Description |
| --- | --- |
| `train_on_batch(&mut self, input, target, loss, optim) -> Result<T>` | One gradient update for a batch. |
| `train_tokens_on_batch(&mut self, token_ids, target, loss, optim) -> Result<T>` | One update using token IDs and the model embedding. |
| `fit(&mut self, input, target, loss, optim, options) -> Result<Vec<EpochMetrics>>` | Train for `options.epochs`; return mean loss and sample count per epoch. |
| `fit_with(&mut self, input, target, loss, optim, options, scheduler: Option<&mut LrScheduler<T>>) -> Result<Vec<EpochMetrics>>` | `fit` with optional epoch scheduler. |
| `fit_with_sched(&mut self, input, target, loss, optim, options, scheduler: &mut LrScheduler<T>) -> Result<Vec<EpochMetrics>>` | Scheduler convenience wrapper. |
| `fit_tok(&mut self, token_ids, target, loss, optim, options) -> Result<Vec<EpochMetrics>>` | Train on token ID batches. |
| `fit_tok_with(&mut self, token_ids, target, loss, optim, options, scheduler: Option<&mut LrScheduler<T>>) -> Result<Vec<EpochMetrics>>` | Token training with optional schedule. |
| `fit_classidx_with(&mut self, input, labels: &Tensor<i32>, loss, optim, options) -> Result<Vec<EpochMetrics>>` | Train with integer class labels converted to one-hot targets. |
| `fit_classidx(&mut self, input, labels, optim, options) -> Result<Vec<EpochMetrics>>` | Class-index convenience using categorical cross entropy. |
| `fit_classidx_with_sched(&mut self, input, labels, loss, optim, options, scheduler) -> Result<Vec<EpochMetrics>>` | Class-index training with an explicit scheduler. |
| `fit_tok_classidx_with(&mut self, token_ids, labels, loss, optim, options, scheduler) -> Result<Vec<EpochMetrics>>` | Token training with integer class labels. |
| `fit_tok_classidx(&mut self, token_ids, labels, optim, options) -> Result<Vec<EpochMetrics>>` | Token class-index convenience using categorical cross entropy. |
| `eval(&self, input, target, loss) -> Result<T>` | Compute configured loss without updating parameters. |
| `eval_classidx(&self, input, labels, loss) -> Result<T>` | Evaluate with integer class labels. |

`FitOptions` defaults to 100 epochs, batch size 32, shuffling enabled, and seed 42. Training validates a nonzero batch size and compatible leading dimensions. `EpochMetrics.epoch` is the epoch index, `loss` is the epoch average, and `samples` is the number of examples used. For class-index helpers, the number of classes is taken from model output width and labels must be in range.

For precision, `fit_classidx_with` and `fit_classidx` do not accept a scheduler; use `fit_classidx_with_sched` for that case. `fit_tok_classidx_with` takes `Option<&mut LrScheduler<T>>`, while `fit_tok_classidx` uses no scheduler. Both class-index paths accept only categorical cross-entropy losses. Epoch values in returned metrics are one-based.

## Layer-builder inventory

All builder methods return `Result<&mut Self>`. Exact public helper names are listed below (types use `T` as the model's float type):

| Family | Available methods |
| --- | --- |
| Embedding | `emplace_embedding(vocabulary_size, embedding_dim, initializer, rng)`, `add_embedding(embed)`, `attach_embedding(embed)`. |
| Arbitrary layers | `add_layer(layer)`, `add_layers(layers)`. |
| Dense | `emplace_dense(input_size, output_size, activation, initializer, rng)`, `add_dense(input_size, output_size)`, `append_dense(layer)`. |
| Conv2d / Conv1d | `emplace_conv2d(in_channels, out_channels, kernel, stride, padding, activation, initializer, rng)`, `add_conv2d(in_channels, out_channels, kernel, stride, padding)`, `append_conv2d(layer)`; same forms for `conv1d` with scalar kernel/stride/padding. |
| Transposed convolution | `emplace_conv_transpose2d(...)`, `add_conv_transpose2d(...)`, `append_conv_transpose2d(layer)`; matching `conv_transpose1d` methods. Explicit `emplace` forms take activation, initializer, and RNG; `add` forms use ReLU and KaimingUniform. |
| Dropout, normalization, PReLU | `emplace_dropout(probability)`, `add_dropout(probability)`, `append_dropout(layer)`; matching `emplace/add/append_layer_norm`, `emplace/add/append_rms_norm`, `emplace/add/append_batch_norm1d`, and `emplace/add/append_prelu`. Explicit layer norm takes epsilon; convenience layer norm uses `1e-5`. |
| Simple shape/activation layers | `emplace/add/append_activation(activation)`, `emplace/add/append_flatten()`, `emplace/add_identity()`, `append_identity(layer)`, `emplace/add_unflatten(dim, unflattened_size)`, `append_unflatten(layer)`. |
| Global pools | For each of `global_avg_pool1d`, `global_max_pool1d`, `global_avg_pool2d`, and `global_max_pool2d`: `emplace_*()`, `add_*()`, `append_*()`. |
| Fixed pools | `emplace/add_max_pool1d(kernel_size, stride, padding)`, `append_max_pool1d(layer)`; `emplace_avg_pool1d(kernel_size, stride, padding, count_pad)`, `add_avg_pool1d(kernel_size, stride, padding)`, `append_avg_pool1d(layer)`; corresponding 2D methods use tuple kernel/stride/padding. The short `add_avg_pool*` methods count padded cells. |
| Adaptive pools | `emplace/add_adaptive_{max,avg}_pool1d(output_size)`, `append_adaptive_{max,avg}_pool1d(layer)`; corresponding 2D methods use `(height, width)` output size. |
| Residual | `emplace_residual(layers)`, `add_residual(layers)`, `append_residual(layer)`. |
| Recurrent | `emplace_lstm(input_size, hidden_size, initializer, rng)`, `add_lstm(input_size, hidden_size)`, `append_lstm(layer)`; corresponding `gru` methods. |
| Attention | `add_attention()`; `emplace_multihead_attention(embed_dim, num_heads, initializer, rng)` and alias `emplace_mh_attention(...)`; `add_multihead_attention(embed_dim, num_heads)`, alias `add_mh_attention(...)`; causal add forms `add_causal_multihead_attention(...)` and `add_causal_mh_attention(...)`; `append_multihead_attention(layer)` and `append_mh_attention(layer)`. |
| Transformer | `emplace_transformer_encoder(embed_dim, num_heads, feedforward_dim, dropout, initializer, rng)` and alias `emplace_transformer(...)`; `add_transformer_encoder(embed_dim, num_heads, feedforward_dim, dropout)` and alias `add_transformer(...)`; `append_transformer_encoder(layer)` and `append_transformer(layer)`. |
| Positional encoding | `add_sinusoidal_positional_encoding()`, alias `add_sin_encoder()`; `add_rotary_positional_encoding()`, `add_rope(base)`. |

The layer guides document the corresponding direct constructors and configuration methods. Note that `emplace` and `add` are not consistently semantically distinct; use the listed signatures and defaults as written.

## Current implementation notes

The current `Layer::Dropout` forward path returns the input unchanged; it does not sample a mask or scale values. `BatchNorm1d` forward uses stored running statistics, but this crate's ordinary forward/training path does not update them. Treat these layers accordingly until training-mode state handling is added. `Sequential` also has no separate `train()`/`eval()` mode flag.
