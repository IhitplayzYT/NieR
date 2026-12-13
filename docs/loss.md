# Losses

Loss selectors live in `common::Loss` and are re-exported from the crate root. Loss operations require prediction and target tensors with identical shapes and devices; empty predictions are rejected.

## Loss variants

| Variant | Computation and notes |
| --- | --- |
| `MeanSquaredError` | Mean of squared elementwise errors. |
| `MeanAbsoluteError` | Mean absolute elementwise error. |
| `BinaryCrossEntropy` | Probability BCE; target values must be in `[0,1]`; predictions are clamped for numerical stability. |
| `CategoricalCrossEntropy` | Probability CCE on rank-2 `[batch, classes]` tensors; targets are same-shape class distributions/one-hot rows. |
| `BinaryCrossEntropyWithLogits` | Stable logits BCE; target must be in `[0,1]`. |
| `CategoricalCrossEntropyWithLogits` | Log-softmax CCE; rank-2 `[batch, classes]`, same-shaped target distribution. |
| `Huber { delta }` | Quadratic near zero and linear outside `delta`; delta must be finite and positive. |
| `SmoothL1` | Huber-style loss with transition at absolute error 1. |
| `KullbackLeibler` | Elementwise `target * ln(target / prediction)` mean; target cannot be negative. |
| `Hinge` | Mean `max(0, 1 - prediction * target)`. |
| `PoissonNll` | Mean Poisson negative log-likelihood using positive-clamped prediction. |

Categorical losses expect dense target arrays with the same shape as predictions. For integer labels, use the `Sequential` class-index training/evaluation helpers or explicitly call `one_hot`.

## Functions

```rust
pub fn loss_comp<T: Float>(prediction: &Comp<T>, target: &Tensor<T>, loss: Loss) -> Result<Comp<T>>
pub fn loss_and_gradient<T: Float>(prediction: &Tensor<T>, target: &Tensor<T>, loss: Loss)
    -> Result<(Tensor<T>, Tensor<T>)>
pub fn metrics_loss_value<T: Float>(prediction: &Tensor<T>, target: &Tensor<T>, loss: Loss)
    -> Result<T>
pub fn one_hot<T: Float>(labels: &Tensor<i32>, classes: usize, device: Device) -> Result<Tensor<T>>
```

`loss_comp` returns an autograd graph scalar. `loss_and_gradient` creates a prediction leaf, runs backward, and returns the scalar loss tensor and prediction gradient. `metrics_loss_value` delegates compatible losses to the companion Metrics implementation and computes the remaining variants using NieR's loss graph. `one_hot` preserves the label tensor's shape and appends `classes`; it rejects zero class count and out-of-range labels. The `Device` parameter is `Utilities::device::Device::Device`.

## Example

```rust
use NeuralNets::{Loss, loss};

let (value, gradient) = loss::loss_and_gradient(&prediction, &target, Loss::MeanSquaredError)?;
println!("loss={value:?}; gradient shape={:?}", gradient.shape());
```

The low-level functions are public in `NeuralNets::loss`; they are not re-exported at crate root. Loss validation and tensor failures use `NeuralNets::Result`.
