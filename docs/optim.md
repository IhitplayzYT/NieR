# Optimizers and learning-rate schedules

The optimizer API is defined in `optim` and re-exported at the crate root. The methods update TZoR tensors in place and retain state between calls. Create a fresh optimizer or call `reset()` when beginning a new optimization run.

## OptimizerKind

`OptimizerKind` variants and parameters:

| Variant | Fields |
| --- | --- |
| `Sgd` | None. |
| `Momentum { momentum }` | Momentum coefficient in `[0,1)`. |
| `Nesterov { momentum }` | Momentum coefficient in `[0,1)`. |
| `RmsProp { rho, epsilon }` | `rho` in `[0,1)`, positive epsilon. |
| `Adagrad { epsilon, lr_decay, weight_decay, initial_accumulator }` | Positive epsilon; other values nonnegative. |
| `Adadelta { rho, epsilon }` | `rho` in `[0,1)`, positive epsilon. |
| `Adam { beta1, beta2, epsilon }` | Betas in `[0,1)`, positive epsilon. |
| `AdamW { beta1, beta2, epsilon, weight_decay }` | Adam betas/epsilon and nonnegative decoupled weight decay. |

## Optimizer<T>

Public fields are `lr: T`, `kind: OptimizerKind`, and `max_grad_norm: Option<T>`; internal moments and step counter are private.

| Signature | Description |
| --- | --- |
| `Optimizer::new(lr, kind) -> Result<Self>` | Construct any validated optimizer with positive finite learning rate. |
| `sgd(lr)`, `momentum(lr, momentum)`, `nesterov(lr, momentum)` | Convenience constructors. |
| `rmsprop(lr, rho, epsilon)` | Configure RMSProp. |
| `adam(lr)`, `adamw(lr, weight_decay)` | Adam defaults: beta1 `0.9`, beta2 `0.999`, epsilon `1e-8`. |
| `adagrad(lr)` | Defaults epsilon `1e-10`, other optional accumulators/decays zero. |
| `adadelta(lr)` | Defaults rho `0.9`, epsilon `1e-6`. |
| `reset(&mut self)` | Clear moments and step count. |
| `step_count(&self) -> usize` | Number of updates since initialization/reset. |
| `set_lr(&mut self, lr) -> Result<()>` | Replace learning rate with positive finite value. |
| `with_grad_clip(self, max_norm) -> Result<Self>` | Enable global gradient norm clipping at a positive finite norm. |
| `update(&mut self, params: &mut [Tensor<T>], grads: &[Tensor<T>]) -> Result<()>` | Validate matching counts/shapes/devices and apply one update. |

The parameter and gradient slices must use the same order. Moment buffers are reinitialized if parameter count or shapes change. Gradient clipping rescales the combined gradient norm before each optimizer's update rule.

```rust
use NeuralNets::optim::Optimizer;
use Tensors::dtype::F32;

let mut optimizer = Optimizer::<F32>::adam(F32::from_f32(1e-3))?
    .and_then(|opt| opt.with_grad_clip(F32::from_f32(1.0)))?;
optimizer.update(&mut parameters, &gradients)?;
```

## Learning-rate schedule

`LrSched` variants:

- `Step { step_size, gamma }`: multiply base rate by `gamma` every `step_size` epochs.
- `Exponential { gamma }`: base rate times `gamma^epoch`.
- `CosineAnnealing { steps, lb_lr }`: cosine decay from base rate to lower bound across `steps`.

`LrScheduler<T>` stores a schedule, base rate, and last epoch. Public methods:

```rust
pub fn new(schedule: LrSched, base_lr: T) -> Result<Self>
pub fn step_decay(base_lr: T, step_size: usize, gamma: f64) -> Result<Self>
pub fn exponential(base_lr: T, gamma: f64) -> Result<Self>
pub fn cosine_annealing(lr: T, steps: usize, lb_lr: T) -> Result<Self>
pub fn schedule(&self) -> LrSched
pub fn last_epoch(&self) -> Option<usize>
pub fn step(&mut self, epoch: usize, optimizer: &mut Optimizer<T>) -> Result<T>
```

Scheduler epochs must be monotonic. `step` computes and applies the rate to the optimizer, then returns it. Schedule parameters are validated at construction; gamma is required positive (it may exceed one for step/exponential schedules), and cosine lower bound must be between zero and base rate. For integration with training, see `Sequential::fit_with` in [Model building](model.md).
