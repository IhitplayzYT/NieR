# Recurrent, attention, and positional layers

These modules operate on sequence tensors. Unless noted, model inputs are batch-first: `[batch, sequence, features]`.

## LSTM and GRU

| Type (aliases) | Constructor | Methods |
| --- | --- | --- |
| `Lstm<T>` (`LSTM<T>`) | `new(input_sz, hidden_sz, initializer, rng, device) -> Result<Self>` | `forward(&Tensor<T>) -> Result<Tensor<T>>`, `forward_graph(&Comp<T>) -> Result<(Comp<T>, Vec<Comp<T>>)>`, `set_parameters(&[Tensor<T>])`, `to_device`, `param_count`. |
| `Gru<T>` (`GRU<T>`) | `new(input_sz, hidden_sz, initializer, rng, device) -> Result<Self>` | Same method set as Lstm. |

Both hold `w_ih`, `w_hh`, `b_ih`, and `b_hh` as public tensor fields, plus `input_sz` and `hidden_sz`. Inputs have shape `[batch, seq_len, input_sz]`; outputs contain one hidden vector per sequence step, with final dimension `hidden_sz`. `forward_graph` returns its sequence result together with intermediate graph values for gradient flow. `param_count()` counts gate parameters.

## Attention

| Type (aliases) | Constructor and methods |
| --- | --- |
| `Attention` (`SelfAttention`) | `new() -> Self`; `forward(query, key, value) -> Result<Tensor<T>>`; `forward_graph(query: &Comp<T>, key: &Comp<T>, value: &Comp<T>) -> Result<Comp<T>>`; `param_count()`. Stateless scaled dot-product attention. |
| `MultiHeadAttention<T>` (`MultiheadAttention<T>`, `MHAttention<T>`, `MHA<T>`) | `new(embed_dim, num_heads, initializer, rng, device) -> Result<Self>`; `new_causal(...) -> Result<Self>`; `forward(input) -> Result<Tensor<T>>`; `forward_graph(input: &Comp<T>) -> Result<(Comp<T>, Vec<Comp<T>>)>`; `forward_graph_with_rope(input, rope: Option<&RotaryPositionalEncoding>)`; `params()`, `set_params(&[Tensor<T>])`, `param_count()`. |

Multi-head attention fields are `embed_dim`, `n_heads`, `causal`, and the query/key/value/output `Dense<T>` projections. `embed_dim` must be divisible by head count. Input and output shapes are `[batch, sequence, embed_dim]`. Causal construction masks future positions. Parameters are ordered as weights then biases for q, k, v, and output projections.

## Transformer encoder

`TransformerEncoderLayer<T>` (aliases `TransformerLayer<T>`, `TransformerBlock<T>`, `Transformer<T>`) is constructed with:

```rust
pub fn new(
    embed_dim: usize, num_heads: usize, ffn_dim: usize, dropout: f64,
    initializer: Initializer, rng: &mut Rng, device: Device,
) -> Result<Self>
```

Methods: `forward(&Tensor<T>) -> Result<Tensor<T>>`, `forward_graph(&Comp<T>, training: bool, rng: &mut Rng) -> Result<(Comp<T>, Vec<Comp<T>>)>`, `forward_graph_with_rope(input, training, rng, rope: Option<&RotaryPositionalEncoding>)`, `params()`, `set_params(&[Tensor<T>])`, and `param_count()`. Fields expose attention, two feed-forward Dense layers, two LayerNorms, dimensions, and dropout. Inputs/outputs use `[batch, sequence, embed_dim]`; feed-forward width is `ffn_dim`.

## Token embeddings

`layers::spec::TokenEmbedding<T>` (aliases `TokenEmbed<T>` and `TokenEmbedder<T>`) stores a `vocab_sz`, `embed_dim`, and public weight table.

```rust
pub fn new(vocab_sz: usize, embed_dim: usize, initializer: Initializer,
           rng: &mut Rng, device: Device) -> Result<Self>
pub fn forward(&self, token_ids: &Tensor<i32>) -> Result<Tensor<T>>
pub fn to_device(&mut self, device: Device) -> Result<()>
pub fn with_device(self, device: Device) -> Result<Self>
pub fn validate_token_indices(token_ids: &Tensor<i32>, vocab_sz: usize) -> Result<Vec<usize>>
```

Token IDs may have any rank; output has the same leading shape with `embed_dim` appended. IDs outside `[0, vocab_sz)` and device mismatches return an error. `validate_token_indices` flattens validated IDs to usize indexes.

## Positional encodings

| Type (aliases) | Signatures |
| --- | --- |
| `SinusoidalPositionalEncoding` (`PositionalEncoding`, `PosEncoder`, `SinePosEncoder`) | `new() -> Self`; `forward<T>(&Tensor<T>) -> Result<Tensor<T>>`; `encode<T>(seq_len, embed_dim, device) -> Result<Tensor<T>>`; `param_count()`. |
| `RotaryPositionalEncoding` (`RotaryEncoding`, `RotEncoder`, `Rope`, `RoPE`) | `new() -> Self` (base 10,000); `new_with_base(base: f64) -> Result<Self>`; `forward<T>(&Tensor<T>) -> Result<Tensor<T>>`; `encode<T>(seq_len, embed_dim, device)`; `encode_with_base<T>(seq_len, embed_dim, base, device)`; `forward_graph<T>(&Comp<T>) -> Result<Comp<T>>`; `param_count()`. |

Sinusoidal `forward` adds a position table to the input; the sequence and embedding dimensions are inferred from the input. Rotary encoding is exposed as an input/graph transform and can also be passed to attention graph methods. Encoding tables are generated on the requested Utilities device and have no learned parameters.

## Sequential helpers

`Sequential` includes `add_lstm`/`emplace_lstm`/`append_lstm`, the matching GRU family, `add_attention`, multi-head attention aliases (`add_multihead_attention`, `add_mh_attention`, causal counterparts, explicit `emplace_*`, and `append_*`), transformer encoder aliases, and positional-encoding builders (`add_sinusoidal_positional_encoding`, `add_sin_encoder`, `add_rotary_positional_encoding`, `add_rope(base)`). For `add_lstm`/`add_gru`, the layer uses the model's internal seeded RNG and its convenience initializer. See [Model building](model.md).

## Training-mode note

The transformer graph API accepts `training` and an RNG for dropout handling. The plain `forward` uses a fixed local RNG with `training = false`. `Sequential` does not currently pass a training-mode flag through its general `Layer::forward` dispatch; consider this when expecting training-time dropout behavior.
