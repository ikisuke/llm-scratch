# Qwen3-style Transformer from scratch

`qwen3_scratch.py` is a compact educational implementation of the dense Qwen3
decoder architecture in PyTorch. It is intentionally tiny by default, so you can
read the whole model and run a forward pass locally.

It implements:

- decoder-only causal language modeling
- Pre-RMSNorm Transformer blocks
- grouped-query attention (GQA)
- RoPE rotary position embeddings
- QK-Norm on query/key heads
- SwiGLU MLP
- bias-free attention and MLP projections

Run:

```powershell
python qwen3_scratch.py
```

Run tests:

```powershell
python test_qwen3_scratch.py
```

The script creates random token IDs, computes next-token logits and loss, then
does greedy generation. It does not load Qwen3 pretrained weights or tokenizer;
the goal is to show the structure of the model itself.

## Architecture map

```text
token ids
  -> token embedding
  -> N x decoder layer
       -> RMSNorm
       -> Q/K/V projections
       -> QK-Norm
       -> RoPE
       -> grouped causal self-attention
       -> residual add
       -> RMSNorm
       -> SwiGLU MLP
       -> residual add
  -> final RMSNorm
  -> LM head
  -> next-token logits
```

To make it larger, edit `Qwen3Config` in `demo()`. For example, increasing
`hidden_size`, `num_hidden_layers`, and `intermediate_size` moves it closer to a
real language model, but memory usage rises quickly.
