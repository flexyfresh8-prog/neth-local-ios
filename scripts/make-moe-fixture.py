"""Write a tiny synthetic qwen3moe GGUF for the storage offload checks.

The model is deterministic (seeded RNG, F32 weights) so decode logits can be
compared exactly between the normal load and the storage offload load.
"""

from pathlib import Path
import argparse

import gguf
import numpy as np


N_EMBD = 64
N_LAYER = 2
N_HEAD = 4
N_HEAD_KV = 2
N_EMBD_HEAD = 16
N_EXPERT = 8
N_EXPERT_USED = 2
N_FF_EXP = 16
N_VOCAB = 32
CTX = 256


def tensor(rng, *shape):
    return (rng.standard_normal(shape) * 0.05).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    args.destination.parent.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(20261229)
    writer = gguf.GGUFWriter(str(args.destination), "qwen3moe")

    writer.add_uint32("qwen3moe.context_length", CTX)
    writer.add_uint32("qwen3moe.embedding_length", N_EMBD)
    writer.add_uint32("qwen3moe.block_count", N_LAYER)
    writer.add_uint32("qwen3moe.attention.head_count", N_HEAD)
    writer.add_uint32("qwen3moe.attention.head_count_kv", N_HEAD_KV)
    writer.add_uint32("qwen3moe.attention.key_length", N_EMBD_HEAD)
    writer.add_uint32("qwen3moe.attention.value_length", N_EMBD_HEAD)
    writer.add_float32("qwen3moe.attention.layer_norm_rms_epsilon", 1e-5)
    writer.add_uint32("qwen3moe.expert_count", N_EXPERT)
    writer.add_uint32("qwen3moe.expert_used_count", N_EXPERT_USED)
    writer.add_uint32("qwen3moe.expert_feed_forward_length", N_FF_EXP)
    # no tokenizer: raw token ids drive the checks
    writer.add_string("tokenizer.ggml.model", "none")
    writer.add_uint32("qwen3moe.vocab_size", N_VOCAB)

    def add(name: str, data: np.ndarray) -> None:
        writer.add_tensor(name, data)

    add("token_embd.weight", tensor(rng, N_VOCAB, N_EMBD))
    add("output_norm.weight", np.ones(N_EMBD, dtype=np.float32))
    add("output.weight", tensor(rng, N_VOCAB, N_EMBD))

    for layer in range(N_LAYER):
        p = f"blk.{layer}."
        add(p + "attn_norm.weight", np.ones(N_EMBD, dtype=np.float32))
        add(p + "attn_q.weight", tensor(rng, N_HEAD * N_EMBD_HEAD, N_EMBD))
        add(p + "attn_k.weight", tensor(rng, N_HEAD_KV * N_EMBD_HEAD, N_EMBD))
        add(p + "attn_v.weight", tensor(rng, N_HEAD_KV * N_EMBD_HEAD, N_EMBD))
        add(p + "attn_output.weight", tensor(rng, N_EMBD, N_HEAD * N_EMBD_HEAD))
        add(p + "attn_q_norm.weight", np.ones(N_EMBD_HEAD, dtype=np.float32))
        add(p + "attn_k_norm.weight", np.ones(N_EMBD_HEAD, dtype=np.float32))
        add(p + "ffn_norm.weight", np.ones(N_EMBD, dtype=np.float32))
        add(p + "ffn_gate_inp.weight", tensor(rng, N_EXPERT, N_EMBD))
        # gguf stores ne reversed from the numpy shape
        add(p + "ffn_gate_exps.weight", tensor(rng, N_EXPERT, N_FF_EXP, N_EMBD))
        add(p + "ffn_up_exps.weight", tensor(rng, N_EXPERT, N_FF_EXP, N_EMBD))
        add(p + "ffn_down_exps.weight", tensor(rng, N_EXPERT, N_EMBD, N_FF_EXP))

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    expert_bytes = 3 * N_LAYER * N_EMBD * N_FF_EXP * N_EXPERT * 4
    print(f"wrote {args.destination} ({args.destination.stat().st_size} bytes, "
          f"routed experts {expert_bytes})")


if __name__ == "__main__":
    main()
