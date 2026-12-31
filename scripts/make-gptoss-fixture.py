"""Write a tiny synthetic GPT-OSS checkpoint in the MLX layout.

The experts are quantized and carry biases, which is exactly what a
mlx-community GPT-OSS checkpoint holds and what the storage offload must
keep applying: ``gate``/``up``/``down`` projections of every expert as
packed weights with scales and per-expert layer biases. Two quantizations
are produced: the default mxfp4 one (uint8 scales, group 32) and, with
``--affine``, an affine 4-bit one (float16 scales and biases, group 64).

The model is deterministic (seeded RNG) and tiny (a few hundred KB), so the
engine check on Metal can compare a reply generated with the experts on
storage against the resident one, token for token, in seconds.

    python scripts/make-gptoss-fixture.py <directory> [--affine]
"""

from pathlib import Path
import argparse
import json
import struct

import numpy as np

HIDDEN = 128
LAYERS = 2
HEADS = 4
KV_HEADS = 2
HEAD_DIM = 32
EXPERTS = 8
EXPERTS_PER_TOKEN = 4
INTERMEDIATE = 64
VOCAB = 96
SLIDING_WINDOW = 16

# The unknown token is the BERT tokenizer's hard-coded "[UNK]"; the rest
# are the Harmony control tokens of a real GPT-OSS vocabulary.
SPECIALS = ["[UNK]", "<|start|>", "<|end|>", "<|return|>", "<|channel|>", "<|message|>", "<|call|>", "<pad>"]
WORDS = [
    "name", "three", "colors", "and", "stop", "the", "a", "of", "red", "green", "blue", "yellow",
    "are", "is", "in", "on", "to", "it", "color", "colors", "color.", "light", "dark", "sky",
    "grass", "sun", "sea", "apple", "leaf", "night", "day", "one", "two", "four", "five",
    "first", "last", "list", "them", "all", "some", "many", "few", "very", "not", "yes", "no",
    "hello", "world", "model", "expert", "route", "token", "test", "check", "tiny", "fix",
    "ture", "essay", "done", "end", "begin", "think", "know", "say", "tell", "ask", "why",
    "how", "when", "where", "which", "who", ".", ",", "?", "!", "\n",
]


def bf16(value) -> np.ndarray:
    """float32 -> bfloat16 bits (round to nearest even), as the raw uint16."""
    bits = np.asarray(value, dtype=np.float32).view(np.uint32)
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return (rounded >> 16).astype(np.uint16)


class Safetensors:
    def __init__(self) -> None:
        self.tensors: dict[str, tuple[str, list[int], np.ndarray]] = {}

    WIDTHS = {"U8": 1, "U16": 2, "I16": 2, "F16": 2, "BF16": 2, "U32": 4, "I32": 4, "F32": 4}

    def add(self, name: str, dtype: str, shape: list[int], data: np.ndarray) -> None:
        # MLX validates the header against the byte count: a tensor written
        # wider than its dtype (a float64 left as "F32") is rejected on load.
        expected = int(np.prod(shape)) * self.WIDTHS[dtype]
        assert data.nbytes == expected, (name, dtype, shape, data.dtype, data.nbytes, expected)
        self.tensors[name] = (dtype, shape, np.ascontiguousarray(data))

    def write(self, path: Path) -> None:
        header: dict[str, dict] = {}
        offset = 0
        blob = bytearray()
        for name in sorted(self.tensors):
            dtype, shape, data = self.tensors[name]
            raw = data.tobytes()
            header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + len(raw)]}
            blob += raw
            offset += len(raw)
        text = json.dumps(header, separators=(",", ":")).encode("utf-8")
        # The safetensors header is padded so the data starts at a multiple of 8.
        length = len(text)
        padding = (8 - length % 8) % 8
        text += b" " * padding
        path.write_bytes(struct.pack("<Q", len(text)) + text + bytes(blob))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("destination", type=Path)
    parser.add_argument("--affine", action="store_true", help="affine 4-bit experts instead of mxfp4")
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(20261231)
    affine = args.affine
    group = 64 if affine else 32

    def bf16_tensor(*shape: int) -> np.ndarray:
        return bf16(rng.standard_normal(shape) * 0.05)

    weights = Safetensors()

    def linear(name: str, outputs: int, inputs: int, bias: bool = True) -> None:
        weights.add(f"{name}.weight", "BF16", [outputs, inputs], bf16_tensor(outputs, inputs))
        if bias:
            weights.add(f"{name}.bias", "BF16", [outputs], bf16_tensor(outputs))

    weights.add("model.embed_tokens.weight", "BF16", [VOCAB, HIDDEN], bf16_tensor(VOCAB, HIDDEN))
    for layer in range(LAYERS):
        prefix = f"model.layers.{layer}"
        attention = f"{prefix}.self_attn"
        linear(f"{attention}.q_proj", HEADS * HEAD_DIM, HIDDEN)
        linear(f"{attention}.k_proj", KV_HEADS * HEAD_DIM, HIDDEN)
        linear(f"{attention}.v_proj", KV_HEADS * HEAD_DIM, HIDDEN)
        linear(f"{attention}.o_proj", HIDDEN, HEADS * HEAD_DIM)
        # The sinks must be promotable to the attention's output type: for a
        # bfloat16 model that is bfloat16 (float32 is rejected by MLX).
        weights.add(f"{attention}.sinks", "BF16", [HEADS], bf16_tensor(HEADS))
        for norm in ("input_layernorm", "post_attention_layernorm"):
            weights.add(f"{prefix}.{norm}.weight", "BF16", [HIDDEN], bf16_tensor(HIDDEN))
        linear(f"{prefix}.mlp.router", EXPERTS, HIDDEN)

        # The routed experts: one stacked tensor per projection. Every expert
        # is one slice along the leading axis, as the storage planner requires.
        for projection, outputs, inputs in (("gate_proj", INTERMEDIATE, HIDDEN), ("up_proj", INTERMEDIATE, HIDDEN), ("down_proj", HIDDEN, INTERMEDIATE)):
            base = f"{prefix}.mlp.experts.{projection}"
            packed = inputs * 4 // 32
            # Packed nibbles: any bit pattern is a valid expert.
            weights.add(f"{base}.weight", "U32", [EXPERTS, outputs, packed], rng.integers(0, 2**32, size=(EXPERTS, outputs, packed), dtype=np.uint32))
            groups = inputs // group
            if affine:
                scales = (rng.uniform(0.004, 0.012, size=(EXPERTS, outputs, groups))).astype(np.float16)
                biases = rng.uniform(-0.5, 0.5, size=(EXPERTS, outputs, groups)).astype(np.float16)
                weights.add(f"{base}.scales", "F16", [EXPERTS, outputs, groups], scales.view(np.uint16))
                weights.add(f"{base}.biases", "F16", [EXPERTS, outputs, groups], biases.view(np.uint16))
            else:
                # uint8 exponents around 2^-2 keep the experts' outputs small.
                weights.add(f"{base}.scales", "U8", [EXPERTS, outputs, groups], rng.integers(124, 127, size=(EXPERTS, outputs, groups), dtype=np.uint8))
            # The layer bias of every expert: the tensor that the storage
            # offload must keep applying after the expert matmul.
            weights.add(f"{base}.bias", "BF16", [EXPERTS, outputs], bf16_tensor(EXPERTS, outputs))
    weights.add("model.norm.weight", "BF16", [HIDDEN], bf16_tensor(HIDDEN))
    linear("lm_head", VOCAB, HIDDEN, bias=False)
    # Greedy decoding must not end or blank the synthetic reply early: the
    # head's rows for the control tokens ([UNK], <|return|>, <|call|> ...) are
    # zero, so their logit is 0 -- below the winning word at every step, as
    # the largest of the word logits is positive unless all of them are (a
    # 2^-88 chance).
    head = weights.tensors["lm_head.weight"][2]
    head[: len(SPECIALS)] = 0
    weights.write(args.destination / "model.safetensors")

    quantization = {"group_size": group, "bits": 4}
    if not affine:
        quantization["mode"] = "mxfp4"
    configuration = {
        "model_type": "gpt_oss",
        "architectures": ["GPTOSSModel"],
        "hidden_size": HIDDEN,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "head_dim": HEAD_DIM,
        "num_local_experts": EXPERTS,
        "num_experts_per_tok": EXPERTS_PER_TOKEN,
        "intermediate_size": INTERMEDIATE,
        "vocab_size": VOCAB,
        "rms_norm_eps": 1e-5,
        "sliding_window": SLIDING_WINDOW,
        "rope_theta": 10000.0,
        "max_position_embeddings": 256,
        "quantization": quantization,
    }
    (args.destination / "config.json").write_text(json.dumps(configuration, indent=2) + "\n")

    vocabulary = SPECIALS + WORDS
    assert len(vocabulary) <= VOCAB, (len(vocabulary), VOCAB)
    vocabulary += [f"<|t{index}|>" for index in range(VOCAB - len(vocabulary))]
    # A BERT (WordPiece) tokenizer over whole words: swift-transformers
    # reads it without merges, and a word of the vocabulary is one token.
    tokenizer = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [],
        "normalizer": None,
        "pre_tokenizer": None,
        "post_processor": None,
        "decoder": None,
        "model": {"type": "WordPiece", "unk_token": "[UNK]", "vocab": {token: index for index, token in enumerate(vocabulary)}},
    }
    (args.destination / "tokenizer.json").write_text(json.dumps(tokenizer, indent=2) + "\n")
    (args.destination / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "BertTokenizer",
        "do_lower_case": True,
        "unk_token": "[UNK]",
        "eos_token": "<|return|>",
        "pad_token": "<pad>",
        "chat_template": (
            "{% for message in messages %}{{ message['content'] }}{% endfor %}"
        ),
    }, indent=2) + "\n")
    (args.destination / "generation_config.json").write_text(json.dumps({"eos_token_id": 3, "pad_token_id": 7}) + "\n")
    print(f"wrote {args.destination} ({'affine 4-bit' if affine else 'mxfp4'} experts with biases, {VOCAB} tokens)")


if __name__ == "__main__":
    main()
