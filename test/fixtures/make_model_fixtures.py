# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "torch==2.9.1",
#     "transformers==4.57.1",
#     "safetensors==0.8.0",
#     "numpy==2.5.5",
# ]
# ///
"""Fixtures for the reference model of lLLM (CPU, float32).

    uv run test/fixtures/make_model_fixtures.py --model-dir <snapshot dir>
    uv run test/fixtures/make_model_fixtures.py --model-dir <dir> --debug

Writes, under test/fixtures/:

tiny-qwen3/{config.json, model.safetensors}
    A random Qwen3 (2 layers, hidden 64, 4 heads, 2 key heads, head_dim
    24, intermediate 32, vocabulary 256, tied embeddings), seed 0, in
    float32. Norm weights are random, not 1.

model_cases_tiny.json + model_cases_tiny.safetensors
    The JSON lists {name, tokens}; the safetensors file holds, per case,
    `<name>`: the logits of every position of that sequence, numpy shape
    (T, vocab), which lLLM reads as a (vocab, T) matrix.

ops_cases.safetensors
    Single operations, with the tiny model's rotary embedding and
    `scaled_dot_product_attention`. Axis order: the arrays are stored
    as (T, heads, head_dim) numpy arrays, which lLLM reads as
    (head_dim, heads, T), the layout of `rope!` and `attention`.
      rope_in, rope_out   (T, heads, head_dim), rope_p0 = [p0]
      attn<i>_q           (T, heads, head_dim)
      attn<i>_k, _v       (n, kv_heads, head_dim)   (n >= T filled positions)
      attn<i>_out         (T, heads, head_dim)
    The queries are the last T of the n positions; theta is 10000.

model_cases_qwen3.safetensors + model_cases_qwen3.json  (--model-dir)
    For three prompts of the real Qwen3-0.6B in float32 (`p0` short
    English, `p1` chat template with a system message, `p2` about 200
    tokens with non-ASCII text), per prompt `<p>_ids` (T,) int64,
    `<p>_logits` (T, 1024) float32: the logits of every position at the
    vocabulary indices `indices` (1024 fixed ids, seed 0, the same for
    all prompts), `<p>_top_ids` (T, 20) int64 and `<p>_top_vals` (T, 20)
    float32: the 20 largest logits of every position, largest first.

--debug also writes debug/hidden_p0.safetensors (ignored by git):
`hidden` (num_layers + 1, hidden): the hidden states of the last position
of prompt p0 as `transformers` reports them: row 0 the embedding, row i
the output of layer i - 1 (0-based layers), the last row after the final
norm (so it differs from lLLM's trace of the last layer).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers import Qwen3Config, Qwen3ForCausalLM
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

HERE = Path(__file__).resolve().parent
torch.set_grad_enabled(False)


def f32(t):
    return np.ascontiguousarray(t.detach().to(torch.float32).numpy())


def make_tiny():
    torch.manual_seed(0)
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=24,
        max_position_embeddings=512,
        rope_theta=10000.0,
        rms_norm_eps=1e-6,
        tie_word_embeddings=True,
        attention_bias=False,
    )
    model = Qwen3ForCausalLM(cfg).eval()
    for name, p in model.named_parameters():
        if "norm" in name:
            p.copy_(torch.empty_like(p).uniform_(0.5, 1.5))
        elif "embed" in name:
            p.copy_(torch.randn_like(p))
        else:
            p.copy_(torch.randn_like(p) * 0.2)
    out = HERE / "tiny-qwen3"
    model.save_pretrained(out, safe_serialization=True)
    (out / "generation_config.json").unlink(missing_ok=True)
    return model


def tiny_cases(model):
    gen = torch.Generator().manual_seed(1)
    cases, arrays = [], {}
    for length in (1, 2, 17, 64):
        ids = torch.randint(0, 256, (length,), generator=gen)
        logits = model(ids[None]).logits[0]
        name = f"len{length}"
        cases.append({"name": name, "tokens": ids.tolist()})
        arrays[name] = f32(logits)
    (HERE / "model_cases_tiny.json").write_text(json.dumps(cases) + "\n")
    save_file(arrays, HERE / "model_cases_tiny.safetensors")


def op_cases(model):
    cfg = model.config
    heads, kvh, hd = cfg.num_attention_heads, cfg.num_key_value_heads, 24
    gen = torch.Generator().manual_seed(2)
    arrays = {}

    # rope: HF layout is (batch, heads, T, head_dim)
    T, p0 = 7, 5
    x = torch.randn(1, heads, T, hd, generator=gen)
    pos = torch.arange(p0, p0 + T)[None]
    cos, sin = model.model.rotary_emb(x, pos)
    rotated, _ = apply_rotary_pos_emb(x, x, cos, sin)
    arrays["rope_in"] = f32(x[0].permute(1, 0, 2))
    arrays["rope_out"] = f32(rotated[0].permute(1, 0, 2))
    arrays["rope_p0"] = np.array([p0], dtype=np.int64)

    # attention: the last T of n positions, causal, grouped keys
    for i, (T, n) in enumerate([(5, 12), (6, 6), (1, 9)]):
        q = torch.randn(1, heads, T, hd, generator=gen) * 1.5
        k = torch.randn(1, kvh, n, hd, generator=gen) * 1.5
        v = torch.randn(1, kvh, n, hd, generator=gen)
        mask = torch.ones(T, n, dtype=torch.bool).tril(n - T)
        out = torch.nn.functional.scaled_dot_product_attention(
            q,
            k.repeat_interleave(heads // kvh, dim=1),
            v.repeat_interleave(heads // kvh, dim=1),
            attn_mask=mask,
        )
        arrays[f"attn{i}_q"] = f32(q[0].permute(1, 0, 2))
        arrays[f"attn{i}_k"] = f32(k[0].permute(1, 0, 2))
        arrays[f"attn{i}_v"] = f32(v[0].permute(1, 0, 2))
        arrays[f"attn{i}_out"] = f32(out[0].permute(1, 0, 2))
    save_file(arrays, HERE / "ops_cases.safetensors")


LONG_TEXT = (
    "Zürich, Köln and São Paulo are cities where people write naïve "
    "café menus with déjà vu. 東京は日本の首都であり、人口が多い。"
    "مرحبا بالعالم، هذا نص قصير بالعربية. Привет, мир! "
    "Prices: €12.50, £9, ¥1000. Emoji: 🙂🚀. "
    "The quick brown fox jumps over the lazy dog; sphinx of black quartz, "
    "judge my vow. In 1969 humans first walked on the Moon, and the "
    "computers that guided them had less memory than a modern greeting "
    "card. Ελληνικά, עברית, हिन्दी and 한국어 all appear here too. "
)


def real_cases(model_dir, debug):
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.float32
    ).eval()
    chat = tok.apply_chat_template(
        [
            {"role": "system", "content": "You are a terse assistant."},
            {"role": "user", "content": "What is 17 times 23? Answer briefly."},
        ],
        tokenize=False,
        add_generation_prompt=True,
    )
    texts = {
        "p0": "The capital of France is Paris, and it lies on the Seine.",
        "p1": chat,
        "p2": LONG_TEXT * 2,
    }
    vocab = model.config.vocab_size
    rng = np.random.default_rng(0)
    indices = np.sort(rng.choice(vocab, size=1024, replace=False))
    arrays = {"indices": indices.astype(np.int64)}
    index = {}
    for name, text in texts.items():
        ids = tok(text, add_special_tokens=False)["input_ids"]
        if name == "p2":
            assert len(ids) >= 200, len(ids)
            ids = ids[:200]
        ids_t = torch.tensor(ids)[None]
        out = model(ids_t, output_hidden_states=debug and name == "p0")
        logits = out.logits[0]
        top = logits.topk(20, dim=-1)
        arrays[f"{name}_ids"] = np.array(ids, dtype=np.int64)
        arrays[f"{name}_logits"] = f32(logits[:, torch.from_numpy(indices)])
        arrays[f"{name}_top_ids"] = top.indices.numpy().astype(np.int64)
        arrays[f"{name}_top_vals"] = f32(top.values)
        index[name] = {"text": text, "tokens": len(ids)}
        if debug and name == "p0":
            hidden = torch.stack([h[0, -1] for h in out.hidden_states])
            d = HERE / "debug"
            d.mkdir(exist_ok=True)
            save_file({"hidden": f32(hidden)}, d / "hidden_p0.safetensors")
    save_file(arrays, HERE / "model_cases_qwen3.safetensors")
    (HERE / "model_cases_qwen3.json").write_text(
        json.dumps(index, ensure_ascii=False, indent=1) + "\n"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()
    model = make_tiny()
    tiny_cases(model)
    op_cases(model)
    real_cases(args.model_dir, args.debug)


if __name__ == "__main__":
    main()
