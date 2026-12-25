# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "torch==2.9.1",
#     "transformers==4.57.1",
#     "safetensors==0.8.0",
#     "numpy==2.5.5",
# ]
# ///
"""Fixtures for greedy generation in lLLM (CPU, float32).

    uv run test/fixtures/make_generate_fixtures.py --model-dir <snapshot dir>

Writes, under test/fixtures/:

generate_cases_tiny.json
    For the tiny random model of tiny-qwen3/ (no end token), three token
    sequences and the 16 tokens that `generate(do_sample=False)` appends.

generate_cases_qwen3.json   (needs --model-dir)
    For the real Qwen3-0.6B, two prompts: `plain` (text) and `chat` (the
    chat template with a system message and enable_thinking=False). Per
    case `ids` (the prompt tokens) and `tokens` (the 48 tokens that
    `generate(do_sample=False, max_new_tokens=48)` appends), `text`.

Nothing from generation_config.json may be active (it has sampling and,
for some models, a repetition penalty): the arguments are explicit, and
the result is compared with a manual argmax loop that runs the whole
sequence through the model at every step. An end token inside the 48
tokens is an error: the cases are chosen so that there is none.
"""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent


def greedy(model, ids, n, pad):
    x = torch.tensor(ids)[None]
    with torch.no_grad():
        out = model.generate(
            x,
            attention_mask=torch.ones_like(x),
            do_sample=False,
            max_new_tokens=n,
            min_new_tokens=None,
            temperature=None,
            top_k=None,
            top_p=None,
            min_p=None,
            repetition_penalty=1.0,
            no_repeat_ngram_size=0,
            num_beams=1,
            eos_token_id=None,
            pad_token_id=pad,
        )
    got = out[0, len(ids):].tolist()
    assert len(got) == n, len(got)

    seq = list(ids)
    manual = []
    with torch.no_grad():
        for _ in range(n):
            logits = model(torch.tensor(seq)[None]).logits[0, -1]
            t = int(logits.argmax())
            manual.append(t)
            seq.append(t)
    assert manual == got, (manual, got)
    return got


def tiny_cases():
    model = AutoModelForCausalLM.from_pretrained(
        HERE / "tiny-qwen3", dtype=torch.float32
    ).eval()
    gen = torch.Generator().manual_seed(3)
    cases = []
    for length in (1, 5, 30):
        ids = torch.randint(0, 256, (length,), generator=gen).tolist()
        cases.append({"ids": ids, "tokens": greedy(model, ids, 16, 0)})
    (HERE / "generate_cases_tiny.json").write_text(json.dumps(cases) + "\n")


def real_cases(model_dir):
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.float32
    ).eval()
    print("generation_config:", model.generation_config)
    chat = tok.apply_chat_template(
        [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Explain what a hash table is."},
        ],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    texts = {
        "plain": "The capital of France is Paris, and it lies on the",
        "chat": chat,
    }
    eos = set(model.generation_config.eos_token_id)
    pad = tok.pad_token_id
    cases = {}
    for name, text in texts.items():
        ids = tok(text, add_special_tokens=False)["input_ids"]
        got = greedy(model, ids, 48, pad)
        assert not eos & set(got), name
        cases[name] = {
            "prompt": text,
            "ids": ids,
            "tokens": got,
            "text": tok.decode(got),
        }
    (HERE / "generate_cases_qwen3.json").write_text(
        json.dumps(cases, ensure_ascii=False, indent=1) + "\n"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir")
    args = ap.parse_args()
    tiny_cases()
    if args.model_dir:
        real_cases(args.model_dir)


if __name__ == "__main__":
    main()
