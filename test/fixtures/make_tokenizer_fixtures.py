# /// script
# requires-python = ">=3.10"
# dependencies = ["tokenizers==0.22.1"]
# ///
"""Records the outputs of the Python `tokenizers` library for lLLM.

    uv run test/fixtures/make_tokenizer_fixtures.py --model-dir <snapshot dir>

Writes, next to this script:
    tiny-tokenizer/tokenizer.json    a small BPE tokenizer with the
                                     normaliser, pre-tokeniser, decoder and
                                     kinds of added tokens of Qwen3
    tokenizer_cases_tiny.json        cases {text, ids, decoded[, decoded_skip]}
    tokenizer_cases_qwen3.json       the same cases through the real Qwen3
                                     tokenizer.json found in --model-dir
"""

import argparse
import json
import random
import sys
from pathlib import Path

from tokenizers import AddedToken, Regex, Tokenizer, decoders, models
from tokenizers import normalizers, pre_tokenizers, processors, trainers

HERE = Path(__file__).resolve().parent

PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)

CORPUS = """\
The quick brown fox jumps over the lazy dog. It's a truth universally
acknowledged that a single man in possession of a good fortune must be in
want of a wife. We'll see what they've done; I'm sure you'd agree.
def fibonacci(n):
    if n < 2:
        return n
    return fibonacci(n - 1) + fibonacci(n - 2)

for i in range(10):
    print(f"fib({i}) = {fibonacci(i)}")
function add(a, b) {
\treturn a + b;
}
In 2024 the model had 600 million parameters, 28 layers and 1024 hidden
units; the context length was 40960 tokens. Prices rose 3.5% to $12.99.
Language models read text as tokens: pieces of words, spaces, digits and
punctuation. A tokenizer splits the text, maps each piece to an integer,
and the model predicts the next integer. Thinking about it again, the
answer is yes, and then we call the tool with the arguments it needs.
Hello, world! How are you today? I am fine, thank you very much.
{"name": "get_weather", "arguments": {"city": "Paris", "unit": "celsius"}}
"""

EXTRA_CORPUS = """\
Natural language processing turns sentences into numbers. Every character
of every language is first a sequence of bytes, and common sequences of
bytes are merged into larger pieces: "ing", "tion", "the", "and", " of".
\u4f60\u597d\uff0c\u4e16\u754c\u3002\u4eca\u5929\u5929\u6c14\u5f88\u597d\uff0c\u6211\u4eec\u53bb\u516c\u56ed\u73a9\u3002
\u0645\u0631\u062d\u0628\u0627 \u0628\u0627\u0644\u0639\u0627\u0644\u0645\u060c \u0643\u064a\u0641 \u062d\u0627\u0644\u0643 \u0627\u0644\u064a\u0648\u0645\u061f
caf\u00e9 na\u00efve r\u00e9sum\u00e9 \u00fcber \u0441\u043f\u0430\u0441\u0438\u0431\u043e \u043f\u0440\u0438\u0432\u0435\u0442 \u0301
\U0001F600 \U0001F44D \U0001F44D\U0001F3FD \u2764\uFE0F \U0001F680
import numpy as np; x = np.zeros((3, 4)); y = x.T @ x; print(y.shape)
class Node:
    def __init__(self, value, next=None):
        self.value = value
        self.next = next
SELECT name, age FROM users WHERE age > 30 ORDER BY name;
Monday Tuesday Wednesday Thursday Friday Saturday Sunday January February
the of and to in is that it was for on are as with his they at be this
from have or by one had not but what all were when we there can an your
which their said if do will each about how up out them then she many some
so these would other into has more her two like him see time could no make
than first been its who now people my made over did down only way find use
may water long little very after words called just where most know
"""

# Added tokens of the tiny tokenizer: the Qwen3 kinds (special and not,
# sharing prefixes) and one of each flag Qwen3 does not use.
TINY_ADDED = [
    AddedToken("<|endoftext|>", special=True, normalized=False),
    AddedToken("<|im_start|>", special=True, normalized=False),
    AddedToken("<|im_end|>", special=True, normalized=False),
    AddedToken("<tool_call>", special=False, normalized=False),
    AddedToken("</tool_call>", special=False, normalized=False),
    AddedToken("<think>", special=False, normalized=False),
    AddedToken("</think>", special=False, normalized=False),
    AddedToken("<|lstrip|>", special=False, normalized=False, lstrip=True),
    AddedToken("<|rstrip|>", special=False, normalized=False, rstrip=True),
    AddedToken("<|word|>", special=False, normalized=False, single_word=True),
    AddedToken("<|norm|>", special=False, normalized=True),
    AddedToken("<|both|>", special=True, normalized=True,
               lstrip=True, rstrip=True),
]


def make_tiny(path):
    tok = Tokenizer(models.BPE())
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(PATTERN), "isolated", invert=False),
        pre_tokenizers.ByteLevel(
            add_prefix_space=False, trim_offsets=False, use_regex=False
        ),
    ])
    tok.decoder = decoders.ByteLevel()
    tok.post_processor = processors.ByteLevel(trim_offsets=False)
    trainer = trainers.BpeTrainer(
        vocab_size=1000,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator([CORPUS + EXTRA_CORPUS] * 3, trainer)
    tok.add_tokens(TINY_ADDED)
    path.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(path))
    return Tokenizer.from_file(str(path))


def long_text():
    rng = random.Random(20260101)
    words = CORPUS.split()
    pieces = [
        lambda: " ".join(rng.choice(words) for _ in range(rng.randint(3, 14))),
        lambda: "\n" + "    " * rng.randint(0, 4) + rng.choice(words) + "(x):",
        lambda: "\t" * rng.randint(1, 3) + "return " + rng.choice(words),
        lambda: "  " * rng.randint(1, 5),
        lambda: "\n" * rng.randint(1, 4),
        lambda: "\r\n",
        lambda: str(rng.randint(0, 10**rng.randint(1, 9))),
        lambda: rng.choice(["'s", "'T", "'LL", "'re", "n't", "'d"]),
        lambda: "".join(chr(rng.randint(0x4E00, 0x9FFF))
                        for _ in range(rng.randint(1, 12))),
        lambda: "".join(chr(rng.randint(0x0627, 0x064A))
                        for _ in range(rng.randint(2, 9))),
        lambda: rng.choice(["😀", "👍🏽", "👨\u200d👩\u200d👧", "🇫🇷", "é"]),
        lambda: "e\u0301" + rng.choice(["a\u0308", "n\u0303", "A\u030a"]),
        lambda: rng.choice(["\u00a0", "\u2003", "\u3000", "\u200b", "\u2028"]),
        lambda: rng.choice(["<think>", "</think>", "<tool_call>",
                            "<|im_start|>", "<|im_end|>", "<|endoftext|>"]),
        lambda: rng.choice(["!!", "...", "->", "{}", "[]", "==", "$$", "#!/"]),
    ]
    out = []
    size = 0
    while size < 21000:
        s = rng.choice(pieces)()
        s += rng.choice(["", " ", " ", "  ", "\n"])
        out.append(s)
        size += len(s.encode())
    return "".join(out)


def cases():
    t = []

    def add(*texts):
        t.extend(texts)

    add(
        "",
        " ",
        "   \n\n  \t ",
        "\n",
        "\r\n",
        "\r\n\r\n \r\n",
        "Hello, world!",
        "The quick brown fox jumps over the lazy dog.",
        "  leading spaces and trailing spaces   ",
        "\n\nleading newlines\n\n",
        "trailing tab\t",
        "\ttab first",
        "It's we'll they've I'm you'd she's",
        "IT'S WE'LL THEY'VE I'M YOU'D HE'S DON'T",
        "It'S we'Ll Don'T 'tis 'twas '' ''s",
        "0 1 12 123 1234 12345 3.14159 1,000,000 -42 +7 1e10",
        "x=1+2*3;y=0x1F",
        "def f(x):\n    if x:\n        return 1\n\treturn 2\n",
        "int main() {\n\tprintf(\"hi\\n\");\n\treturn 0;\n}\n",
        "a  b   c    d     e",
        "line1\nline2\n\nline4\n\n\n\nline8",
        "line1\r\nline2\r\n\r\nline4",
        "trailing spaces before newline   \nnext   \n   \n",
        "word   \n   word",
        "\u4f60\u597d\uff0c\u4e16\u754c\uff01\u8fd9\u662f\u4e00\u4e2a\u6d4b\u8bd5\u3002",
        "\u65e5\u672c\u8a9e\u306e\u30c6\u30ad\u30b9\u30c8\u3068\u30ab\u30bf\u30ab\u30ca",
        "\ud55c\uad6d\uc5b4 \ud14d\uc2a4\ud2b8",
        "\u0645\u0631\u062d\u0628\u0627 \u0628\u0627\u0644\u0639\u0627\u0644\u0645\u060c \u0643\u064a\u0641 \u062d\u0627\u0644\u0643\u061f",
        "\u0627\u0644\u0639\u0631\u0628\u064a\u0629 \u0661\u0662\u0663 \u0664\u0665\u0666",
        "\u041f\u0440\u0438\u0432\u0435\u0442, \u043c\u0438\u0440! \u03a3\u03b5 \u03b1\u03b3\u03b1\u03c0\u03ce",
        "\u0928\u092e\u0938\u094d\u0924\u0947 \u0926\u0941\u0928\u093f\u092f\u093e \u0e2a\u0e27\u0e31\u0e2a\u0e14\u0e35",
        "\U0001F600 \U0001F44D \U0001F44D\U0001F3FD \U0001F44B\U0001F3FF!",
        "\U0001F468\u200D\U0001F469\u200D\U0001F467\u200D\U0001F466 family",
        "\U0001F1EB\U0001F1F7 \U0001F3F3\uFE0F\u200D\U0001F308 \u2764\uFE0F",
        "e\u0301 caf\u00e9 cafe\u0301 A\u030a \u00c5 n\u0303 a\u0308o\u0308u\u0308",
        "\u1100\u1161\u11a8 \u212b \ufb01 \u2126 \u00b2 \u2460 \u00bd",
        "a\u00a0b \u00a0 \u00a0\u00a0 non\u00a0breaking",
        "a\u2003b\u2002c\u2009d\u200ae\u202ff\u205fg\u3000h",
        "zero\u200bwidth\u200c\u200djoiners\ufeffbom",
        "line\u2028sep\u2029para\u0085nel\u000bvt\u000cff",
        "\u2003 leading em space",
        "trailing nbsp\u00a0",
        "\x00\x01\x02 control \x7f chars \x1b[0m",
        "!!! ??? ... --- === ### *** ~~~ ``` ;;; ,,,",
        "a!\nb?\n\nc.\r\nd,",
        " !\n !\n",
        "$HOME/.config/app.toml: key = \"value\" # comment",
        "https://example.com/path?x=1&y=2#frag",
        '{"name": "get_weather", "arguments": {"city": "Paris"}}',
        "<think>",
        "</think>",
        "<tool_call>",
        "<think>reasoning</think>answer",
        "<think>\nHmm, let me think.\n</think>\n\nThe answer is 42.",
        "a <think> b </think> c",
        "<think><think></think></think>",
        "<tool_call>\n{\"name\": \"f\", \"arguments\": {}}\n</tool_call>",
        "<think></think><tool_call></tool_call>",
        "<think>\n\n</think>\n\n<tool_call>x</tool_call>\n<tool_call>y</tool_call>",
        "<|im_start|>user\nHello!<|im_end|>\n<|im_start|>assistant\n",
        "<|im_start|><|im_end|><|endoftext|>",
        "<|im_start|> <|im_end|>\n<|endoftext|>\n",
        "  <|im_start|>system\nYou are helpful.<|im_end|>  ",
        "x<|im_end|>y",
        "<|im_end|>\n\n\n<|im_start|>",
        "\u4f60\u597d<think>\u601d\u8003</think>\U0001F600<|im_end|>",
        "e\u0301<think>e\u0301</think>e\u0301",
        "<tool_calls> <think > < think> <thin <think",
        "<<think>> <</think>> <tool_call<tool_call> </tool_call></think>",
        "<|im_start|",
        "<|im_start|>|im_end|>",
        "<think>>",
        "<THINK> <Think>",
        "<|fim_prefix|>code<|fim_suffix|>more<|fim_middle|>",
        "<|object_ref_start|><|box_end|><|vision_pad|>",
        "<tool_response>ok</tool_response>",
        "<|lstrip|>",
        "a  <|lstrip|>  b",
        "a  <|rstrip|>  b",
        "a  <|rstrip|>\n\n\tb",
        "a <|both|> b",
        "a  <|norm|>  b",
        "e\u0301<|norm|>e\u0301",
        "word<|word|>word",
        "a <|word|> b",
        "<|word|>",
        "a_<|word|>.",
        "1<|word|>2",
        "\u4f60<|word|>\u597d",
        "a<|lstrip|><|rstrip|>b",
        "x   <|lstrip|><|lstrip|>   y",
        "<|lstrip|>   <|rstrip|>",
    )
    # Known differences from PCRE2 (see test_tokenizer.jl): U+180E and a
    # letter added in Unicode 16 are classified differently by Oniguruma.
    for cp in (0x180E, 70594, 90398):
        ch = chr(cp)
        add(f" {ch}{ch}\n{ch}  {ch}")
    add(long_text())
    return t


def record(tok, texts):
    ids_of_added = {
        t["id"]: t for t in json.loads(tok.to_str())["added_tokens"]
    }
    out = []
    for text in texts:
        ids = tok.encode(text, add_special_tokens=False).ids
        case = {
            "text": text,
            "ids": ids,
            "decoded": tok.decode(ids, skip_special_tokens=False),
        }
        if any(i in ids_of_added for i in ids):
            case["decoded_skip"] = tok.decode(ids, skip_special_tokens=True)
        out.append(case)
    return out


def write_cases(path, tok, texts):
    data = record(tok, texts)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
    print(f"{path}: {len(data)} cases, {path.stat().st_size} bytes")


def decode_cases(tok):
    """Id lists that need not come from encode: random ids (invalid UTF-8,
    special tokens, ids beyond the vocabulary) and every prefix and suffix of
    the ids of some multi-byte texts (characters cut between tokens)."""
    rng = random.Random(7)
    size = tok.get_vocab_size(with_added_tokens=True)
    lists = []
    for _ in range(60):
        n = rng.randint(1, 30)
        lists.append([rng.randint(0, size - 1) for _ in range(n)])
    lists.append([size + 5, 0, size + 100000])
    byte_ids = [
        tok.token_to_id(c) for c in pre_tokenizers.ByteLevel.alphabet()
    ]
    for _ in range(40):
        n = rng.randint(1, 12)
        lists.append([rng.choice(byte_ids) for _ in range(n)])
    for text in [
        "\U0001F468\u200D\U0001F469 \u4f60\u597d \u0645\u0631\u062d\u0628\u0627",
        "<think>\u00e9\U0001F44D\U0001F3FD</think>",
    ]:
        ids = tok.encode(text, add_special_tokens=False).ids
        for k in range(1, len(ids)):
            lists.append(ids[:k])
            lists.append(ids[k:])
    return [
        {
            "ids": ids,
            "decoded": tok.decode(ids, skip_special_tokens=False),
            "decoded_skip": tok.decode(ids, skip_special_tokens=True),
        }
        for ids in lists
    ]


def write_decode_cases(path, tok):
    data = decode_cases(tok)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
    print(f"{path}: {len(data)} cases, {path.stat().st_size} bytes")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True, type=Path)
    args = ap.parse_args()

    tiny = make_tiny(HERE / "tiny-tokenizer" / "tokenizer.json")
    print("tiny vocabulary:", tiny.get_vocab_size(with_added_tokens=True))
    texts = cases()
    write_cases(HERE / "tokenizer_cases_tiny.json", tiny, texts)

    real = Tokenizer.from_file(str(args.model_dir / "tokenizer.json"))
    # The flagged tokens of the tiny tokenizer do not exist in Qwen3; the
    # cases that use them are plain text there, which is still a valid test.
    write_cases(HERE / "tokenizer_cases_qwen3.json", real, texts)
    write_decode_cases(HERE / "tokenizer_cases_decode_tiny.json", tiny)
    write_decode_cases(HERE / "tokenizer_cases_decode_qwen3.json", real)


if __name__ == "__main__":
    sys.exit(main())
