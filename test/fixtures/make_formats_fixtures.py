# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "safetensors==0.8.0",
#     "numpy==2.5.5",
#     "ml_dtypes==0.7.0",
# ]
# ///
"""Fixtures for the safetensors reader of lLLM.

    uv run test/fixtures/make_formats_fixtures.py

Writes test/fixtures/python.safetensors (written by the Python
`safetensors` package) and test/fixtures/python.json (the values Python
reports for it, flattened in row-major order). Then, once, writes a file
with lLLM's `write_safetensors` (through julia) and checks that Python
loads it with the same values.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import ml_dtypes
import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent


def tensors():
    rng = np.random.default_rng(0)
    return {
        "f32_matrix": rng.standard_normal((3, 4)).astype(np.float32),
        "f16_vector": np.array([0.5, -1.25, 3.0, 65504.0, 6.1e-5], np.float16),
        "bf16_matrix": rng.standard_normal((2, 3)).astype(ml_dtypes.bfloat16),
        "f64_scalar": np.array(2.718281828459045, np.float64),
        "i64_cube": np.arange(24, dtype=np.int64).reshape(2, 3, 4) - 7,
        "i32_vector": np.array([-2**31, 0, 2**31 - 1], np.int32),
        "u8_vector": np.array([0, 1, 254, 255], np.uint8),
        "f32_empty": np.zeros((0, 3), np.float32),
    }


def flat(a):
    return [float(x) for x in a.astype(np.float64).reshape(-1)]


def main():
    data = tensors()
    path = HERE / "python.safetensors"
    save_file(data, str(path), metadata={"format": "np", "note": "lLLM"})
    expected = {}
    with safe_open(str(path), framework="numpy") as f:
        for name in f.keys():
            a = f.get_tensor(name)
            expected[name] = {
                "dtype": str(a.dtype),
                "shape": list(a.shape),
                "values": flat(a),
            }
    (HERE / "python.json").write_text(
        json.dumps(expected, indent=1, sort_keys=True) + "\n"
    )

    # A file written by lLLM must load in Python.
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "lllm.safetensors"
        code = """
using lLLM
A = reshape(Float32.(1:12), 3, 4)
B = reshape(Int64.(1:24), 4, 3, 2)
write_safetensors(ARGS[1], [
    "a" => A, "h" => Float16[1.5, -2], "b" => B, "u" => UInt8[1, 2, 3],
    "i" => Int32[7], "s" => fill(Float32(2.5)),
]; metadata = Dict("who" => "lLLM"))
"""
        subprocess.run(
            ["julia", "--project=" + str(ROOT), "-e", code, str(out)],
            check=True,
        )
        with safe_open(str(out), framework="numpy") as f:
            assert f.metadata() == {"who": "lLLM"}, f.metadata()
            a = f.get_tensor("a")
            b = f.get_tensor("b")
            # Julia (3, 4) column-major is Python [4, 3] row-major
            assert a.shape == (4, 3) and b.shape == (2, 3, 4)
            A = np.arange(1, 13, dtype=np.float32).reshape(3, 4, order="F")
            B = np.arange(1, 25, dtype=np.int64).reshape(4, 3, 2, order="F")
            assert np.array_equal(a, A.T), a
            assert np.array_equal(b, B.transpose(2, 1, 0)), b
            assert f.get_tensor("h").tolist() == [1.5, -2.0]
            assert f.get_tensor("u").tolist() == [1, 2, 3]
            assert f.get_tensor("i").tolist() == [7]
            assert f.get_tensor("s").shape == () and float(f.get_tensor("s")) == 2.5
    print("ok: a file written by lLLM loads in Python with the same values")


if __name__ == "__main__":
    sys.exit(main())
