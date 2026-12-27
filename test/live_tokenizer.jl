# Live test of src/tokenizer.jl: the real Qwen3 tokenizer against the
# recorded outputs of Python (tokenizer_cases_*qwen3.json). Run with
# LLLM_LIVE=1. FIXTURES is predefined.

import JSON

const QWEN3_DIR = joinpath(
    homedir(), ".cache", "huggingface", "hub", "models--Qwen--Qwen3-0.6B",
    "snapshots", "c1899de289a04d12100db370d81485cdf75e47ca"
)

# PCRE2 in Julia and Oniguruma in Python classify these differently (U+180E
# and letters of newer Unicode versions); see test_tokenizer.jl.
const KNOWN_DIFFERENT = Set(
    " $c$c\n$c  $c" for c in (Char(0x180E), Char(70594), Char(90398))
)

# The first call compiles; the load and encode times are of the second.
load_tokenizer(QWEN3_DIR)
load_seconds = @elapsed tok = load_tokenizer(QWEN3_DIR)
cases        = JSON.parsefile(joinpath(FIXTURES, "tokenizer_cases_qwen3.json"))
decode_cases = JSON.parsefile(
    joinpath(FIXTURES, "tokenizer_cases_decode_qwen3.json")
)

@testset "loading" begin
    @test vocab_size(tok) == 151669
    @test token_id(tok, "<|endoftext|>") == 151643
    @test token_id(tok, "<|im_start|>") == 151644
    @test token_id(tok, "<|im_end|>") == 151645
    @test token_id(tok, "<think>") == 151667
    @test token_id(tok, "</think>") == 151668
    @test is_special(tok, 151645)
    @test !is_special(tok, 151667)
    @test !is_special(tok, 0)
    @test token_bytes(tok, 0) == Vector{UInt8}("!")
    @test load_seconds < 2
    println("load (warm): ", round(load_seconds; digits = 3), " s")
end

@testset "encode and decode equal Python" begin
    @test length(cases) >= 90
    for c in cases
        ids = encode(tok, c["text"])
        if c["text"] in KNOWN_DIFFERENT && ids != c["ids"]
            @test_broken ids == c["ids"]
            continue
        end
        @test ids == c["ids"]
        @test decode(tok, c["ids"]) == c["decoded"]
        @test decode(tok, ids) == c["decoded"]
        if haskey(c, "decoded_skip")
            @test decode(tok, c["ids"]; skip_special = true) == c["decoded_skip"]
        end
    end
end

@testset "decode of ids that are not an encoding" begin
    for c in decode_cases
        @test decode(tok, c["ids"]) == c["decoded"]
        @test decode(tok, c["ids"]; skip_special = true) == c["decoded_skip"]
    end
end

@testset "Detokenizer" begin
    function stream(ids)
        d      = Detokenizer(tok)
        pieces = String[push!(d, id) for id in ids]
        push!(pieces, flush!(d))
        return pieces
    end
    for c in cases
        pieces = stream(c["ids"])
        @test all(isvalid, pieces)
        @test join(pieces) == c["decoded"]
    end
    for c in decode_cases
        @test join(stream(c["ids"])) == c["decoded"]
    end
end

@testset "special = false" begin
    text = "<|im_start|>user\nhi<|im_end|>"
    @test decode(tok, encode(tok, text; special = false)) == text
    @test 151644 in encode(tok, text)
    @test !(151644 in encode(tok, text; special = false))
end

@testset "speed" begin
    # prose without repeats of long stretches: the text of the long case
    long = first(c for c in cases if sizeof(c["text"]) >= 20_000)["text"]
    text = ""
    while sizeof(text) < 100_000
        text *= long
    end
    text = text[1:prevind(text, 100_001)]
    encode(tok, "warm up")
    fresh   = load_tokenizer(QWEN3_DIR)
    seconds = @elapsed ids = encode(fresh, text)
    @test seconds < 0.2
    println(
        "encode of ", sizeof(text), " bytes, ", length(ids), " ids, empty ",
        "cache: ", round(seconds; digits = 4), " s"
    )
end
