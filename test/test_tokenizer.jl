# Offline tests of src/tokenizer.jl against the recorded outputs of the
# Python `tokenizers` library (test/fixtures/make_tokenizer_fixtures.py), on
# the tiny tokenizer. Test and lLLM are loaded; FIXTURES is predefined.

import JSON

const TINY_DIR = joinpath(FIXTURES, "tiny-tokenizer")

function throws_format_error(f)
    try
        f()
    catch err
        return err isa lLLM.FormatError
    end
    return false
end

# Characters that PCRE2 (Julia) and Oniguruma (Python) classify differently:
# U+180E, and letters of Unicode versions newer than the one Python's
# library knows. The cases stay in the fixtures and show up as broken where
# they differ. Which do depends on the Unicode version of the Julia that
# runs the tests: Julia 1.11 agrees with Python on the two letters.
const KNOWN_DIFFERENT = Set(
    " $c$c\n$c  $c" for c in (Char(0x180E), Char(70594), Char(90398))
)

tiny  = load_tokenizer(TINY_DIR)
cases = JSON.parsefile(joinpath(FIXTURES, "tokenizer_cases_tiny.json"))
decode_cases = JSON.parsefile(
    joinpath(FIXTURES, "tokenizer_cases_decode_tiny.json")
)

@testset "loading" begin
    @test tiny isa Tokenizer
    @test load_tokenizer(joinpath(TINY_DIR, "tokenizer.json")) isa Tokenizer
    @test vocab_size(tiny) == 1012
    @test_throws ArgumentError load_tokenizer(joinpath(FIXTURES, "nothing"))
end

@testset "encode equals Python" begin
    @test length(cases) >= 90
    @test any(c -> sizeof(c["text"]) >= 20_000, cases)
    for c in cases
        ids = encode(tiny, c["text"])
        @test ids isa Vector{Int32}
        if c["text"] in KNOWN_DIFFERENT && ids != c["ids"]
            @test_broken ids == c["ids"]
        else
            @test ids == c["ids"]
        end
    end
end

@testset "decode equals Python" begin
    for c in cases
        decoded = decode(tiny, c["ids"])
        @test decoded isa String
        @test decoded == c["decoded"]
        if haskey(c, "decoded_skip")
            @test decode(tiny, c["ids"]; skip_special = true) == c["decoded_skip"]
        end
        if !(c["text"] in KNOWN_DIFFERENT)
            @test decode(tiny, encode(tiny, c["text"])) == c["decoded"]
        end
    end
    @test count(c -> haskey(c, "decoded_skip"), cases) > 20
end

@testset "decode of ids that are not an encoding" begin
    # random ids, ids beyond the vocabulary, characters cut between tokens
    @test length(decode_cases) > 100
    @test any(c -> occursin('\uFFFD', c["decoded"]), decode_cases)
    for c in decode_cases
        @test decode(tiny, c["ids"]) == c["decoded"]
        @test decode(tiny, c["ids"]; skip_special = true) == c["decoded_skip"]
    end
end

@testset "special = false" begin
    text = "<|im_start|>user\nhi<|im_end|> <think>x</think>"
    plain = encode(tiny, text; special = false)
    with  = encode(tiny, text)
    @test decode(tiny, plain) == text
    for name in ("<|im_start|>", "<|im_end|>", "<think>", "</think>")
        id = token_id(tiny, name)
        @test id isa Int32
        @test !(id in plain)
        @test id in with
    end
    @test length(plain) > length(with)
    @test encode(tiny, "<think>"; special = false) != encode(tiny, "<think>")
end

@testset "added tokens" begin
    think = token_id(tiny, "<think>")
    call  = token_id(tiny, "<tool_call>")
    @test encode(tiny, "<think><tool_call></think>") ==
        Int32[think, call, token_id(tiny, "</think>")]
    @test token_id(tiny, "</tool_call>") != token_id(tiny, "</think>")
    @test is_special(tiny, token_id(tiny, "<|im_end|>"))
    @test !is_special(tiny, think)
    @test !is_special(tiny, 0)
    @test !is_special(tiny, -1)
    @test !is_special(tiny, 100_000)
    @test token_bytes(tiny, think) == Vector{UInt8}("<think>")
    @test decode(tiny, [think]; skip_special = true) == "<think>"
    @test decode(tiny, [token_id(tiny, "<|im_end|>")]; skip_special = true) == ""
end

@testset "vocabulary lookups" begin
    id = token_id(tiny, " the")
    @test id isa Int32
    @test token_bytes(tiny, id) == Vector{UInt8}(" the")
    @test token_id(tiny, "no such token anywhere") === nothing
    @test token_id(tiny, "a") isa Int32
    @test_throws ArgumentError token_bytes(tiny, 100_000)
    @test_throws ArgumentError token_bytes(tiny, -1)
    @test encode(tiny, "") == Int32[]
    @test decode(tiny, Int32[]) == ""
end

@testset "Detokenizer" begin
    function stream(ids; skip_special = false)
        d      = Detokenizer(tiny; skip_special)
        pieces = String[push!(d, id) for id in ids]
        push!(pieces, flush!(d))
        return pieces
    end
    for c in cases
        pieces = stream(c["ids"])
        @test all(isvalid, pieces)
        @test join(pieces) == c["decoded"]
        if haskey(c, "decoded_skip")
            @test join(stream(c["ids"]; skip_special = true)) ==
                c["decoded_skip"]
        end
    end
    # also where the bytes are invalid or cut: same text as decode
    for c in decode_cases
        pieces = stream(c["ids"])
        @test all(isvalid, pieces)
        @test join(pieces) == c["decoded"]
        @test join(stream(c["ids"]; skip_special = true)) == c["decoded_skip"]
    end

    # one character over four byte tokens comes out whole, at the last one
    bytes = [token_id(tiny, String([b])) for b in codeunits("\U0001F600")]
    @test all(b -> b isa Int32, bytes)
    d = Detokenizer(tiny)
    @test push!(d, bytes[1]) == ""
    @test push!(d, bytes[2]) == ""
    @test push!(d, bytes[3]) == ""
    @test push!(d, bytes[4]) == "\U0001F600"
    @test flush!(d) == ""

    # text before a cut character is not held back with it
    a = token_id(tiny, "a")
    d = Detokenizer(tiny)
    @test push!(d, a) == "a"
    @test push!(d, bytes[1]) == ""
    @test push!(d, a) == "\uFFFDa"
    @test flush!(d) == ""

    # an unfinished sequence at the end is what decode gives: U+FFFD
    d = Detokenizer(tiny)
    push!(d, bytes[1])
    push!(d, bytes[2])
    @test flush!(d) == decode(tiny, bytes[1:2]) == "\uFFFD"
    @test flush!(d) == ""

    # special tokens are skipped on request and return nothing
    d = Detokenizer(tiny; skip_special = true)
    @test push!(d, token_id(tiny, "<|im_end|>")) == ""
    @test push!(d, token_id(tiny, "<think>")) == "<think>"
end

@testset "unsupported components raise FormatError" begin
    json = JSON.parsefile(joinpath(TINY_DIR, "tokenizer.json"))
    mktempdir() do dir
        function load_with(change)
            copy = JSON.parse(JSON.json(json); dicttype = Dict{String, Any})
            change(copy)
            file = joinpath(dir, "tokenizer.json")
            write(file, JSON.json(copy))
            return () -> load_tokenizer(dir)
        end

        @test load_with(j -> nothing)() isa Tokenizer
        @test throws_format_error(load_with(j -> j["model"]["type"] = "Unigram"))
        @test throws_format_error(load_with(j -> j["normalizer"]["type"] = "NFKC"))
        @test throws_format_error(
            load_with(j -> j["pre_tokenizer"] = Dict("type" => "Whitespace"))
        )
        @test throws_format_error(load_with(
            j -> j["pre_tokenizer"]["pretokenizers"][2]["add_prefix_space"] = true
        ))
        @test throws_format_error(load_with(
            j -> j["pre_tokenizer"]["pretokenizers"][1]["behavior"] = "Removed"
        ))
        @test throws_format_error(load_with(j -> j["decoder"] = nothing))
        @test throws_format_error(load_with(j -> j["decoder"]["type"] = "WordPiece"))
        @test throws_format_error(
            load_with(j -> j["post_processor"] = Dict("type" => "TemplateProcessing"))
        )
        @test throws_format_error(load_with(j -> j["model"]["byte_fallback"] = true))
        @test throws_format_error(load_with(j -> j["model"]["dropout"] = 0.1))
        @test throws_format_error(load_with(j -> j["model"]["end_of_word_suffix"] = "</w>"))
        @test throws_format_error(load_with(j -> push!(j["model"]["merges"], ["zz", "zz"])))
        @test throws_format_error(load_with(j -> delete!(j, "model")))
        write(joinpath(dir, "tokenizer.json"), "{not json")
        @test throws_format_error(() -> load_tokenizer(dir))
    end
end

@testset "long runs do not fail or crawl" begin
    for s in (" "^100_000, "a"^300_000, "\n"^50_000, "1"^50_000)
        ids = encode(tiny, s)
        @test decode(tiny, ids) == s
    end
end
