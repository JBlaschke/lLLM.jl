# Byte-level BPE tokenizer and streaming detokenizer; the contract is
# docs/architecture.md, section 7.

export Tokenizer, Detokenizer
export load_tokenizer, encode, decode, token_id, token_bytes, is_special
export vocab_size, flush!

# FormatError lives in safetensors.jl, which another unit writes; until the
# two are merged it may not exist, and the tests accept either type.
function _tokenizer_format_error(msg)
    if isdefined(@__MODULE__, :FormatError)
        throw(getfield(@__MODULE__, :FormatError)(msg))
    end
    throw(ArgumentError(msg))
end

struct AddedToken
    id::Int32
    content::String
    special::Bool
    normalized::Bool
    lstrip::Bool
    rstrip::Bool
    single_word::Bool
end

# Added tokens that are matched in one pass (raw text or normalised text).
struct _Matcher
    tokens::Vector{AddedToken}
    first::BitVector            # byte + 1 -> some token starts with it
end

function _Matcher(tokens::Vector{AddedToken})
    first = falses(256)
    for t in tokens
        first[Int(codeunits(t.content)[1]) + 1] = true
    end
    return _Matcher(tokens, first)
end

"""
    Tokenizer

A byte-level BPE tokenizer read from a Hugging Face `tokenizer.json` by
[`load_tokenizer`](@ref). It caches the pieces of words it has seen, so it
is not safe to use from several threads at once.
"""
struct Tokenizer
    pieces::Vector{String}          # id + 1 -> bytes of the token
    present::BitVector              # id + 1 -> the id exists
    special::BitVector              # id + 1 -> special added token
    vocab::Dict{String, Int32}      # bytes -> id, the model vocabulary
    byte_ids::Vector{Int32}         # byte + 1 -> id, -1 if absent
    merges::Dict{UInt64, UInt64}    # a << 32 | b -> rank << 32 | merged id
    ignore_merges::Bool
    nfc::Bool
    split::Regex
    added::Dict{String, Int32}      # content -> id
    raw::_Matcher                   # added tokens matched before normalising
    normalized::_Matcher            # and after
    cache::Dict{String, Vector{Int32}}
end

function Base.show(io::IO, t::Tokenizer)
    print(io, "Tokenizer(", vocab_size(t), " tokens, ")
    print(io, length(t.merges), " merges)")
end

const _CACHE_LIMIT = 200_000

# The GPT-2 table: printable bytes stand for themselves, the others are
# numbered from U+0100 up, in byte order.
function _byte_chars()
    chars = Vector{Char}(undef, 256)
    next  = 256
    for b in 0:255
        if 33 <= b <= 126 || 161 <= b <= 172 || 174 <= b <= 255
            chars[b + 1] = Char(b)
        else
            chars[b + 1] = Char(next)
            next        += 1
        end
    end
    return chars
end

const _BYTE_CHARS = _byte_chars()
const _CHAR_BYTES = Dict{Char, UInt8}(
    c => UInt8(b - 1) for (b, c) in enumerate(_BYTE_CHARS)
)

# Bytes of a token written in the stand-in alphabet; nothing if it has a
# character outside the alphabet.
function _alphabet_bytes(s::AbstractString)
    out = UInt8[]
    for c in s
        b = get(_CHAR_BYTES, c, nothing)
        b === nothing && return nothing
        push!(out, b)
    end
    return out
end

# ----------------------------------------------------------------- loading

function _field(obj, key, what)
    obj isa AbstractDict || _tokenizer_format_error("$what: expected an object")
    haskey(obj, key) || _tokenizer_format_error("$what: missing \"$key\"")
    return obj[key]
end

_type_of(obj) = obj === nothing ? nothing : get(obj, "type", nothing)

function _check_normalizer(n)
    n === nothing && return false
    kind = _type_of(n)
    kind == "NFC" && return true
    if kind == "Sequence"
        parts = _field(n, "normalizers", "normalizer")
        return any([_check_normalizer(p) for p in parts])
    end
    _tokenizer_format_error("unsupported normalizer: $kind")
end

function _check_pre_tokenizer(p)
    kind = _type_of(p)
    parts = [p]
    if kind == "Sequence"
        parts = _field(p, "pretokenizers", "pre_tokenizer")
    end
    ok = length(parts) == 2 &&
        _type_of(parts[1]) == "Split" && _type_of(parts[2]) == "ByteLevel"
    if !ok
        _tokenizer_format_error(
            "unsupported pre_tokenizer: $kind (expected Split then ByteLevel)"
        )
    end
    split, bytelevel = parts
    pattern = _field(split, "pattern", "pre_tokenizer Split")
    if !(pattern isa AbstractDict && haskey(pattern, "Regex"))
        _tokenizer_format_error("unsupported Split pattern (not a Regex)")
    end
    isolated = get(split, "behavior", nothing) == "Isolated"
    if !isolated || get(split, "invert", false)
        _tokenizer_format_error("unsupported Split behavior (not Isolated)")
    end
    prefix = get(bytelevel, "add_prefix_space", false)
    if prefix || get(bytelevel, "use_regex", false)
        _tokenizer_format_error(
            "unsupported ByteLevel pre_tokenizer (prefix space or regex)"
        )
    end
    return pattern["Regex"]
end

function _parse_added(json)
    out = AddedToken[]
    for t in get(json, "added_tokens", [])
        push!(out, AddedToken(
            Int32(_field(t, "id", "added token")),
            String(_field(t, "content", "added token")),
            get(t, "special", false),
            get(t, "normalized", false),
            get(t, "lstrip", false),
            get(t, "rstrip", false),
            get(t, "single_word", false)
        ))
    end
    return out
end

function _parse_merge(m)
    if m isa AbstractString
        parts = split(m, ' ')
        length(parts) == 2 || _tokenizer_format_error("bad merge \"$m\"")
        return String(parts[1]), String(parts[2])
    elseif m isa AbstractVector && length(m) == 2
        return String(m[1]), String(m[2])
    end
    _tokenizer_format_error("bad merge entry")
end

"""
    load_tokenizer(dir_or_file) -> Tokenizer

Read a Hugging Face `tokenizer.json` (a model directory holding one, or the
file itself). Only the byte-level BPE of Qwen3 and GPT-2 style models is
supported; anything else raises `FormatError`, naming the component.
"""
function load_tokenizer(path::AbstractString)
    file = isdir(path) ? joinpath(path, "tokenizer.json") : String(path)
    isfile(file) || throw(ArgumentError("no tokenizer.json at $path"))
    json = try
        JSON.parsefile(file)
    catch err
        err isa InterruptException && rethrow()
        _tokenizer_format_error("$file: not valid JSON")
    end

    nfc     = _check_normalizer(get(json, "normalizer", nothing))
    pattern = _check_pre_tokenizer(get(json, "pre_tokenizer", nothing))
    if _type_of(get(json, "decoder", nothing)) != "ByteLevel"
        _tokenizer_format_error("unsupported decoder (expected ByteLevel)")
    end
    post = get(json, "post_processor", nothing)
    if post !== nothing && _type_of(post) != "ByteLevel"
        _tokenizer_format_error("unsupported post_processor: $(_type_of(post))")
    end

    model = _field(json, "model", "tokenizer.json")
    if _type_of(model) != "BPE"
        _tokenizer_format_error("unsupported model type: $(_type_of(model))")
    end
    for key in ("continuing_subword_prefix", "end_of_word_suffix")
        v = get(model, key, nothing)
        if !(v === nothing || v == "")
            _tokenizer_format_error("unsupported BPE option: $key")
        end
    end
    if get(model, "byte_fallback", false)
        _tokenizer_format_error("unsupported BPE option: byte_fallback")
    end
    if get(model, "dropout", nothing) !== nothing
        _tokenizer_format_error("unsupported BPE option: dropout")
    end

    split = try
        Regex(pattern)
    catch err
        err isa InterruptException && rethrow()
        _tokenizer_format_error("pattern does not compile: $pattern")
    end

    # id -> bytes, bytes -> id, and the stand-in spelling -> id for merges
    raw_vocab = _field(model, "vocab", "model")
    alpha = Dict{String, Int32}()
    vocab = Dict{String, Int32}()
    sizehint!(alpha, length(raw_vocab))
    sizehint!(vocab, length(raw_vocab))
    top = -1
    for (k, v) in raw_vocab
        bytes = _alphabet_bytes(k)
        if bytes === nothing
            _tokenizer_format_error("vocabulary entry not in the alphabet: $k")
        end
        id = Int32(v)
        alpha[String(k)]         = id
        vocab[String(bytes)]     = id
        top                      = max(top, Int(id))
    end

    added = _parse_added(json)
    for t in added
        top = max(top, Int(t.id))
    end
    pieces  = fill("", top + 1)
    present = falses(top + 1)
    special = falses(top + 1)
    for (b, id) in vocab
        pieces[id + 1]  = b
        present[id + 1] = true
    end
    added_ids = Dict{String, Int32}()
    for t in added
        bytes = _alphabet_bytes(t.content)
        pieces[t.id + 1]  = bytes === nothing ? t.content : String(bytes)
        present[t.id + 1] = true
        special[t.id + 1] = t.special
        added_ids[t.content] = t.id
    end

    merges = Dict{UInt64, UInt64}()
    raw_merges = _field(model, "merges", "model")
    sizehint!(merges, length(raw_merges))
    for (rank, m) in enumerate(raw_merges)
        a, b = _parse_merge(m)
        ia = get(alpha, a, nothing)
        ib = get(alpha, b, nothing)
        im = get(alpha, a * b, nothing)
        if ia === nothing || ib === nothing || im === nothing
            _tokenizer_format_error("merge $rank is not in the vocabulary")
        end
        key = UInt64(ia) << 32 | UInt64(ib)
        merges[key] = UInt64(rank - 1) << 32 | UInt64(im)
    end

    byte_ids = Int32[get(vocab, String([UInt8(b)]), Int32(-1)) for b in 0:255]

    nonempty = filter(t -> !isempty(t.content), added)
    return Tokenizer(
        pieces, present, special, vocab, byte_ids, merges,
        get(model, "ignore_merges", false), nfc, split, added_ids,
        _Matcher(filter(t -> !t.normalized, nonempty)),
        _Matcher(filter(t -> t.normalized, nonempty)),
        Dict{String, Vector{Int32}}()
    )
end

# ---------------------------------------------------------------- encoding

function _heap_push!(h::Vector{UInt64}, x::UInt64)
    push!(h, x)
    i = length(h)
    while i > 1
        p = i >> 1
        h[p] <= x && break
        h[i] = h[p]
        i    = p
    end
    h[i] = x
    return h
end

function _heap_pop!(h::Vector{UInt64})
    top = h[1]
    x   = pop!(h)
    n   = length(h)
    if n > 0
        i = 1
        while true
            c = 2i
            c > n && break
            c < n && h[c + 1] < h[c] && (c += 1)
            h[c] >= x && break
            h[i] = h[c]
            i    = c
        end
        h[i] = x
    end
    return top
end

_pair_key(a, b) = UInt64(a) << 32 | UInt64(b)

# Merge the pair of lowest rank (leftmost first) until none is left.
function _merge_word!(tok::Tokenizer, ids::Vector{Int32})
    n = length(ids)
    n < 2 && return ids
    merges = tok.merges
    nxt    = collect(2:n + 1)
    prv    = collect(0:n - 1)
    heap   = UInt64[]
    for i in 1:n - 1
        v = get(merges, _pair_key(ids[i], ids[i + 1]), nothing)
        v === nothing || _heap_push!(heap, (v >> 32) << 32 | UInt64(i))
    end
    while !isempty(heap)
        top  = _heap_pop!(heap)
        pos  = Int(top & 0xffffffff)
        rank = top >> 32
        ids[pos] < 0 && continue
        j = nxt[pos]
        j > n && continue
        v = get(merges, _pair_key(ids[pos], ids[j]), nothing)
        (v === nothing || v >> 32 != rank) && continue
        ids[pos] = Int32(v & 0xffffffff)
        ids[j]   = -1
        k        = nxt[j]
        nxt[pos] = k
        k <= n && (prv[k] = pos)
        p = prv[pos]
        if p >= 1
            w = get(merges, _pair_key(ids[p], ids[pos]), nothing)
            w === nothing || _heap_push!(heap, (w >> 32) << 32 | UInt64(p))
        end
        if k <= n
            w = get(merges, _pair_key(ids[pos], ids[k]), nothing)
            w === nothing || _heap_push!(heap, (w >> 32) << 32 | UInt64(pos))
        end
    end
    return filter!(>=(0), ids)
end

function _word_ids(tok::Tokenizer, word::AbstractString)
    cached = get(tok.cache, word, nothing)
    cached === nothing || return cached
    ids = Int32[]
    if tok.ignore_merges && haskey(tok.vocab, word)
        push!(ids, tok.vocab[word])
    else
        for b in codeunits(word)
            id = tok.byte_ids[Int(b) + 1]
            id >= 0 && push!(ids, id)
        end
        _merge_word!(tok, ids)
    end
    length(tok.cache) >= _CACHE_LIMIT && empty!(tok.cache)
    tok.cache[String(word)] = ids
    return ids
end

# Byte range a:b (b the last byte of a character) as a string.
_bytes_sub(s, a, b) = SubString(s, a, prevind(s, b + 1))

# Pre-tokenise: the Split with behavior Isolated gives the matches and the
# text between them as pieces of their own.
function _encode_plain!(
            out::Vector{Int32}, tok::Tokenizer, text::AbstractString
        )
    last = 1
    for m in eachmatch(tok.split, text)
        isempty(m.match) && continue
        if m.offset > last
            gap = SubString(text, last, prevind(text, m.offset))
            append!(out, _word_ids(tok, gap))
        end
        append!(out, _word_ids(tok, m.match))
        last = m.offset + ncodeunits(m.match)
    end
    if last <= ncodeunits(text)
        append!(out, _word_ids(tok, SubString(text, last)))
    end
    return out
end

function _is_word_char(c::AbstractChar)
    (c == '_' || isletter(c) || isnumeric(c)) && return true
    (c == '\u200c' || c == '\u200d') && return true
    return Base.Unicode.category_abbrev(c) in ("Mn", "Mc", "Me", "Pc")
end

# Cut the text at the added tokens, as the `tokenizers` library does: leftmost
# match, longest among those at the same place; a match that fails the
# single_word test is dropped without looking for another there; lstrip and
# rstrip swallow the white space next to the token. Gives (first, last, k)
# byte ranges of the text between tokens (k = 0) and of the tokens (k = index).
function _cut(m::_Matcher, text::String)
    parts = Tuple{Int, Int, Int}[]
    cu    = codeunits(text)
    n     = length(cu)
    i     = 1
    done  = 0
    while i <= n
        if !m.first[Int(cu[i]) + 1]
            i += 1
            continue
        end
        best = 0
        blen = 0
        for (k, t) in enumerate(m.tokens)
            c = codeunits(t.content)
            length(c) > blen && i + length(c) - 1 <= n || continue
            if view(cu, i:i + length(c) - 1) == c
                best = k
                blen = length(c)
            end
        end
        if best == 0
            i += 1
            continue
        end
        t     = m.tokens[best]
        first = i
        last  = i + blen - 1
        i     = last + 1
        if t.single_word
            before = first > 1 && _is_word_char(text[prevind(text, first)])
            after  = last < n && _is_word_char(text[nextind(text, last)])
            (before || after) && continue
        end
        if t.rstrip
            while last < n
                s = nextind(text, last)
                c = text[s]
                isspace(c) || break
                last = s + ncodeunits(c) - 1
            end
        end
        if t.lstrip
            while first - 1 > done
                p = prevind(text, first)
                isspace(text[p]) || break
                first = p
            end
        end
        done < first - 1 && push!(parts, (done + 1, first - 1, 0))
        push!(parts, (first, last, best))
        done = last
    end
    done < n && push!(parts, (done + 1, n, 0))
    return parts
end

function _encode_text!(out, tok::Tokenizer, text::String, special::Bool)
    isempty(text) && return out
    text = tok.nfc ? Unicode.normalize(text, :NFC) : text
    if special && !isempty(tok.normalized.tokens)
        for (a, b, k) in _cut(tok.normalized, text)
            if k == 0
                _encode_plain!(out, tok, _bytes_sub(text, a, b))
            else
                push!(out, tok.normalized.tokens[k].id)
            end
        end
    else
        _encode_plain!(out, tok, text)
    end
    return out
end

"""
    encode(tok, text; special = true) -> Vector{Int32}

The 0-based ids of `text`, as the Python tokenizer gives them with
`add_special_tokens = False`. With `special = true` the added tokens that
occur in the text (`<|im_end|>`, `<think>`, ...) become their ids; with
`special = false` they are plain text.
"""
function encode(tok::Tokenizer, text::AbstractString; special::Bool = true)
    s   = String(text)
    out = Int32[]
    if special && !isempty(tok.raw.tokens)
        for (a, b, k) in _cut(tok.raw, s)
            if k == 0
                _encode_text!(out, tok, String(_bytes_sub(s, a, b)), special)
            else
                push!(out, tok.raw.tokens[k].id)
            end
        end
    else
        _encode_text!(out, tok, s, special)
    end
    return out
end

# ---------------------------------------------------------------- decoding

# Length of the sequence a lead byte starts and the allowed range of its
# second byte, as in the Unicode standard's table of well-formed UTF-8;
# 0 for a byte that cannot start a sequence.
function _utf8_lead(b::UInt8)
    b < 0xc2 && return (0, 0x00, 0x00)
    b < 0xe0 && return (2, 0x80, 0xbf)
    b == 0xe0 && return (3, 0xa0, 0xbf)
    b == 0xed && return (3, 0x80, 0x9f)
    b < 0xf0 && return (3, 0x80, 0xbf)
    b == 0xf0 && return (4, 0x90, 0xbf)
    b < 0xf4 && return (4, 0x80, 0xbf)
    b == 0xf4 && return (4, 0x80, 0x8f)
    return (0, 0x00, 0x00)
end

# Python's `bytes.decode("utf-8", "replace")` and Rust's from_utf8_lossy:
# one U+FFFD for each maximal invalid prefix of a sequence.
function _utf8_lossy(bytes::AbstractVector{UInt8})
    isvalid(String, bytes) && return String(bytes[:])
    out = IOBuffer()
    n   = length(bytes)
    i   = 1
    while i <= n
        b = bytes[i]
        if b < 0x80
            write(out, b)
            i += 1
            continue
        end
        len, lo, hi = _utf8_lead(b)
        if len == 0
            write(out, "\uFFFD")
            i += 1
            continue
        end
        j = i + 1
        while j < i + len && j <= n
            c = bytes[j]
            low, high = j == i + 1 ? (lo, hi) : (0x80, 0xbf)
            low <= c <= high || break
            j += 1
        end
        if j == i + len
            write(out, view(bytes, i:j - 1))
        else
            write(out, "\uFFFD")
        end
        i = j
    end
    return String(take!(out))
end

function _append_token!(buf::Vector{UInt8}, tok::Tokenizer, id, skip_special)
    (0 <= id < length(tok.pieces) && tok.present[id + 1]) || return buf
    skip_special && tok.special[id + 1] && return buf
    append!(buf, codeunits(tok.pieces[id + 1]))
    return buf
end

"""
    decode(tok, ids; skip_special = false) -> String

The text of the 0-based `ids`: the bytes of the tokens joined, with invalid
UTF-8 replaced by U+FFFD. Ids the tokenizer does not know are left out, as
Python does. `skip_special = true` also leaves out the special added tokens.
"""
function decode(tok::Tokenizer, ids; skip_special::Bool = false)
    buf = UInt8[]
    for id in ids
        _append_token!(buf, tok, Int(id), skip_special)
    end
    return _utf8_lossy(buf)
end

"""
    token_id(tok, piece) -> Union{Int32, Nothing}

The id of an added token with this content, else of the vocabulary entry
whose bytes are the UTF-8 bytes of `piece` (`" the"`, not `"Ġthe"`), else
`nothing`.
"""
function token_id(tok::Tokenizer, piece::AbstractString)
    id = get(tok.added, piece, nothing)
    id === nothing || return id
    return get(tok.vocab, String(piece), nothing)
end

"""
    token_bytes(tok, id) -> Vector{UInt8}

The bytes the token stands for. Raises `ArgumentError` for an unknown id.
"""
function token_bytes(tok::Tokenizer, id::Integer)
    if !(0 <= id < length(tok.pieces) && tok.present[id + 1])
        throw(ArgumentError("unknown token id $id"))
    end
    return Vector{UInt8}(codeunits(tok.pieces[id + 1]))
end

"""
    is_special(tok, id) -> Bool

Whether `id` is an added token marked `special` in `tokenizer.json`.
"""
function is_special(tok::Tokenizer, id::Integer)
    return 0 <= id < length(tok.special) && tok.special[id + 1]
end

"""
    vocab_size(tok) -> Int

The number of ids that exist, added tokens included.
"""
vocab_size(tok::Tokenizer) = count(tok.present)

# --------------------------------------------------------------- streaming

"""
    Detokenizer(tok; skip_special = false)

Turns a stream of ids into text. `push!(d, id)` returns the text that became
complete with this token and holds back the bytes of an unfinished UTF-8
sequence; `flush!(d)` returns what is held. Everything returned, joined,
equals `decode` of all the ids.
"""
mutable struct Detokenizer
    tok::Tokenizer
    skip_special::Bool
    pending::Vector{UInt8}
end

Detokenizer(tok::Tokenizer; skip_special::Bool = false) =
    Detokenizer(tok, skip_special, UInt8[])

# How many bytes at the end are the start of a well-formed sequence that is
# not finished yet (0 to 3).
function _incomplete_tail(buf::Vector{UInt8})
    n = length(buf)
    p = n
    while p >= 1 && p > n - 3 && 0x80 <= buf[p] <= 0xbf
        p -= 1
    end
    p >= 1 || return 0
    len, lo, hi = _utf8_lead(buf[p])
    have = n - p + 1
    (len == 0 || have >= len) && return 0
    for j in p + 1:n
        low, high = j == p + 1 ? (lo, hi) : (0x80, 0xbf)
        low <= buf[j] <= high || return 0
    end
    return have
end

function Base.push!(d::Detokenizer, id::Integer)
    _append_token!(d.pending, d.tok, Int(id), d.skip_special)
    keep = _incomplete_tail(d.pending)
    keep == length(d.pending) && return ""
    text = _utf8_lossy(view(d.pending, 1:length(d.pending) - keep))
    deleteat!(d.pending, 1:length(d.pending) - keep)
    return text
end

"""
    flush!(d::Detokenizer) -> String

The text still held back by `d`; an unfinished sequence becomes U+FFFD.
"""
function flush!(d::Detokenizer)
    text = _utf8_lossy(d.pending)
    empty!(d.pending)
    return text
end
