# 4, 5, 6 and 8-bit weights, quantized by lLLM.
# The contract is docs/architecture.md, section 20.

export QuantizedMatrix, quantize_model

const QUANT_FORMAT  = "lllm-quant"
const QUANT_VERSION = 1

# The width of `quantize_model` and `lllm quantize` when none is given.
const DEFAULT_BITS  = 5
const QUANT_WIDTHS  = (4, 5, 6, 8)

"""
    QuantizedMatrix(codes, params, in, bits, group)

A weight matrix stored `(in, out)` as codes of `bits` (4, 5, 6 or 8) bits
in groups of `group` consecutive inputs for each output, `w = scale * code +
offset`. `codes` is `(in * bits ÷ 32, out)` of `UInt32`: the codes of one
output are a stream of bits, code `k` (0-based) at stream bits `bits * k` to
`bits * k + bits - 1`, the first bit of the stream the lowest of the first
word; a code that crosses a word continues in the lowest bits of the next.
`params` is `(in ÷ group, out)` of `UInt32`, the scale (`Float16`) in the
low and the offset in the high 16 bits. The arrays are on the host
(`Matrix{UInt32}`) or on the GPU. `size` is `(in, out)`.
"""
struct QuantizedMatrix{C, P}
    codes::C
    params::P
    in::Int
    bits::Int
    group::Int
end

Base.size(q::QuantizedMatrix) = (q.in, size(q.codes, 2))
Base.size(q::QuantizedMatrix, d::Integer) =
    d == 1 ? q.in : d == 2 ? size(q.codes, 2) : 1

function Base.show(io::IO, q::QuantizedMatrix)
    print(
        io, "QuantizedMatrix(", q.in, " x ", size(q, 2), ", ", q.bits,
        " bits, group ", q.group, ")"
    )
end

@inline function _scale_offset(p::UInt32)
    return (
        Float32(reinterpret(Float16, UInt16(p & 0xffff))),
        Float32(reinterpret(Float16, UInt16(p >> 16)))
    )
end

@inline function _pack_params(scale::Float16, offset::Float16)
    return UInt32(reinterpret(UInt16, scale)) |
        (UInt32(reinterpret(UInt16, offset)) << 16)
end

# The columns `cols` of the matrix as `Float32`.
function dequantize(q::QuantizedMatrix, cols = 1:size(q, 2))
    out  = Matrix{Float32}(undef, q.in, length(cols))
    bits = q.bits
    mask = UInt32(1 << bits - 1)
    Threads.@threads for c in eachindex(cols)
        j = cols[c]
        for i in 0:q.in - 1
            p    = bits * i
            w    = p >> 5 + 1
            sh   = p & 31
            code = q.codes[w, j] >> sh
            if sh + bits > 32
                code |= q.codes[w + 1, j] << (32 - sh)
            end
            s, o = _scale_offset(q.params[i ÷ q.group + 1, j])
            out[i + 1, c] = s * Float32(code & mask) + o
        end
    end
    return out
end

# The products of several matrices with the same x; the Metal extension
# shares what they can between them.
linears(x, Ws...) = map(W -> linear(W, x), Ws)

linear(Q::QuantizedMatrix, x) = dequantize(Q)' * x
embed(Q::QuantizedMatrix, tokens) = dequantize(Q, Int.(tokens) .+ 1)
_cache_array(::QuantizedMatrix{<:Array}, dims...) = Array{Float32}(undef, dims...)

# --- quantizing a matrix ----------------------------------------------------

# The narrower ranges tried by `range = :search`, as fractions of the
# half-width of the group's range, around its middle.
const _SHRINK = (0.95f0, 0.9f0, 0.85f0, 0.8f0, 0.75f0, 0.7f0)

# Codes of `w` for the range `lo` to `hi`, written to `c` (0-based, `UInt8`);
# the squared error is computed with the Float16 scale and offset.
function _encode!(c, w, lo, hi, levels)
    s16 = Float16((hi - lo) / levels)
    o16 = Float16(lo)
    (isfinite(s16) && isfinite(o16)) || throw(ArgumentError(
        "a range of weights does not fit in Float16 (from $lo to $hi)"
    ))
    s   = Float32(s16)
    o   = Float32(o16)
    inv = s == 0 ? 0f0 : 1f0 / s
    top = Float32(levels)
    err = 0f0
    for i in eachindex(w)
        k      = clamp(round((w[i] - o) * inv), 0f0, top)
        c[i]   = UInt8(k)
        d      = w[i] - (s * k + o)
        err   += d * d
    end
    return s16, o16, err
end

# The least-squares scale and offset for given codes, and their error.
function _refit(c, w)
    n  = length(w)
    sc = 0.0
    sw = 0.0
    scc = 0.0
    scw = 0.0
    for i in eachindex(w)
        k    = Float64(c[i])
        x    = Float64(w[i])
        sc  += k
        sw  += x
        scc += k * k
        scw += k * x
    end
    det = n * scc - sc * sc
    det > 0 || return nothing
    s   = (n * scw - sc * sw) / det
    o   = (sw - s * sc) / n
    s16 = Float16(s)
    o16 = Float16(o)
    (isfinite(s16) && isfinite(o16)) || return nothing
    sf  = Float32(s16)
    of  = Float32(o16)
    err = 0f0
    for i in eachindex(w)
        d    = w[i] - (sf * Float32(c[i]) + of)
        err += d * d
    end
    return s16, o16, err
end

# Codes of one group into `c`; returns the packed scale and offset. With
# `search` the range that gives the least squared error of the ones tried
# wins, the minimum to maximum range being one of them.
function _group!(c, c2, w, levels, search)
    lo, hi = extrema(w)
    (isfinite(lo) && isfinite(hi)) || throw(ArgumentError(
        "a weight is not finite"
    ))
    s, o, err = _encode!(c, w, lo, hi, levels)
    if search && hi > lo && err > 0
        mid  = (lo + hi) / 2
        half = (hi - lo) / 2
        for f in _SHRINK
            s2, o2, e2 = _encode!(c2, w, mid - f * half, mid + f * half, levels)
            if e2 < err
                copyto!(c, c2)
                s, o, err = s2, o2, e2
            end
        end
        fit = _refit(c, w)
        if fit !== nothing && fit[3] < err
            s, o, err = fit
        end
    end
    return _pack_params(s, o)
end

# The codes `c` of one group as a stream of bits in the words `out`.
function _pack!(out, c, bits)
    fill!(out, UInt32(0))
    for t in 0:length(c) - 1
        p  = bits * t
        w  = p >> 5 + 1
        sh = p & 31
        v  = UInt32(c[t + 1])
        out[w] |= v << sh
        if sh + bits > 32
            out[w + 1] |= v >> (32 - sh)
        end
    end
    return out
end

function _cause(e)
    while true
        if e isa TaskFailedException
            e = e.task.result
        elseif e isa CompositeException
            e = first(e.exceptions)
        else
            return e
        end
    end
end

function _check_scheme(bits, group)
    bits in QUANT_WIDTHS || throw(ArgumentError(
        "bits must be 4, 5, 6 or 8, got $bits"
    ))
    group > 0 && group * bits % 32 == 0 || throw(ArgumentError(
        "group must be a positive multiple of $(32 ÷ gcd(bits, 32)) " *
        "for $bits bits (the codes of a group fill whole words), got $group"
    ))
    return nothing
end

"""
    quantize_matrix(W; bits = DEFAULT_BITS, group = 64, range = :search) -> QuantizedMatrix

Quantize a `Float32` matrix stored `(in, out)`. `in` must be a multiple of
`group`, and `group * bits` of 32, else `ArgumentError`. `range = :minmax` takes
the smallest and the largest weight of a group as the ends of its range;
`:search` also tries narrower ranges and refits the scale and offset, and
keeps what gives the least squared error of the group.
"""
function quantize_matrix(
            W::AbstractMatrix{Float32};
            bits::Integer = DEFAULT_BITS, group::Integer = 64,
            range::Symbol = :search
        )
    _check_scheme(bits, group)
    range in (:search, :minmax) || throw(ArgumentError(
        "range must be :search or :minmax, got :$range"
    ))
    nin, nout = size(W)
    nin % group == 0 || throw(ArgumentError(
        "$nin inputs are not a multiple of the group size $group"
    ))
    ng     = nin ÷ group
    gw     = group * bits ÷ 32
    levels = (1 << bits) - 1
    codes  = Matrix{UInt32}(undef, nin * bits ÷ 32, nout)
    params = Matrix{UInt32}(undef, ng, nout)
    search = range == :search
    try
        Threads.@threads for j in 1:nout
            c  = Vector{UInt8}(undef, group)
            c2 = Vector{UInt8}(undef, group)
            for k in 1:ng
                w = view(W, (k - 1) * group + 1:k * group, j)
                params[k, j] = _group!(c, c2, w, levels, search)
                _pack!(view(codes, (k - 1) * gw + 1:k * gw, j), c, bits)
            end
        end
    catch e
        # a failure in a thread arrives wrapped; the caller wants the cause
        e isa Union{TaskFailedException, CompositeException} &&
            throw(_cause(e))
        rethrow()
    end
    return QuantizedMatrix(codes, params, nin, Int(bits), Int(group))
end

# --- reading ----------------------------------------------------------------

function _quant_info(w::WeightFiles)
    for st in w.files
        get(st.metadata, "format", "") == QUANT_FORMAT || continue
        bad(msg) = throw(FormatError("$(st.path): $msg"))
        version = tryparse(Int, get(st.metadata, "version", ""))
        version === nothing && bad("the quantization version is not a number")
        version > QUANT_VERSION && bad(
            "quantization format version $version is newer than this " *
            "lLLM reads ($QUANT_VERSION)"
        )
        group = tryparse(Int, get(st.metadata, "group", ""))
        (group === nothing || group <= 0) &&
            bad("the group size is missing or not positive")
        return (version = version, group = group)
    end
    return nothing
end

_is_quantized(w::WeightFiles) = _quant_info(w) !== nothing

# The raw arrays of a quantized weight, or `nothing` when `name` is not
# quantized in `w`. `dims` is `(in, out)`. `params` is `(2, groups, out)` of
# `Float16`: scale, then offset.
function _qtensors(w::WeightFiles, name, dims)
    c = name * ".codes"
    p = name * ".params"
    hascodes  = haskey(w, c)
    hasparams = haskey(w, p)
    hascodes || hasparams || return nothing
    hascodes && hasparams || throw(FormatError(
        "tensor $(hascodes ? p : c) is missing"
    ))
    info = _quant_info(w)
    info === nothing && throw(FormatError(
        "tensor $c is there, but the file says nothing of quantization"
    ))
    nin, nout = dims
    nin % info.group == 0 || throw(FormatError(
        "tensor $name has $nin inputs, not a multiple of the group size " *
        string(info.group)
    ))
    ng    = nin ÷ info.group
    ci    = w[c]
    pi    = w[p]
    words = length(ci.shape) == 2 ? ci.shape[2] : 0
    bits  = words == 0 ? 0 : 32 * words ÷ nin
    if ci.dtype != :U32 || pi.dtype != :F16 || bits ∉ QUANT_WIDTHS ||
            info.group * bits % 32 != 0 || 32 * words != bits * nin ||
            ci.shape != [nout, words] || pi.shape != [nout, ng, 2]
        throw(FormatError(
            "tensors $c and $p do not describe a $nin x $nout matrix " *
            "quantized in groups of $(info.group)"
        ))
    end
    return (
        codes = raw_tensor(w, c), params = raw_tensor(w, p),
        in = nin, bits = bits, group = info.group
    )
end

function QuantizedMatrix(t::NamedTuple)
    ng     = t.in ÷ t.group
    params = reshape(reinterpret(UInt32, t.params), ng, size(t.codes, 2))
    return QuantizedMatrix(t.codes, params, t.in, t.bits, t.group)
end

# --- the file ---------------------------------------------------------------

# a quantized tensor of the source: 2-D and floating point
const _FLOAT_TYPES = (:F64, :F32, :F16, :BF16)

function _plan(w::WeightFiles, names, group, bitsfor)
    plan = NamedTuple[]
    for name in names
        info = w[name]
        if info.dtype ∉ _FLOAT_TYPES || length(info.shape) > 2
            throw(ArgumentError(
                "tensor $name is $(info.dtype) of shape $(info.shape): " *
                "only float vectors and matrices can be written"
            ))
        end
        if length(info.shape) == 1
            push!(plan, (name = name, bits = 0, dims = Tuple(info.shape)))
            continue
        end
        nout, nin = info.shape
        nin % group == 0 || throw(ArgumentError(
            "tensor $name has $nin inputs, not a multiple of the group " *
            "size $group; choose another group size"
        ))
        bits = bitsfor(name)
        _check_scheme(bits, group)
        push!(plan, (name = name, bits = bits, dims = (nin, nout)))
    end
    return plan
end

function _specs(plan, group)
    specs = Tuple[]
    for t in plan
        if t.bits == 0
            push!(specs, (t.name, "F32", t.dims, 4 * prod(t.dims)))
            continue
        end
        nin, nout = t.dims
        words = nin * t.bits ÷ 32
        ng    = nin ÷ group
        push!(specs, (t.name * ".codes", "U32", (words, nout), 4 * words * nout))
        push!(specs, (t.name * ".params", "F16", (2, ng, nout), 4 * ng * nout))
    end
    return specs
end

# Write the quantized model to `path`, one tensor at a time.
function _write_quantized(
            path, w::WeightFiles, plan, group, metadata, range, progress
        )
    header = _header_bytes(metadata, _specs(plan, group))
    total  = sum(t -> prod(t.dims), plan)
    done   = 0
    open(path, "w") do io
        write(io, htol(UInt64(length(header))))
        write(io, header)
        for t in plan
            x = tensor(w, t.name, Float32)
            if t.bits == 0
                write(io, x)
            else
                q = quantize_matrix(x; bits = t.bits, group, range)
                write(io, q.codes)
                write(io, q.params)
            end
            done += prod(t.dims)
            progress === nothing || progress(t.name, done, total)
        end
    end
    return path
end

# The class of a weight, for `quantize_model`'s `classes` keyword.
function _class(name)
    name in ("model.embed_tokens.weight", "lm_head.weight") && return :embed
    occursin(".self_attn.", name) && return :attention
    occursin(".mlp.", name) && return :mlp
    return :other
end

const _SUPPORT_FILES = (
    "config.json", "generation_config.json", "tokenizer.json",
    "tokenizer_config.json"
)

"""
    quantize_model(source; bits = 5, group = 64, dest = nothing,
        cache = hf_cache_dir(), progress = nothing, range = :search,
        classes = (;)) -> String

Quantize the model `source` (what `model_dir` accepts) to `bits` (4, 5, 6 or 8)
and return the directory of the result, a model directory like any other.
Every two-dimensional weight, the embedding and an untied head included,
becomes codes in groups of `group` inputs with a `Float16` scale and
offset; the norm weights stay. The weights are read tensor by tensor from
the mapped files and written to `model.safetensors`, so the model need not
fit in memory.

Without `dest` the result is the model `<source>-q<bits>` in `cache`,
with the snapshot name of the source (`source` is looked up in `cache`, then
in `hf_cache_dir()`); a `source` that is a directory needs `dest`. A model
that is already quantized raises `ArgumentError`, and so does an input
count that is not a multiple of `group`. `progress(tensor, done, total)` is
called after each tensor with counts of weights. `range` is `:search` or
`:minmax` (see `quantize_matrix`).

`classes` gives other widths to some weights: a named tuple with the keys
`embed` (the embedding and an untied head), `attention` (q, k, v, o) and
`mlp` (gate, up, down), for example `(embed = 8,)` for 4 bits everywhere
but the embedding. The file records the width of each tensor, so the
result loads like any other.
"""
function quantize_model(
            source::AbstractString;
            bits::Integer = DEFAULT_BITS, group::Integer = 64, dest = nothing,
            cache::AbstractString = hf_cache_dir(), progress = nothing,
            range::Symbol = :search, classes::NamedTuple = (;)
        )
    _check_scheme(bits, group)
    for k in keys(classes)
        k in (:embed, :attention, :mlp) || throw(ArgumentError(
            "classes has the keys embed, attention and mlp, not $k"
        ))
        _check_scheme(classes[k], group)
    end
    range in (:search, :minmax) || throw(ArgumentError(
        "range must be :search or :minmax, got :$range"
    ))
    refs = nothing
    if isdir(source)
        dest === nothing && throw(ArgumentError(
            "$source is a directory: say where the result goes (dest)"
        ))
        dir   = String(source)
        label = abspath(dir)
        out   = String(dest)
    else
        dir = model_dir(source; cache)
        if dir === nothing && cache != hf_cache_dir()
            dir = model_dir(source)
        end
        dir === nothing && throw(ArgumentError("no model $source"))
        commit = basename(dir)
        label  = "$source@$commit"
        if dest === nothing
            repo = _repo_dir(source * "-q$bits", cache)
            out  = joinpath(repo, "snapshots", commit)
            refs = (joinpath(repo, "refs", "main"), commit)
        else
            out = String(dest)
        end
    end
    isfile(joinpath(dir, "config.json")) || throw(ArgumentError(
        "$dir has no config.json"
    ))
    cfg = load_config(dir)
    w   = open_weights(dir)
    _is_quantized(w) && throw(ArgumentError("$source is already quantized"))
    names = sort!(collect(keys(w)))
    cfg.tie_embeddings && filter!(!=("lm_head.weight"), names)
    plan = _plan(w, names, group, n -> get(classes, _class(n), bits))

    mkpath(out)
    metadata = Dict(
        "format"  => QUANT_FORMAT,
        "version" => string(QUANT_VERSION),
        "bits"    => string(bits),
        "group"   => string(group),
        "range"   => string(range),
        "source"  => label,
    )
    isempty(classes) || (metadata["classes"] = join(
        ["$k=$(classes[k])" for k in keys(classes)], ","
    ))
    part = joinpath(out, "model.safetensors.incomplete")
    _write_quantized(part, w, plan, group, metadata, range, progress)
    for f in _SUPPORT_FILES
        isfile(joinpath(dir, f)) &&
            cp(joinpath(dir, f), joinpath(out, f); force = true)
    end
    mv(part, joinpath(out, "model.safetensors"); force = true)
    if refs !== nothing
        mkpath(dirname(refs[1]))
        write(refs[1], refs[2])
    end
    return out
end
