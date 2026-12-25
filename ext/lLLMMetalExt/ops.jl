# The operations of docs/architecture.md, section 11, for MtlArray.

const BF16 = Core.BFloat16
const W16  = Union{BF16, Float16}

_format(::Type{BF16})    = Val(:bf16)
_format(::Type{Float16}) = Val(:f16)

# Activations and the cache are private to the GPU: with
# `Metal.allowscalar(false)` a stray scalar index is an error, and the CPU
# never reads memory that a running kernel writes.
const Act{N} = MtlArray{Float32, N, Metal.PrivateStorage}

alloc(dims::Integer...)   = Act{length(dims)}(undef, dims...)
alloc(dims::Tuple)        = Act{length(dims)}(undef, dims)

# `@metal` looks the compiled kernel up on every call, which costs more than
# the kernel runs; the compiled objects are kept instead.
const KERNELS = Dict{Any, Any}()

function launch(f, args...; threads, groups)
    kernel = get!(KERNELS, (f, typeof(args))) do
        @metal launch = false f(args...)
    end
    kernel(args...; threads, groups)
    return nothing
end

# a 32-bit-word view of 16-bit weights, (in / 2, out)
words(W::MtlMatrix{<:W16}) = reinterpret(UInt32, W)

function gemv!(y, Wt, x)
    out = size(Wt, 2)
    launch(
        gemv_kernel!, y, words(Wt), x, _format(eltype(Wt)), Val(4);
        threads = 128, groups = cld(out, 4)
    )
    return y
end

function lLLM.linear(Wt::MtlMatrix{<:W16}, x::MtlVector{Float32})
    size(Wt, 1) == length(x) || throw(DimensionMismatch(
        "linear: weight has $(size(Wt, 1)) inputs, x has $(length(x))"
    ))
    return gemv!(alloc(size(Wt, 2)), Wt, x)
end

function lLLM.linear(Wt::MtlMatrix{<:W16}, x::MtlMatrix{Float32})
    size(Wt, 1) == size(x, 1) || throw(DimensionMismatch(
        "linear: weight has $(size(Wt, 1)) inputs, x has $(size(x, 1))"
    ))
    T = size(x, 2)
    y = alloc(size(Wt, 2), T)
    if T == 1
        yv = reshape(y, :)
        xv = reshape(x, :)
        gemv!(yv, Wt, xv)
        Metal.unsafe_free!(yv)
        Metal.unsafe_free!(xv)
    else
        mul!(y, Wt', x)
    end
    return y
end

function lLLM.rmsnorm(x::MtlArray{Float32}, w::MtlVector{Float32}, eps)
    rows = size(x, 1)
    rows == length(w) || throw(DimensionMismatch(
        "rmsnorm: x has $rows rows, w has $(length(w))"
    ))
    out = similar(x)
    S   = rows <= 256 ? 1 : 4
    x2  = reshape(x, rows, :)
    o2  = reshape(out, rows, :)
    launch(
        rmsnorm_kernel!, o2, x2, w, Float32(eps), Val(S);
        threads = 32S, groups = size(x2, 2)
    )
    # a reshape holds its own reference to the buffer
    x2 === x || Metal.unsafe_free!(x2)
    o2 === out || Metal.unsafe_free!(o2)
    return out
end

function lLLM.embed(E::MtlMatrix{<:W16}, tokens::AbstractVector{<:Integer})
    out = alloc(size(E, 1), length(tokens))
    ids = MtlVector{Int32}(Int32.(tokens))
    launch(
        embed_kernel!, out, reinterpret(UInt16, E), ids, _format(eltype(E));
        threads = 256, groups = cld(length(out), 256)
    )
    Metal.unsafe_free!(ids)
    return out
end

function lLLM.rope!(
            x::MtlArray{Float32, 3}, table::RopeTable{<:MtlMatrix{Float32}},
            p0::Integer
        )
    h = size(x, 1) ÷ 2
    T = size(x, 3)
    2h == size(x, 1) || throw(ArgumentError("head_dim must be even"))
    size(table.cos, 1) == h || throw(ArgumentError(
        "table is for another head_dim"
    ))
    0 <= p0 && p0 + T <= size(table.cos, 2) || throw(ArgumentError(
        "positions $p0 to $(p0 + T - 1) are outside the rope table"
    ))
    n = h * size(x, 2) * T
    launch(
        rope_kernel!, x, table.cos, table.sin, Int32(p0);
        threads = 256, groups = cld(n, 256)
    )
    return x
end

# A decode step has one query per head: from 1024 keys on, cut the keys into
# pieces of at least 256, so that about 160 threadgroups run. Below that the
# merge costs more (a launch) than it gains.
split_pieces(n, kvh) = n < 1024 ? 1 : clamp(160 ÷ kvh, 1, n ÷ 256)

function lLLM.attention(
            q::MtlArray{Float32, 3}, k::MtlArray{Float32, 3},
            v::MtlArray{Float32, 3}, n::Integer
        )
    hd, heads, T = size(q)
    kvh          = size(k, 2)
    heads % kvh == 0 || throw(ArgumentError(
        "heads must be a multiple of kv_heads"
    ))
    size(k) == size(v) && size(k, 1) == hd || throw(ArgumentError(
        "q, k and v do not fit together"
    ))
    T <= n <= size(k, 3) || throw(ArgumentError(
        "n = $n must be in $T:$(size(k, 3))"
    ))
    out = similar(q)
    scale = 1f0 / sqrt(Float32(hd))
    pieces = T == 1 && 16 % (heads ÷ kvh) == 0 ? split_pieces(n, kvh) : 1
    if pieces > 1
        ws = alloc(hd + 2, heads, pieces)
        launch(
            attention_split_kernel!,
            ws, q, k, v, Int32(n), scale,
            Val(heads ÷ kvh), Val(16), Val(cld(hd, 32)), Val(hd);
            threads = 512, groups = (kvh, pieces)
        )
        launch(
            attention_merge_kernel!, out, ws;
            threads = 32cld(hd, 32), groups = heads
        )
        Metal.unsafe_free!(ws)
    elseif T == 1 || hd > 128
        S = T == 1 ? 16 : 4
        launch(
            attention_kernel!,
            out, q, k, v, Int32(n), Int32(heads ÷ kvh), scale,
            Val(S), Val(cld(hd, 32)), Val(hd);
            threads = 32S, groups = (heads, T)
        )
    else
        done = 0
        if T >= 8 && hd % 8 == 0 && hd <= 128
            done = 8 * (T ÷ 8)
            q2   = reshape(q, hd * heads, T)
            o2   = reshape(out, hd * heads, T)
            k2   = reshape(k, hd * kvh, :)
            v2   = reshape(v, hd * kvh, :)
            launch(
                attention_mma_kernel!,
                o2, q2, k2, v2, Int32(n), Int32(heads ÷ kvh), scale,
                Val(hd ÷ 8);
                threads = 128, groups = (heads, cld(done ÷ 8, 4))
            )
            foreach(Metal.unsafe_free!, (q2, o2, k2, v2))
        end
        if done < T
            launch(
                attention_block_kernel!,
                out, q, k, v, Int32(n), Int32(heads ÷ kvh), scale,
                Int32(done), Val(cld(hd, 32)), Val(hd);
                threads = 128, groups = (heads, cld(T - done, 4))
            )
        end
    end
    return out
end

function lLLM.swiglu(gate::MtlArray{Float32}, up::MtlArray{Float32})
    size(gate) == size(up) || throw(DimensionMismatch("swiglu: sizes differ"))
    out = similar(gate)
    launch(
        swiglu_kernel!, out, gate, up;
        threads = 256, groups = cld(length(out), 256)
    )
    return out
end

function lLLM._add(a::MtlArray{Float32}, b::MtlArray{Float32})
    size(a) == size(b) || throw(DimensionMismatch("add: sizes differ"))
    out = similar(a)
    launch(
        add_kernel!, out, a, b;
        threads = 256, groups = cld(length(out), 256)
    )
    return out
end

function lLLM._store!(
            dst::MtlArray{Float32, 3}, src::MtlArray{Float32, 3}, p0
        )
    size(dst, 1) == size(src, 1) && size(dst, 2) == size(src, 2) ||
        throw(DimensionMismatch("store: shapes differ"))
    p0 + size(src, 3) <= size(dst, 3) || throw(BoundsError(dst))
    launch(
        store_kernel!, dst, src, Int32(p0);
        threads = 256, groups = cld(length(src), 256)
    )
    return dst
end
