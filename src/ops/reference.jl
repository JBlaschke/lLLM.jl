# the operations of a decoder on Array{Float32}.
# The contract is docs/architecture.md, section 11.

export linear, rmsnorm, swiglu, embed
export RopeTable, rope_table, rope!, attention

"""
    linear(Wt, x)

`Wt' * x` for a weight `Wt` stored as `(in, out)`; `x` is `(in,)` or
`(in, T)`.
"""
linear(Wt, x) = Wt' * x

"""
    rmsnorm(x, w, eps)

Scale `x` by `w ./ sqrt(mean(x .^ 2) + eps)`, the mean over the first
dimension, so that each column (or each head of each column) is
normalised alone. `w` has the length of the first dimension.
"""
function rmsnorm(x, w, eps)
    ms = sum(abs2, x; dims = 1) ./ size(x, 1)
    return x .* w ./ sqrt.(ms .+ eps)
end

"""
    swiglu(gate, up)

`silu.(gate) .* up`, with `silu(x) = x / (1 + exp(-x))`.
"""
swiglu(gate, up) = @. gate / (1 + exp(-gate)) * up

# `a + b` and the write of new keys or values into a cache array at 0-based
# position `p0`; the Metal extension adds methods that launch one kernel.
_add(a, b) = a + b

function _store!(dst, src, p0)
    return copyto!(view(dst, :, :, p0 + 1:p0 + size(src, 3)), src)
end

"""
    embed(E, tokens)

The columns of the embedding `E` (`(hidden, vocab)`) of the 0-based
`tokens`, as a `(hidden, T)` matrix.
"""
embed(E, tokens) = E[:, Int.(tokens) .+ 1]

"""
    RopeTable(cos, sin)

Cosines and sines of the rotary angles, `(head_dim ÷ 2, positions)`;
column `p + 1` is position `p`.
"""
struct RopeTable{A}
    cos::A
    sin::A
end

"""
    rope_table(head_dim, theta, positions) -> RopeTable

The table for positions `0:positions - 1`, with
`angle(i, p) = p / theta ^ ((i - 1) / h)`, `h = head_dim ÷ 2`. The angles
are computed in `Float64` and rounded once.
"""
function rope_table(head_dim::Integer, theta::Real, positions::Integer)
    iseven(head_dim) || throw(ArgumentError("head_dim must be even"))
    h      = head_dim ÷ 2
    inv    = [1 / Float64(theta)^((i - 1) / h) for i in 1:h]
    angles = inv .* (0:positions - 1)'
    return RopeTable(Float32.(cos.(angles)), Float32.(sin.(angles)))
end

"""
    rope!(x, table, p0)

Rotate `x` (`(head_dim, heads, T)`) in place, column `t` by the angles of
position `p0 + t - 1`. Component `i` pairs with `i + head_dim ÷ 2`.
"""
function rope!(x::Array{Float32, 3}, table::RopeTable, p0::Integer)
    h = size(x, 1) ÷ 2
    T = size(x, 3)
    2h == size(x, 1) || throw(ArgumentError("head_dim must be even"))
    size(table.cos, 1) == h || throw(ArgumentError(
        "table is for another head_dim"
    ))
    0 <= p0 && p0 + T <= size(table.cos, 2) || throw(ArgumentError(
        "positions $p0 to $(p0 + T - 1) are outside the rope table"
    ))
    for t in 1:T, j in axes(x, 2), i in 1:h
        c = table.cos[i, p0 + t]
        s = table.sin[i, p0 + t]
        a = x[i, j, t]
        b = x[i + h, j, t]
        x[i, j, t]     = a * c - b * s
        x[i + h, j, t] = b * c + a * s
    end
    return x
end

"""
    attention(q, k, v, n) -> (head_dim, heads, T)

Causal attention of the `T` queries `q` over the first `n` positions of
`k` and `v` (`(head_dim, kv_heads, capacity)`). Query `t` is at position
`n - T + t` and sees the keys up to it. Query head `j` (0-based) uses key
head `j ÷ (heads ÷ kv_heads)`.
"""
function attention(
            q::Array{Float32, 3}, k::Array{Float32, 3}, v::Array{Float32, 3},
            n::Integer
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
    group = heads ÷ kvh
    scale = 1f0 / sqrt(Float32(hd))
    out   = similar(q)
    S     = Matrix{Float32}(undef, n, T)
    for j in 1:heads
        g = (j - 1) ÷ group + 1
        K = view(k, :, g, 1:n)
        V = view(v, :, g, 1:n)
        mul!(S, K', view(q, :, j, :), scale, 0f0)
        for t in 1:T
            visible = n - T + t
            col     = view(S, :, t)
            m       = maximum(view(col, 1:visible))
            col   .= exp.(col .- m)
            col[visible + 1:n] .= 0
            col   ./= sum(col)
        end
        mul!(view(out, :, j, :), V, S)
    end
    return out
end
