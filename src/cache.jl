# KVCache.
# The contract is docs/architecture.md, section 12. The constructor
# `KVCache(model; capacity)` is in model.jl, which defines `Model`.

export KVCache, capacity, reserve!, truncate!, release!

"""
    KVCache

The keys and values of the positions run so far, per layer
`(head_dim, kv_heads, capacity)`; `len` positions are filled.
`max_positions` is the limit that `reserve!` enforces.
"""
mutable struct KVCache{A}
    k::Vector{A}
    v::Vector{A}
    len::Int
    max_positions::Int
end

Base.length(c::KVCache) = c.len

"The number of positions the cache has room for."
capacity(c::KVCache) = size(c.k[1], 3)

"""
    reserve!(c, n)

Make room for `n` positions, keeping the contents. The capacity grows
geometrically, up to `max_positions`; a larger `n` raises `ArgumentError`.
"""
function reserve!(c::KVCache, n::Integer)
    n <= c.max_positions || throw(ArgumentError(
        "$n positions exceed the model's limit of $(c.max_positions)"
    ))
    cap = capacity(c)
    n <= cap && return c
    new_cap = min(max(n, 2cap), c.max_positions)
    for cache in (c.k, c.v)
        for l in eachindex(cache)
            old   = cache[l]
            fresh = similar(old, size(old, 1), size(old, 2), new_cap)
            from  = view(old, :, :, 1:c.len)
            to    = view(fresh, :, :, 1:c.len)
            copyto!(to, from)
            cache[l] = fresh
            # a view of a GPU array keeps the array's memory, so these go too
            _free!(from)
            _free!(to)
            _free!(old)
        end
    end
    return c
end

"""
    truncate!(c, n)

Forget the positions `n` and later (0-based): keep the first `n`.
"""
function truncate!(c::KVCache, n::Integer)
    0 <= n <= c.len || throw(ArgumentError(
        "cannot truncate a cache of $(c.len) positions to $n"
    ))
    c.len = n
    return c
end

Base.empty!(c::KVCache) = truncate!(c, 0)

# Give the memory of `A` back now. The garbage collector does not see the
# size of an array on the GPU, so gigabytes of dropped caches can wait for
# it; the Metal extension adds a method that frees them. Arrays on the CPU
# are left to the collector.
_free!(A) = nothing
_free!(a, b, rest...) = foreach(_free!, (a, b, rest...))

"""
    release!(c)

Give the memory of the cache back now, without waiting for the garbage
collector. The cache holds no arrays afterwards and must not be used
again.
"""
function release!(c::KVCache)
    foreach(_free!, c.k)
    foreach(_free!, c.v)
    empty!(c.k)
    empty!(c.v)
    c.len = 0
    return nothing
end
