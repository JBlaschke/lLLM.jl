using Random

# a "random" number generator that always returns x
struct FixedRNG <: Random.AbstractRNG
    x::Float64
end
Random.rand(
    r::FixedRNG, ::Random.SamplerTrivial{Random.CloseOpen01{Float64}}
) = r.x

lo(logits, params; kwargs...) =
    sample(logits, params, FixedRNG(0.0); kwargs...)
hi(logits, params; kwargs...) =
    sample(logits, params, FixedRNG(1 - 1e-12); kwargs...)

# the ids that can be drawn: the first and the last of the support
function support(logits, params; kwargs...)
    return (
        Int(lo(logits, params; kwargs...)),
        Int(hi(logits, params; kwargs...))
    )
end

const P4 = [0.4, 0.3, 0.2, 0.1]
const L4 = log.(P4)

@testset "greedy" begin
    g = SamplingParams()
    @test sample([1.0, 3.0, 2.0], g, FixedRNG(0.5)) === Int32(1)
    @test sample(Float32[1, 3, 2], g, FixedRNG(0.5)) === Int32(1)
    @test sample([5, 3, 2], g, FixedRNG(0.5)) === Int32(0)
    @test sample([2.0, 7.0, 7.0, 1.0], g, FixedRNG(0.5)) === Int32(1)
    @test sample([-Inf, -Inf, -1.0], g, FixedRNG(0.5)) === Int32(2)
    @test sample([4.0], g, FixedRNG(0.5)) === Int32(0)
    # the other filters do not matter when greedy
    all = SamplingParams(top_k = 1, top_p = 0.1, min_p = 0.5)
    @test sample([1.0, 3.0, 2.0], all, FixedRNG(0.9)) === Int32(1)
    # no random number is used
    @test sample([1.0, 3.0], g, Random.MersenneTwister(1)) === Int32(1)
end

@testset "temperature" begin
    t = SamplingParams(temperature = 1.0)
    @test support(L4, t) == (0, 3)
    # T = 2 gives probabilities proportional to sqrt(p)
    probs = sqrt.(P4) ./ sum(sqrt.(P4))
    n = 100_000
    rng = MersenneTwister(5)
    counts = zeros(4)
    for _ in 1:n
        counts[sample(L4, SamplingParams(temperature = 2.0), rng) + 1] += 1
    end
    @test maximum(abs.(counts ./ n .- probs)) < 0.01
    @test_throws ArgumentError sample(L4, SamplingParams(temperature = -1), rng)
end

@testset "top_k" begin
    @test support(L4, SamplingParams(temperature = 1, top_k = 1)) == (0, 0)
    @test support(L4, SamplingParams(temperature = 1, top_k = 2)) == (0, 1)
    @test support(L4, SamplingParams(temperature = 1, top_k = 3)) == (0, 2)
    @test support(L4, SamplingParams(temperature = 1, top_k = 4)) == (0, 3)
    @test support(L4, SamplingParams(temperature = 1, top_k = 10)) == (0, 3)
    # the k largest, wherever they are
    @test support([0.0, 5.0, 1.0, 4.0], SamplingParams(
        temperature = 1, top_k = 2
    )) == (1, 3)
    # ties with the smallest kept value stay, as in transformers
    @test support([1.0, 1.0, 1.0, 0.0], SamplingParams(
        temperature = 1, top_k = 2
    )) == (0, 2)
end

@testset "top_p" begin
    p(x) = SamplingParams(temperature = 1, top_p = x)
    @test support(L4, p(1.0)) == (0, 3)
    @test support(L4, p(0.95)) == (0, 3)
    @test support(L4, p(0.9)) == (0, 2)      # 0.4 + 0.3 + 0.2 = 0.9
    @test support(L4, p(0.89)) == (0, 2)
    @test support(L4, p(0.7)) == (0, 1)      # 0.4 + 0.3 = 0.7 exactly
    @test support(L4, p(0.71)) == (0, 2)
    @test support(L4, p(0.4)) == (0, 0)
    @test support(L4, p(0.01)) == (0, 0)
    # the most probable tokens, wherever they are
    @test support(log.([0.1, 0.5, 0.1, 0.3]), p(0.8)) == (1, 3)
    # ties: lower id first
    @test support(log.([0.25, 0.25, 0.25, 0.25]), p(0.5)) == (0, 1)
    @test_throws ArgumentError sample(L4, p(0.0), FixedRNG(0.0))
    @test_throws ArgumentError sample(L4, p(1.5), FixedRNG(0.0))
end

@testset "min_p" begin
    m(x) = SamplingParams(temperature = 1, min_p = x)
    @test support(L4, m(0.0)) == (0, 3)
    @test support(L4, m(0.2)) == (0, 3)      # 0.1 >= 0.2 * 0.4 = 0.08
    @test support(L4, m(0.3)) == (0, 2)      # 0.1 < 0.12, 0.2 >= 0.12
    @test support(L4, m(0.6)) == (0, 1)      # 0.2 < 0.24, 0.3 >= 0.24
    @test support(L4, m(0.8)) == (0, 0)
    @test support(L4, m(1.0)) == (0, 0)
    @test_throws ArgumentError sample(L4, m(1.5), FixedRNG(0.0))
end

@testset "order of the filters" begin
    # top_k first: 0.4, 0.3, 0.2 renormalised is 0.44, 0.33, 0.22, and
    # top_p = 0.75 stops after two; on the whole vocabulary it needs three
    both = SamplingParams(temperature = 1, top_k = 3, top_p = 0.75)
    @test support(L4, both) == (0, 1)
    @test support(L4, SamplingParams(temperature = 1, top_p = 0.75)) == (0, 2)

    # temperature first: dividing by 0.5 squares the probabilities
    # (0.53, 0.30, 0.13, 0.03), so top_p = 0.8 keeps two; at T = 1 three
    cold = SamplingParams(temperature = 0.5, top_p = 0.8)
    @test support(L4, cold) == (0, 1)
    @test support(L4, SamplingParams(temperature = 1, top_p = 0.8)) == (0, 2)

    # top_p before min_p: top_p keeps 0.4 and 0.3; min_p alone keeps three
    # (0.2 >= 0.5 * 0.4), and so would min_p applied to the top_p result
    pm = SamplingParams(temperature = 1, top_p = 0.7, min_p = 0.5)
    @test support(L4, pm) == (0, 1)
    @test support(L4, SamplingParams(temperature = 1, min_p = 0.5)) == (0, 2)

    # all four
    four = SamplingParams(temperature = 1, top_k = 3, top_p = 0.9, min_p = 0.8)
    @test support(L4, four) == (0, 0)
end

@testset "allowed" begin
    t = SamplingParams(temperature = 1)
    @test support(L4, t; allowed = [1, 3]) == (1, 3)
    @test support(L4, t; allowed = Int32[2]) == (2, 2)
    @test support(L4, t; allowed = Set([0, 3])) == (0, 3)
    bits = BitVector([false, true, false, true])
    @test support(L4, t; allowed = bits) == (1, 3)
    # excluded before anything else: top_k = 1 keeps the largest allowed
    k1 = SamplingParams(temperature = 1, top_k = 1)
    @test support(L4, k1; allowed = [2, 3]) == (2, 2)
    # top_p counts only the allowed: 0.3 / 0.6 = 0.5 of the mass
    @test support(L4, SamplingParams(temperature = 1, top_p = 0.5);
        allowed = [1, 2, 3]) == (1, 1)
    # greedy
    g = SamplingParams()
    @test sample([9.0, 2.0, 5.0], g, FixedRNG(0.0); allowed = [1, 2]) === Int32(2)
    @test sample([9.0, 2.0, 5.0], g, FixedRNG(0.0); allowed = BitVector([0, 1, 1])) ===
        Int32(2)
    @test sample([9.0, 2.0, 2.0], g, FixedRNG(0.0); allowed = [2, 1]) === Int32(1)
    # errors
    @test_throws ArgumentError sample(L4, t, FixedRNG(0.0); allowed = Int[])
    @test_throws ArgumentError sample(L4, g, FixedRNG(0.0); allowed = Int[])
    @test_throws ArgumentError sample(L4, t, FixedRNG(0.0); allowed = [4])
    @test_throws ArgumentError sample(L4, t, FixedRNG(0.0); allowed = [-1])
    @test_throws ArgumentError sample(L4, g, FixedRNG(0.0); allowed = [4])
    @test_throws ArgumentError sample(
        L4, t, FixedRNG(0.0); allowed = BitVector([true, false])
    )
end

@testset "reproducible" begin
    logits = randn(MersenneTwister(1), Float32, 1000)
    params = SamplingParams(temperature = 0.8, top_k = 50, top_p = 0.95)
    run(seed) = begin
        rng = MersenneTwister(seed)
        [sample(logits, params, rng) for _ in 1:50]
    end
    @test run(3) == run(3)
    @test run(3) != run(4)
    @test run(3) isa Vector{Int32}
    # the logits are not changed
    copy_ = copy(logits)
    sample(logits, params, MersenneTwister(1))
    @test logits == copy_
end

@testset "empirical distribution" begin
    n = 100_000
    function freq(params, k; kwargs...)
        rng    = MersenneTwister(2024)
        counts = zeros(k)
        for _ in 1:n
            counts[sample(L4, params, rng; kwargs...) + 1] += 1
        end
        return counts ./ n
    end
    @test maximum(abs.(freq(SamplingParams(temperature = 1), 4) .- P4)) < 0.01
    kept = P4[1:3] ./ sum(P4[1:3])
    got  = freq(SamplingParams(temperature = 1, top_k = 3), 4)
    @test maximum(abs.(got .- [kept; 0])) < 0.01
    kept = P4[1:2] ./ sum(P4[1:2])
    got  = freq(SamplingParams(temperature = 1, top_p = 0.7), 4)
    @test maximum(abs.(got .- [kept; 0; 0])) < 0.01
    kept = P4[[2, 4]] ./ sum(P4[[2, 4]])
    got  = freq(SamplingParams(temperature = 1), 4; allowed = [1, 3])
    @test maximum(abs.(got .- [0, kept[1], 0, kept[2]])) < 0.01
end

@testset "large vocabulary" begin
    logits = randn(MersenneTwister(7), Float32, 151_936)
    params = SamplingParams(temperature = 0.6, top_k = 20, top_p = 0.95)
    rng    = MersenneTwister(1)
    sample(logits, params, rng)
    top20 = Set(partialsortperm(logits, 1:20; rev = true) .- 1)
    @test all(_ -> sample(logits, params, rng) in top20, 1:200)
    @test sample(logits, SamplingParams(), rng) == argmax(logits) - 1
end
