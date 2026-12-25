# KVCache (docs/architecture.md, section 12), alone, with arrays made here.

function make_cache(cap, max_positions; layers = 2)
    return KVCache(
        [zeros(Float32, 3, 2, cap) for _ in 1:layers],
        [zeros(Float32, 3, 2, cap) for _ in 1:layers],
        0,
        max_positions
    )
end

@testset "length, capacity, truncate!, empty!" begin
    c = make_cache(4, 16)
    @test length(c) == 0
    @test capacity(c) == 4
    c.len = 3
    @test truncate!(c, 3) === c
    @test length(c) == 3
    truncate!(c, 1)
    @test length(c) == 1
    @test_throws ArgumentError truncate!(c, 2)
    @test_throws ArgumentError truncate!(c, -1)
    c.len = 4
    empty!(c)
    @test length(c) == 0
end

@testset "reserve! keeps contents and grows geometrically" begin
    c = make_cache(4, 20)
    for l in 1:2
        c.k[l][:, :, 1:3] .= Float32(l)
        c.v[l][:, :, 1:3] .= Float32(10l)
    end
    c.len = 3
    reserve!(c, 4)
    @test capacity(c) == 4
    reserve!(c, 5)
    @test capacity(c) == 8
    for l in 1:2
        @test c.k[l][:, :, 1:3] == fill(Float32(l), 3, 2, 3)
        @test c.v[l][:, :, 1:3] == fill(Float32(10l), 3, 2, 3)
        @test size(c.k[l]) == size(c.v[l]) == (3, 2, 8)
    end
    @test length(c) == 3
    reserve!(c, 9)
    @test capacity(c) == 16
    reserve!(c, 17)
    @test capacity(c) == 20
    reserve!(c, 20)
    @test capacity(c) == 20
    @test_throws ArgumentError reserve!(c, 21)
    @test capacity(c) == 20
    @test c.k[1][:, :, 1:3] == fill(1f0, 3, 2, 3)
end

@testset "release!" begin
    c = make_cache(4, 16)
    c.len = 3
    @test release!(c) === nothing
    @test length(c) == 0
    @test isempty(c.k) && isempty(c.v)
    @test release!(c) === nothing            # twice is harmless
end
