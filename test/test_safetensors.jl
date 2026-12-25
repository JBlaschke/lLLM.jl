using JSON

# a safetensors file from a header text and data bytes
function raw_file(path, header, data = UInt8[])
    open(path, "w") do io
        write(io, htol(UInt64(ncodeunits(header))))
        write(io, header)
        write(io, data)
    end
    return path
end

@testset "round trip" begin
    mktempdir() do dir
        path = joinpath(dir, "t.safetensors")
        shapes = [(), (5,), (3, 4), (2, 3, 4), (2, 1, 3, 2), (0, 3)]
        for T in (Float32, Float16, Int32, Int64, UInt8), shape in shapes
            a = T <: AbstractFloat ? T.(randn(shape...)) : rand(T, shape...)
            a = a isa AbstractArray ? a : fill(a)
            write_safetensors(path, ["x" => a])
            st = open_safetensors(path)
            @test st["x"].shape == collect(reverse(shape))
            b = raw_tensor(st, "x")
            @test b == a
            @test eltype(b) == T
            @test size(b) == shape
        end
    end
end

@testset "writer layout" begin
    mktempdir() do dir
        path = joinpath(dir, "t.safetensors")
        a = reshape(Float32.(1:6), 2, 3)
        write_safetensors(
            path, Pair{String, Any}["b" => a, "a" => UInt8[1, 2, 3]];
            metadata = Dict("k" => "v \"quoted\"", "z" => "")
        )
        bytes = read(path)
        n = Int(reinterpret(UInt64, bytes[1:8])[1])
        @test n % 8 == 0
        header = JSON.parse(String(bytes[9:8 + n]))
        @test header["b"]["shape"] == [3, 2]
        @test header["b"]["dtype"] == "F32"
        @test header["b"]["data_offsets"] == [0, 24]
        @test header["a"]["data_offsets"] == [24, 27]
        @test header["__metadata__"]["k"] == "v \"quoted\""
        st = open_safetensors(path)
        @test st.metadata == Dict("k" => "v \"quoted\"", "z" => "")
        @test st["a"].offset == 8 + n + 24
        @test sort!(collect(keys(st))) == ["a", "b"]
        @test haskey(st, "a") && !haskey(st, "c")
        @test_throws KeyError st["c"]

        # a dictionary is written in sorted order, pairs in the given order
        write_safetensors(path, Dict("y" => a, "x" => a))
        @test open_safetensors(path)["x"].offset <
              open_safetensors(path)["y"].offset
        write_safetensors(path, ["y" => a, "x" => a])
        @test open_safetensors(path)["y"].offset <
              open_safetensors(path)["x"].offset

        # views are written as the array they show
        write_safetensors(path, ["v" => view(a, :, 2:3)])
        @test raw_tensor(open_safetensors(path), "v") == a[:, 2:3]

        @test_throws ArgumentError write_safetensors(
            path, ["x" => Float64[1]]
        )
        @test_throws ArgumentError write_safetensors(
            path, ["x" => a, "x" => a]
        )
    end
end

@testset "empty file with no tensors" begin
    mktempdir() do dir
        path = joinpath(dir, "t.safetensors")
        write_safetensors(path, Pair{String, Array{Float32}}[])
        st = open_safetensors(path)
        @test isempty(keys(st))
        @test isempty(st.metadata)
    end
end

@testset "written by Python" begin
    st       = open_safetensors(joinpath(FIXTURES, "python.safetensors"))
    expected = JSON.parsefile(joinpath(FIXTURES, "python.json"))
    @test st.metadata == Dict("format" => "np", "note" => "lLLM")
    @test sort!(collect(keys(st))) == sort!(collect(keys(expected)))
    dtypes = Dict(
        "float32" => :F32, "float16" => :F16, "bfloat16" => :BF16,
        "float64" => :F64, "int64" => :I64, "int32" => :I32,
        "uint8" => :U8,
    )
    for (name, e) in expected
        info = st[name]
        @test info.dtype == dtypes[e["dtype"]]
        @test info.shape == e["shape"]
        values = Float64.(e["values"])
        raw    = raw_tensor(st, name)
        @test size(raw) == Tuple(reverse(e["shape"]))
        if info.dtype == :BF16
            @test eltype(raw) == UInt16
            @test Float64.(bf16_to_f32.(vec(raw))) == values
        else
            @test Float64.(vec(raw)) == values
        end
        if info.dtype in (:F64, :F32, :F16, :BF16)
            f = tensor(st, name, Float32)
            @test f isa Array{Float32}
            @test size(f) == size(raw)
            @test vec(f) == Float32.(values)
        end
    end
    @test_throws ArgumentError tensor(st, "i64_cube", Float32)
    @test_throws ArgumentError tensor(st, "f32_matrix", Float64)
    # tensors of mixed sizes are not all aligned, but all read correctly
    @test length(raw_tensor(st, "u8_vector")) == 4
end

@testset "bf16" begin
    @test bf16_to_f32(0x3f80) === 1.0f0
    @test bf16_to_f32(0xc000) === -2.0f0
    @test bf16_to_f32(0x0000) === 0.0f0
    @test bf16_to_f32(0x8000) === -0.0f0
    @test isinf(bf16_to_f32(0x7f80))
    @test isnan(bf16_to_f32(0x7fc0))
    @test bf16_to_f32(0x3eab) == reinterpret(Float32, 0x3eab0000)
end

@testset "raw_tensor does not copy" begin
    mktempdir() do dir
        path = joinpath(dir, "t.safetensors")
        a = randn(Float32, 4, 5)
        write_safetensors(path, Pair{String, Any}["a" => a, "b" => rand(Int64, 3)])
        st  = open_safetensors(path)
        raw = raw_tensor(st, "a")
        @test pointer(raw) == pointer(st.data, st["a"].offset + 1)
        @test raw == a
        raw_b = raw_tensor(st, "b")
        @test pointer(raw_b) == pointer(st.data, st["b"].offset + 1)
        # the mapping is read-only, and an array over it keeps it alive
        @test_throws Exception (st.data[1] = 0x01)
        st = nothing
        GC.gc()
        @test raw == a
    end
end

@testset "misaligned tensor is read as a copy" begin
    mktempdir() do dir
        path = joinpath(dir, "t.safetensors")
        a = Float32[1.5, -2.5, 3.5]
        write_safetensors(path, Pair{String, Any}["a" => UInt8[9], "b" => a])
        st = open_safetensors(path)
        @test st["b"].offset % 4 != 0
        @test raw_tensor(st, "b") == a
        @test tensor(st, "b", Float32) == a
    end
end

@testset "tensor converts" begin
    mktempdir() do dir
        path = joinpath(dir, "t.safetensors")
        h = Float16[1.5, -2, 0.1]
        write_safetensors(path, Pair{String, Any}["h" => h, "f" => Float32[1, 2]])
        st = open_safetensors(path)
        @test tensor(st, "h", Float32) == Float32.(h)
        c = tensor(st, "f", Float32)
        @test c == Float32[1, 2]
        @test c !== raw_tensor(st, "f")
        c[1] = 7
        @test raw_tensor(st, "f")[1] == 1
    end
end

@testset "malformed files" begin
    mktempdir() do dir
        path = joinpath(dir, "t.safetensors")
        one = Float32[1, 2]
        data = collect(reinterpret(UInt8, one))
        ok = """{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"""
        @test open_safetensors(raw_file(path, ok, data))["a"].nbytes == 8

        write(path, UInt8[1, 2, 3])
        @test_throws FormatError open_safetensors(path)
        write(path, UInt8[])
        @test_throws FormatError open_safetensors(path)

        # header length beyond the file
        open(path, "w") do io
            write(io, htol(UInt64(1000)))
            write(io, "{}")
        end
        @test_throws FormatError open_safetensors(path)
        open(path, "w") do io
            write(io, typemax(UInt64))
            write(io, "{}")
        end
        @test_throws FormatError open_safetensors(path)

        cases = [
            "not json",
            "[1, 2]",
            """{"a":5}""",
            """{"a":{"dtype":"F32","shape":[2]}}""",
            """{"a":{"dtype":"F33","shape":[2],"data_offsets":[0,8]}}""",
            """{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,16]}}""",
            """{"a":{"dtype":"F32","shape":[2],"data_offsets":[8,0]}}""",
            """{"a":{"dtype":"F32","shape":[2],"data_offsets":[-4,4]}}""",
            """{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,4]}}""",
            """{"a":{"dtype":"F32","shape":[3],"data_offsets":[0,8]}}""",
            """{"a":{"dtype":"F32","shape":[-2],"data_offsets":[0,8]}}""",
            """{"a":{"dtype":"F32","shape":[2],"data_offsets":[0]}}""",
            """{"a":{"dtype":"F32","shape":"2","data_offsets":[0,8]}}""",
            """{"a":{"dtype":"F32","shape":[4611686018427387904,8],""" *
                """"data_offsets":[0,8]}}""",
            """{"__metadata__":{"k":1}}""",
        ]
        for header in cases
            @test_throws FormatError open_safetensors(
                raw_file(path, header, data)
            )
        end

        try
            open_safetensors(raw_file(
                path, """{"w":{"dtype":"F33","shape":[2],"data_offsets":[0,8]}}""",
                data
            ))
        catch e
            @test e isa FormatError
            @test occursin(path, e.msg)
            @test occursin("\"w\"", e.msg)
        end

        @test_throws ArgumentError open_safetensors(joinpath(dir, "missing"))
    end
end
