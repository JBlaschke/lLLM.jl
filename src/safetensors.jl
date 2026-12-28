# safetensors reader and writer.
# The contract is docs/architecture.md, section 3.

export FormatError, TensorInfo, SafeTensors, open_safetensors, raw_tensor
export tensor, write_safetensors, bf16_to_f32

"""
    FormatError(msg)

A file is malformed (a safetensors file, `config.json`, a tokenizer file).
A wrong argument raises `ArgumentError` instead.
"""
struct FormatError <: Exception
    msg::String
end

Base.showerror(io::IO, e::FormatError) = print(io, "FormatError: ", e.msg)

"""
    TensorInfo

Where one tensor is in a safetensors file. `shape` is as in the file
(row-major); `offset` counts bytes from the start of the file.
"""
struct TensorInfo
    name::String
    dtype::Symbol
    shape::Vector{Int}
    offset::Int
    nbytes::Int
end

"""
    SafeTensors

An opened safetensors file. `data` is the whole file, memory-mapped
read-only.
"""
struct SafeTensors
    path::String
    tensors::Dict{String, TensorInfo}
    metadata::Dict{String, String}
    data::Vector{UInt8}
end

# :BOOL is read as UInt8: a byte other than 0 or 1 is not a valid Bool.
const _ST_TYPES = Dict{Symbol, DataType}(
    :F64  => Float64,
    :F32  => Float32,
    :F16  => Float16,
    :BF16 => UInt16,
    :I64  => Int64,
    :I32  => Int32,
    :I16  => Int16,
    :I8   => Int8,
    :U8   => UInt8,
    :U32  => UInt32,
    :BOOL => UInt8,
)

const _ST_WRITE_NAMES = Dict{DataType, String}(
    Float32 => "F32",
    Float16 => "F16",
    Int32   => "I32",
    Int64   => "I64",
    UInt8   => "U8",
    UInt32  => "U32",
)

function _tensor_info(path, name, entry, data_length, base)
    bad(msg) = throw(FormatError("$path: tensor \"$name\": $msg"))
    entry isa AbstractDict || bad("entry is not an object")
    for key in ("dtype", "shape", "data_offsets")
        haskey(entry, key) || bad("missing \"$key\"")
    end
    dtype = entry["dtype"]
    dtype isa AbstractString || bad("dtype is not a string")
    dtype = Symbol(dtype)
    haskey(_ST_TYPES, dtype) || bad("unknown dtype $dtype")
    shape = entry["shape"]
    shape isa AbstractVector || bad("shape is not a list")
    all(d -> d isa Integer && d >= 0, shape) || bad("invalid shape $shape")
    offsets = entry["data_offsets"]
    if !(offsets isa AbstractVector) ||
            length(offsets) != 2 ||
            !all(o -> o isa Integer, offsets)
        bad("data_offsets is not a pair of integers")
    end
    lo, hi = Int(offsets[1]), Int(offsets[2])
    if lo < 0 || hi < lo || hi > data_length
        bad("data_offsets [$lo, $hi] outside the data ($data_length bytes)")
    end
    count = 1
    try
        for d in shape
            count = Base.checked_mul(count, Int(d))
        end
        count = Base.checked_mul(count, sizeof(_ST_TYPES[dtype]))
    catch e
        e isa OverflowError || rethrow()
        bad("shape $shape is too large")
    end
    if count != hi - lo
        bad(
            "$(hi - lo) bytes do not match shape $shape of $dtype " *
            "($count bytes)"
        )
    end
    return TensorInfo(
        String(name), dtype, Int.(shape), base + lo, hi - lo
    )
end

"""
    open_safetensors(path) -> SafeTensors

Memory-map a safetensors file and read its header. Raises `FormatError`
if the file is malformed.
"""
function open_safetensors(path::AbstractString)
    path = String(path)
    isfile(path) || throw(ArgumentError("no such file: $path"))
    total = filesize(path)
    if total < 8
        throw(FormatError("$path: $total bytes, too short for a header"))
    end
    data = open(io -> Mmap.mmap(io, Vector{UInt8}), path, "r")
    n = ltoh(only(reinterpret(UInt64, data[1:8])))
    if n > UInt64(total - 8)
        throw(FormatError(
            "$path: header length $n is beyond the end of the file " *
            "($total bytes)"
        ))
    end
    n    = Int(n)
    json = try
        JSON.parse(String(data[9:8 + n]))
    catch e
        e isa InterruptException && rethrow()
        throw(FormatError("$path: header is not valid JSON"))
    end
    json isa AbstractDict || throw(FormatError("$path: header is not an object"))
    base        = 8 + n
    data_length = total - base
    metadata    = Dict{String, String}()
    tensors     = Dict{String, TensorInfo}()
    for (name, entry) in json
        if name == "__metadata__"
            entry isa AbstractDict || throw(FormatError(
                "$path: __metadata__ is not an object"
            ))
            for (k, v) in entry
                v isa AbstractString || throw(FormatError(
                    "$path: __metadata__ value of \"$k\" is not a string"
                ))
                metadata[String(k)] = String(v)
            end
        else
            tensors[String(name)] =
                _tensor_info(path, name, entry, data_length, base)
        end
    end
    return SafeTensors(path, tensors, metadata, data)
end

Base.keys(st::SafeTensors)    = keys(st.tensors)
Base.length(st::SafeTensors)  = length(st.tensors)
Base.haskey(st::SafeTensors, name::AbstractString) = haskey(st.tensors, name)
Base.getindex(st::SafeTensors, name::AbstractString) = st.tensors[name]

function Base.show(io::IO, st::SafeTensors)
    print(io, "SafeTensors(", repr(st.path), ", ", length(st), " tensors)")
end

"""
    raw_tensor(st, name) -> Array

The tensor with the element type of the file (`UInt16` for `:BF16`,
`UInt8` for `:BOOL`) and size `reverse(shape)`, over the mapped bytes
without a copy. The memory is read-only: writing to it crashes. If the
tensor is not aligned to its element size the result is a copy.
"""
function raw_tensor(st::SafeTensors, name::AbstractString)
    info = st[name]
    T    = _ST_TYPES[info.dtype]
    dims = Tuple(reverse(info.shape))
    if info.nbytes == 0
        return Array{T}(undef, dims)
    end
    if info.offset % sizeof(T) != 0
        bytes = st.data[info.offset + 1:info.offset + info.nbytes]
        return reshape(copy(reinterpret(T, bytes)), dims)
    end
    data = st.data
    array = unsafe_wrap(Array, Ptr{T}(pointer(data, info.offset + 1)), dims)
    # the mapping must outlive every array made over it
    finalizer(_ -> data, array)
    return array
end

"""
    bf16_to_f32(x::UInt16) -> Float32

A bfloat16 value is the upper 16 bits of a `Float32`: exact.
"""
bf16_to_f32(x::UInt16) = reinterpret(Float32, UInt32(x) << 16)

"""
    tensor(st, name, Float32) -> Array{Float32}

A converted copy of a `:F64`, `:F32`, `:F16` or `:BF16` tensor.
"""
function tensor(st::SafeTensors, name::AbstractString, ::Type{Float32})
    info = st[name]
    raw  = raw_tensor(st, name)
    if info.dtype == :BF16
        return map(bf16_to_f32, raw)
    elseif info.dtype in (:F64, :F32, :F16)
        return Array{Float32}(raw)
    end
    throw(ArgumentError(
        "tensor \"$name\" of $(st.path) is $(info.dtype), not a float type"
    ))
end

function tensor(st::SafeTensors, name::AbstractString, T::Type)
    throw(ArgumentError("tensor: only Float32 is supported, not $T"))
end

# The header of a file: the 8-byte length and the JSON, padded with spaces
# so that the data starts at a multiple of 8. `specs` holds `(name, dtype,
# dims, nbytes)` in file order, `dims` as of the Julia array (reversed in the
# file); the tensors follow each other without gaps.
function _header_bytes(metadata, specs)
    header = IOBuffer()
    write(header, '{')
    comma  = false
    if !isempty(metadata)
        pairs_ = sort!(collect(metadata); by = first)
        body   = join(
            (JSON.json(String(k)) * ":" * JSON.json(String(v)) for (k, v) in pairs_),
            ","
        )
        print(header, "\"__metadata__\":{", body, "}")
        comma = true
    end
    position = 0
    for (name, dtype, dims, nbytes) in specs
        comma && write(header, ',')
        comma  = true
        shape  = join(reverse(dims), ",")
        print(
            header,
            JSON.json(String(name)), ":{\"dtype\":\"", dtype,
            "\",\"shape\":[", shape,
            "],\"data_offsets\":[", position, ",", position + nbytes, "]}"
        )
        position += nbytes
    end
    write(header, '}')
    while (header.size % 8) != 0
        write(header, ' ')
    end
    return take!(header)
end

"""
    write_safetensors(path, tensors; metadata = Dict{String, String}())

Write arrays of `Float32`, `Float16`, `Int32`, `Int64`, `UInt8` or `UInt32`
to a safetensors file. `tensors` is a vector of `name => array` pairs (order
kept) or a dictionary (written in sorted order). An array of size
`(dn, ..., d1)` is written with shape `[d1, ..., dn]`, so that reading
gives back the same array.
"""
function write_safetensors(
            path::AbstractString, tensors;
            metadata = Dict{String, String}()
        )
    entries = tensors isa AbstractDict ?
        sort!(collect(tensors); by = first) : collect(tensors)
    seen = Set{String}()
    for (name, array) in entries
        name isa AbstractString ||
            throw(ArgumentError("tensor names must be strings"))
        name in seen && throw(ArgumentError("duplicate tensor name \"$name\""))
        push!(seen, name)
        if !(array isa AbstractArray) || !haskey(_ST_WRITE_NAMES, eltype(array))
            throw(ArgumentError(
                "tensor \"$name\": cannot write $(typeof(array)); " *
                "use arrays of Float32, Float16, Int32, Int64, UInt8 or UInt32"
            ))
        end
    end
    specs = [
        (name, _ST_WRITE_NAMES[eltype(array)], size(array),
            length(array) * sizeof(eltype(array)))
        for (name, array) in entries
    ]
    header = _header_bytes(metadata, specs)
    tmp = path * ".tmp"
    open(tmp, "w") do io
        write(io, htol(UInt64(length(header))))
        write(io, header)
        for (_, array) in entries
            write(io, array isa Array ? array : collect(array))
        end
    end
    mv(tmp, path; force = true)
    return path
end
