# The operations of lLLM on MtlArray. Loads with `using Metal, lLLM`.
# The contract is docs/architecture.md, section 15.
module lLLMMetalExt

using lLLM
using lLLM: FormatError, LayerWeights, Model, RopeTable
using lLLM: QuantizedMatrix
using lLLM: load_config, open_weights, raw_tensor, tensor, rope_table
using LinearAlgebra: mul!
using Metal

include("kernels.jl")
include("ops.jl")
include("quant.jl")
include("load.jl")

end # module lLLMMetalExt
