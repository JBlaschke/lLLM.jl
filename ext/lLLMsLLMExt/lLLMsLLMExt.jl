# The `local` backend of sLLM: lLLM's models behind sLLM's backend interface.
# Loads with `using sLLM, lLLM`. The contract is docs/architecture.md,
# section 16.
module lLLMsLLMExt

using lLLM
import sLLM
using sLLM: SLLMError, BackendConfig, BackendStatus, ModelInfo, SessionSpec
using sLLM: TurnOptions, ToolChoice, ToolSpec, Message, Usage, new_id
using sLLM: ContentPart, TextPart, ImagePart, ReasoningPart, ToolCallPart
using sLLM: ToolResultPart
using sLLM: StreamEvent, MessageStart, TextDelta, ReasoningDelta, ReasoningEnd
using sLLM: ToolCallStart, ToolCallDelta, ToolCallEnd, MessageEnd, StreamError

# Random is lLLM's own dependency; an extension reaches it through lLLM.
const Xoshiro = lLLM.Random.Xoshiro

include("backend.jl")
include("session.jl")

function __init__()
    sLLM.register_backend!("local", LocalBackend)
    return nothing
end

end # module lLLMsLLMExt
