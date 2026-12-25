export ToolCall, ChatMessage, Tool

"""
    ToolCall(id, name, arguments)

A function call made by the model. `arguments` is the JSON text of an
object; `id` is "" when the model's format has none.
"""
struct ToolCall
    id::String
    name::String
    arguments::String
end

"""
    ChatMessage(role, content; reasoning = "", tool_calls = ToolCall[],
        tool_call_id = "")

One message of a conversation. `role` is `:system`, `:user`, `:assistant`
or `:tool`. `reasoning` and `tool_calls` belong to assistant messages,
`tool_call_id` to tool messages.
"""
struct ChatMessage
    role::Symbol
    content::String
    reasoning::String
    tool_calls::Vector{ToolCall}
    tool_call_id::String
end

function ChatMessage(
            role::Symbol, content::AbstractString;
            reasoning = "", tool_calls = ToolCall[], tool_call_id = ""
        )
    return ChatMessage(
        role, content, reasoning, collect(ToolCall, tool_calls),
        tool_call_id
    )
end

"""
    Tool(name, description, parameters)

A function the model may call. `parameters` is a JSON Schema as
`JSON.parse` gives it (an ordered `JSON.Object`, or any `AbstractDict`;
the order of a plain `Dict` is arbitrary).
"""
struct Tool
    name::String
    description::String
    parameters::Any
end
