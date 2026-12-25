# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "transformers==4.57.1",
#     "jinja2==3.1.6",
# ]
# ///
"""Render conversations with the real Qwen3 chat template.

    uv run test/fixtures/make_template_fixtures.py --model-dir <snapshot dir>

Writes test/fixtures/template_cases_qwen3.json: a list of
{name, messages, tools, enable_thinking, add_generation_prompt, rendered}.
The messages are in the form the template sees. lLLM models them as:

  role, content                 -> ChatMessage.role, content
  reasoning_content (non-empty) -> ChatMessage.reasoning; an empty
                                   reasoning is the same as the key being
                                   absent, so no case passes "" here
  tool_calls[i].function        -> ToolCall(name, arguments); arguments is
                                   always a JSON string
  tools[i]                      -> Tool; all of name, description and
                                   parameters are always present
"""

import argparse
import json
import os

from transformers import AutoTokenizer


def U(c):
    return {"role": "user", "content": c}


def S(c):
    return {"role": "system", "content": c}


def A(c, reasoning=None, calls=None):
    m = {"role": "assistant", "content": c}
    if reasoning is not None:
        m["reasoning_content"] = reasoning
    if calls:
        m["tool_calls"] = [
            {"type": "function", "function": {"name": n, "arguments": a}}
            for n, a in calls
        ]
    return m


def T(c):
    return {"role": "tool", "content": c}


def tool(name, description, parameters):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": parameters,
        },
    }


WEATHER = tool(
    "get_weather",
    "Get the current weather for a city.",
    {
        "type": "object",
        "properties": {
            "city": {"type": "string", "description": "The city name"},
            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
        },
        "required": ["city"],
    },
)

NESTED = tool(
    "book_trip",
    "Réserver un voyage: 東京 → 大阪, naïve café \"quoted\" \\ back\tslash\n"
    "and a newline, emoji 🚀, and <angle> & 'single'.",
    {
        "type": "object",
        "properties": {
            "traveller": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "age": {"type": "integer", "minimum": 0, "maximum": 150},
                    "vip": {"type": "boolean", "default": False},
                    "nickname": {"type": ["string", "null"], "default": None},
                },
                "required": ["name"],
            },
            "legs": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "from": {"type": "string", "enum": ["東京", "Zürich"]},
                        "to": {"type": "string"},
                        "price": {"type": "number", "minimum": 0.5,
                                  "maximum": 1e-05, "default": 1.0},
                    },
                },
                "minItems": 1,
            },
            "ratios": {"type": "array", "items": [0.1, 2.5e+20, 1e16, 1e15,
                                                  123456789.125, -0.0, 3]},
            "big": {"type": "integer", "maximum": 12345678901234567890},
            "choice": {"enum": [1, 2.0, "three", True, None, [], {}]},
            "ctrl": {"description": "bell \u0007 del \u007f nul \u0000"},
        },
        "required": ["traveller", "legs"],
        "additionalProperties": False,
    },
)

NOARGS = tool("ping", "", {"type": "object", "properties": {}})
BARE = tool("now", "Current time.", {})

CALL_W = ("get_weather", '{"city": "Paris"}')
CALL_W2 = ("get_weather", '{"city": "Zürich", "unit": "celsius"}')
CALL_P = ("ping", "{}")
CALL_ODD = ("book_trip", '{"traveller":{"name":"Zoë"},"x":[1,2.50,"\\u00e9"]}')

REASON = "Let me think.\nThe user wants the weather."


def cases():
    c = []

    def add(name, messages, tools=None, think=None, gen=True):
        c.append((name, messages, tools or [], think, gen))

    add("user_only", [U("Hello")])
    add("system_user", [S("You are helpful."), U("Hello")])
    add("no_generation_prompt", [U("Hello")], gen=False)
    add("thinking_true_explicit", [U("Hello")], think=True)
    add("thinking_false", [U("Hello")], think=False)
    add("thinking_false_no_gen", [U("Hello")], think=False, gen=False)
    add("multi_turn", [U("Hi"), A("Hello!"), U("How are you?")])
    add("multi_turn_system",
        [S("Be brief."), U("Hi"), A("Hello!"), U("Bye"), A("Goodbye.")],
        gen=False)
    add("system_only", [S("Only a system message.")])
    add("system_in_the_middle",
        [U("Hi"), S("Late instruction."), A("Hello"), U("Again")])
    add("assistant_first", [A("I start."), U("Ok")])
    add("tools_no_system", [U("Weather in Paris?")], tools=[WEATHER])
    add("tools_with_system",
        [S("You are a weather bot."), U("Weather in Paris?")],
        tools=[WEATHER])
    add("tools_two_no_gen", [U("x")], tools=[WEATHER, NOARGS], gen=False)
    add("tools_nested_non_ascii",
        [S("Plan trips."), U("東京 → 大阪?")], tools=[NESTED])
    add("tools_empty_description_and_params",
        [U("x")], tools=[NOARGS, BARE])
    add("tools_thinking_false", [U("x")], tools=[WEATHER], think=False)
    add("empty_tools_list_is_none", [S("S"), U("x")], tools=[])
    add("reasoning_last_message",
        [U("Weather?"), A("It is sunny.", reasoning=REASON)], gen=False)
    add("reasoning_before_last_user",
        [U("Q1"), A("A1", reasoning="old thoughts"), U("Q2")])
    add("reasoning_with_newlines",
        [U("Q"), A("\n\nanswer\n", reasoning="\n\nabc\n\n\n")], gen=False)
    add("reasoning_not_last_after_query",
        [U("Weather?"),
         A("", reasoning=REASON, calls=[CALL_W]),
         T("sunny"),
         A("It is sunny.")], gen=False)
    add("no_reasoning_not_last_after_query",
        [U("Weather?"),
         A("Checking.", calls=[CALL_W]),
         T("sunny"),
         A("It is sunny.", reasoning="final thoughts")], gen=False)
    add("fallback_think_in_content_last",
        [U("Q"), A("<think>\nabc\n</think>\n\nanswer")], gen=False)
    add("fallback_think_in_content_old",
        [U("Q"), A("<think>\nabc\n</think>\n\nanswer"), U("Q2")])
    add("fallback_newlines",
        [U("Q"), A("<think>\n\nabc\n\n\n</think>\n\n\nanswer\n")], gen=False)
    add("fallback_text_before_think",
        [U("Q"), A("pre<think>x</think>y")], gen=False)
    add("fallback_no_open_tag",
        [U("Q"), A("only reasoning\n</think>\n\nanswer")], gen=False)
    add("fallback_two_closers",
        [U("Q"), A("<think>a</think>b</think>\n\nc")], gen=False)
    add("fallback_empty_think",
        [U("Q"), A("<think>\n\n</think>\n\nanswer")], gen=False)
    add("reasoning_wins_over_content_tags",
        [U("Q"), A("<think>x</think>y", reasoning="r")], gen=False)
    add("assistant_leading_newlines",
        [U("Q"), A("\n\nanswer")], gen=False)
    add("assistant_empty_content", [U("Q"), A("")], gen=False)
    add("assistant_empty_content_old", [U("Q"), A(""), U("Q2")])
    add("tool_call_only",
        [U("Weather?"), A("", calls=[CALL_W])], gen=False)
    add("tool_call_with_text",
        [U("Weather?"), A("Let me check.", calls=[CALL_W])], gen=False)
    add("tool_calls_two_no_text",
        [U("Weather?"), A("", calls=[CALL_W, CALL_W2])], gen=False)
    add("tool_calls_three_with_text",
        [U("Weather?"), A("Checking.", calls=[CALL_W, CALL_W2, CALL_P])],
        gen=False)
    add("tool_call_with_reasoning",
        [U("Weather?"), A("Checking.", reasoning=REASON, calls=[CALL_W])],
        gen=False)
    add("tool_call_odd_arguments",
        [U("x"), A("", calls=[CALL_ODD, CALL_P])], gen=False)
    add("tool_call_old_turn",
        [U("W?"), A("c", calls=[CALL_W]), T("sunny"), A("ok"), U("Thanks")])
    add("tool_result_one",
        [U("Weather?"), A("", calls=[CALL_W]), T('{"temp": 21}')])
    add("tool_results_several",
        [U("Weather?"), A("", calls=[CALL_W, CALL_W2]), T("sunny"),
         T("rainy"), T("windy")])
    add("tool_results_then_answer_then_user",
        [S("S"), U("Weather?"), A("", calls=[CALL_W, CALL_W2]), T("sunny"),
         T("rainy"), A("Paris sunny, Zürich rainy."), U("Thanks!")])
    add("tool_results_two_rounds",
        [U("Weather?"), A("a", calls=[CALL_W]), T("r1"),
         A("b", reasoning="more", calls=[CALL_W2]), T("r2"), T("r3")])
    add("tool_result_thinking_false",
        [U("W?"), A("", calls=[CALL_W]), T("sunny")], think=False)
    add("tool_message_first", [T("orphan")])
    add("tool_contents_with_newlines",
        [U("W?"), A("", calls=[CALL_W]), T("\n\nline\n\n")])
    add("user_looks_like_tool_response",
        [U("Real question"), A("", calls=[CALL_W]),
         U("<tool_response>\nsunny\n</tool_response>"),
         A("It is sunny.", reasoning="r")], gen=False)
    add("user_tool_response_prefix_only",
        [U("first"), A("a", reasoning="old"),
         U("<tool_response> but not closed"),
         A("b", reasoning="new")], gen=False)
    add("user_tool_response_suffix_only",
        [U("first"), A("a", reasoning="old"),
         U("not opened </tool_response>"),
         A("b", reasoning="new")], gen=False)
    add("only_tool_response_user",
        [U("<tool_response>\nx\n</tool_response>"),
         A("ok", reasoning="r")], gen=False)
    add("content_newlines",
        [S("\nsys\n"), U("\n\nhello\n\n"), A("\nmid\n"), U("\nlast\n")])
    add("empty_user_content", [U("")])
    add("full_agent_with_tools",
        [S("You are an agent."), U("Weather in Paris and Zürich?"),
         A("I will check.", reasoning=REASON, calls=[CALL_W, CALL_W2]),
         T("sunny"), T("rainy"),
         A("Paris is sunny; Zürich rainy.", reasoning="Summarise."),
         U("And tomorrow?")],
        tools=[WEATHER, NESTED])
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "template_cases_qwen3.json"))
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model_dir)
    out = []
    for name, messages, tools, think, gen in cases():
        kwargs = {}
        if think is not None:
            kwargs["enable_thinking"] = think
        rendered = tok.apply_chat_template(
            messages,
            tools=tools or None,
            tokenize=False,
            add_generation_prompt=gen,
            **kwargs,
        )
        out.append({
            "name": name,
            "messages": messages,
            "tools": tools,
            "enable_thinking": True if think is None else think,
            "add_generation_prompt": gen,
            "rendered": rendered,
        })
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print(f"wrote {len(out)} cases to {args.out}")


if __name__ == "__main__":
    main()
