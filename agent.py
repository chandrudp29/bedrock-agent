"""
ReAct agent loop using AWS Bedrock via LangChain.
Yields typed event dicts for streaming to the UI.
"""
import re
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage, SystemMessage

from bedrock_client import get_llm, extract_text, estimate_cost, MODELS
from tools import TOOLS, TOOL_META

MAX_ITER = 8
MAX_HISTORY_TURNS = 8

SYSTEM_PROMPT = """You are a helpful AI research assistant with access to tools.

When you need information: use a tool. When you have enough information: answer directly.

Available tools:
- web_search: current news, facts, prices, recent events
- wikipedia_search: encyclopedic background on any topic
- arxiv_search: academic papers (AI, ML, science)
- fetch_url: read any public URL (GitHub, APIs, docs, articles)
- calculate: any math, unit conversion, compound interest
- get_current_date: today's date and time

Be concise with tool calls. Synthesize results into a clear, well-structured answer.
Use markdown formatting in your final answer."""


def _run_tool(tool_call: dict) -> str:
    name = tool_call["name"]
    args = tool_call["args"]
    for t in TOOLS:
        if t.name == name:
            try:
                return str(t.invoke(args))
            except Exception as e:
                return f"Tool error: {e}"
    return f"Unknown tool: {name}"


def agent_stream(user_message: str, model_name: str,
                 aws_key_id: str, aws_secret_key: str, region: str,
                 conversation_history: list | None = None,
                 max_iterations: int = MAX_ITER):
    """
    Generator that yields typed event dicts:
      {"type": "tool_call",  "emoji": .., "label": .., "args": ..}
      {"type": "tool_result","tool": ..,  "preview": ..}
      {"type": "final",      "content": .., "usage": .., "cost": ..}
      {"type": "error",      "content": ..}
    """
    try:
        llm = get_llm(model_name, aws_key_id, aws_secret_key, region)
        llm_with_tools = llm.bind_tools(TOOLS)
    except Exception as e:
        yield {"type": "error", "content": f"AWS connection failed: {e}"}
        return

    messages = [SystemMessage(content=SYSTEM_PROMPT)]

    if conversation_history:
        for turn in conversation_history[-(MAX_HISTORY_TURNS * 2):]:
            role    = turn.get("role", "")
            content = turn.get("content", "")
            if role == "user":
                messages.append(HumanMessage(content=content))
            elif role == "assistant":
                messages.append(AIMessage(content=content))

    messages.append(HumanMessage(content=user_message))

    total_input  = 0
    total_output = 0

    for iteration in range(max_iterations):
        try:
            response = llm_with_tools.invoke(messages)
        except Exception as e:
            yield {"type": "error", "content": f"Bedrock API error: {e}"}
            return

        # Accumulate token usage from response metadata
        usage = getattr(response, "usage_metadata", None) or {}
        total_input  += usage.get("input_tokens", 0)
        total_output += usage.get("output_tokens", 0)

        messages.append(response)

        if not response.tool_calls:
            content = extract_text(response.content)
            cost    = estimate_cost(model_name, total_input, total_output)
            yield {
                "type":    "final",
                "content": content,
                "usage":   f"{total_input:,} in · {total_output:,} out",
                "cost":    cost,
                "iters":   iteration + 1,
            }
            return

        for tc in response.tool_calls:
            name  = tc["name"]
            meta  = TOOL_META.get(name, {"emoji": "🔧", "label": name})
            args  = tc["args"]

            yield {
                "type":  "tool_call",
                "emoji": meta["emoji"],
                "label": meta["label"],
                "name":  name,
                "args":  str(args)[:120],
            }

            result = _run_tool(tc)

            yield {
                "type":    "tool_result",
                "tool":    name,
                "preview": result[:300],
            }

            messages.append(ToolMessage(content=result, tool_call_id=tc["id"]))

    # Fallback if max iterations hit
    last = extract_text(messages[-1].content) if messages else ""
    cost = estimate_cost(model_name, total_input, total_output)
    yield {
        "type":    "final",
        "content": last or "Maximum iterations reached without a final answer.",
        "usage":   f"{total_input:,} in · {total_output:,} out",
        "cost":    cost,
        "iters":   max_iterations,
    }
