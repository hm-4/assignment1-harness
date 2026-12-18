import json

from cs329z_hw1.types import ParsedResponse, ToolCall


OPEN_TAG = "<tool_call>"
CLOSE_TAG = "</tool_call>"


def format_tool_call(text: str, call: ToolCall) -> str:
    call_data = {
        "name": call.name,
        "args": call.args
    }

    call_json = json.dumps(call_data, ensure_ascii=False)

    return f"{text}\n{OPEN_TAG}\n{call_json}\n{CLOSE_TAG}".strip()

def parse_response(text: str) -> ParsedResponse:
    before, opening, rest = text.partition(OPEN_TAG)

    if not opening and CLOSE_TAG not in text:
        return ParsedResponse(text=text.strip())

    body, closing, after = rest.rpartition(CLOSE_TAG)

    if not opening or not closing or CLOSE_TAG in before or OPEN_TAG in after:
        return ParsedResponse(
            text="",
            error="Incomplete or misplaced tool tags."
        )

    try:
        data = json.loads(body)
    except (ValueError, RecursionError):
        return ParsedResponse(
            text="",
            error="Expected one valid JSON tool call."
        )

    if not isinstance(data, dict):
        return ParsedResponse(
            text="",
            error="The tool call must be a JSON object."
        )

    name = data.get("name")
    args = data.get("args")

    if not isinstance(name, str) or not isinstance(args, dict):
        return ParsedResponse(
            text="",
            error="Expected a string name and an args dictionary."
        )

    call = ToolCall(name=name, args=args)

    return ParsedResponse(
        text=(before + after).strip(),
        tool_call=call
    )

def render_tools(schemas: list[dict]) -> str:
    if not schemas:
        return "No tools are available. Reply in plain text."

    tools_json = json.dumps(schemas, indent=2, ensure_ascii=False)

    example = ToolCall(name="TOOL_NAME", args={"PARAMETER_NAME": "VALUE"})
    template = format_tool_call("", example)

    return f"""These are the available tools.

{tools_json}

To request a tool, reply with exactly one call in this format.

{template}

Replace the placeholders with the actual tool name and arguments.
Use the exact parameter names and types listed for that tool.
Include all required arguments. Use an empty JSON object for no arguments.
Keep numbers unquoted. Preserve requested text exactly, using JSON escapes.
Wait for the result before giving an answer based on the tool.
When giving a final answer, use plain text without tool tags."""