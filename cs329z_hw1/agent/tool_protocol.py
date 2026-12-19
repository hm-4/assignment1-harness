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

    tools_json = json.dumps(schemas, ensure_ascii=False)
    names = [schema["name"] for schema in schemas]
    example = ToolCall("TOOL_NAME", {"PARAMETER_NAME": "VALUE"})
    guidance = ""

    if "search_docs" in names and "read_doc" in names:
        guidance = (
            "For internal company questions, first request search_docs with a few "
            "specific keywords. Use read_doc for missing details. Prefer the latest "
            "applicable policy. Check saved preferences if the question depends on them."
        )
        example = ToolCall("search_docs", {"query": "visitor parking", "k": 3})

    template = format_tool_call("", example)

    if "run_terminal" in names:
        terminal_example = ToolCall("run_terminal", {"cmd": "wc -l < emails.jsonl"})
        template += (
            "\n\nFor email archive calculations, use run_terminal instead. "
            "The full archive is available in emails.jsonl in your workspace. "
            "For filters or statistics, use python3 -c and json.loads on each line. "
            "Send one command now and wait for its output before answering. "
            "Example for counting all records:\n"
            + format_tool_call("", terminal_example)
        )

    return f"""Write ONE message for a Python program that runs a company assistant.
The program reads your text and performs the action you specify.
{guidance}

Available actions and their JSON argument schemas
{tools_json}

Choose exactly one response format per turn.

1. Need information or an action? Write a single request like this.
{template}

Use the actual name and arguments for this user. Stop immediately after {CLOSE_TAG}.
The program will send the result in the next message. Never repeat a request within a reply.
2. Have the answer? Write just the final answer in plain text. This ends the task.

If you need to check a source, choose format 1 now. A statement of intent or
a claim that you lack access does not request data. Do not simulate a result."""