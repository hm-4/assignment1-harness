import jsonschema

from cs329z_hw1.types import ToolResult, ToolSpec


class ToolRegistry:
    def __init__(self, tools: list[ToolSpec]) -> None:
        self.tools = {}

        for tool in tools:
            self.tools[tool.name] = tool

    def schemas(self) -> list[dict]:
        schemas = []

        for tool in self.tools.values():
            schema = {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters,
            }

            schemas.append(schema)

        return schemas

    def validate(self, name: str, args: dict) -> ToolResult | None:
        if not isinstance(name, str) or name not in self.tools:
            return ToolResult(
                status="unknown_tool",
                content=f"Unknown tool {name!r}"
            )

        tool = self.tools[name]

        try:
            jsonschema.Draft202012Validator(
                tool.parameters
            ).validate(args)
        except jsonschema.ValidationError as error:
            return ToolResult(
                status="invalid_args",
                content=error.message
            )

        return None

    def execute(self, name: str, args: dict) -> ToolResult:
        validation_error = self.validate(name, args)

        if validation_error is not None:
            return validation_error

        tool = self.tools[name]

        try:
            value = tool.fn(**args)
            return ToolResult(status="ok", content=str(value))

        except Exception as error:
            return ToolResult(status="tool_error", content=str(error))


    
    
