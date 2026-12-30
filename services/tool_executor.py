
import asyncio
import json

from tools.order_tools import get_order_status, get_customer


AVAILABLE_TOOLS = {
    "get_order_status": get_order_status,
    "get_customer": get_customer,
}

async def execute_one_tool(tool_call):
    """Execute one tool call safely and return its result."""

    tool_call_id = tool_call.id
    function_name = tool_call.function.name
    raw_arguments = tool_call.function.arguments

    try:
        if function_name not in AVAILABLE_TOOLS:
            raise ValueError(f"Unknown tool: {function_name}")

        arguments = json.loads(raw_arguments)

        if not isinstance(arguments, dict):
            raise ValueError("Tool arguments must be a JSON object")

        function = AVAILABLE_TOOLS[function_name]

        result = await asyncio.to_thread(
            lambda: function(**arguments)
        )

        return {
            "tool_call_id": tool_call_id,
            "role": "tool",
            "content": json.dumps(result)
        }

    except json.JSONDecodeError:
        error_message = "Invalid JSON arguments"

    except TypeError as error:
        error_message = f"Invalid arguments: {error}"

    except ValueError as error:
        error_message = str(error)

    except Exception:
        error_message = "Tool execution failed"

    return {
        "tool_call_id": tool_call_id,
        "role": "tool",
        "content": json.dumps({"error": error_message})
    }


async def execute_tools_parallel(tool_calls):
    """Execute multiple tool calls concurrently."""
    results = await asyncio.gather(
        *(execute_one_tool(tool_call) for tool_call in tool_calls)
    )
    return results
