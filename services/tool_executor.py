import asyncio
import json

from tools.order_tools import (
    get_order_status,
    get_customer
)


# Available Python functions
AVAILABLE_TOOLS = {
    "get_order_status": get_order_status,
    "get_customer": get_customer,
}


async def execute_one_tool(tool_call):
    """
    Execute one tool call safely.

    Returns the original tool_call_id and the result.
    Errors are returned as JSON instead of crashing the loop.
    """

    tool_call_id = tool_call.id

    try:
        function_name = tool_call.function.name
        arguments = json.loads(tool_call.function.arguments)

        if function_name not in AVAILABLE_TOOLS:
            raise ValueError(
                f"Unknown tool: {function_name}"
            )

        function = AVAILABLE_TOOLS[function_name]

        # Run synchronous Python functions without blocking
        # the event loop.
        result = await asyncio.to_thread(
            lambda: function(**arguments)
        )

        return {
            "tool_call_id": tool_call_id,
            "role": "tool",
            "content": json.dumps(result)
        }

    except json.JSONDecodeError:
        error = {
            "error": "Invalid JSON arguments"
        }

    except TypeError as exc:
        error = {
            "error": f"Invalid arguments: {str(exc)}"
        }

    except Exception as exc:
        error = {
            "error": str(exc)
        }

    return {
        "tool_call_id": tool_call_id,
        "role": "tool",
        "content": json.dumps(error)
    }


async def execute_tools_parallel(tool_calls):
    """
    Execute multiple independent tools concurrently.

    asyncio.gather preserves the original input order,
    regardless of which tool finishes first.
    """

    results = await asyncio.gather(
        *[
            execute_one_tool(tool_call)
            for tool_call in tool_calls
        ]
    )

    return results