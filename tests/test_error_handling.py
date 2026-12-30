import asyncio
import json
from types import SimpleNamespace

import pytest

from services.tool_executor import execute_one_tool


def make_tool_call(name, arguments, call_id="test_call_1"):

    return SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(
            name=name,
            arguments=arguments
        )
    )


@pytest.mark.asyncio
async def test_unknown_order():

    tool_call = make_tool_call(
        "get_order_status",
        json.dumps({"order_id": "9999"})
    )

    result = await execute_one_tool(tool_call)

    assert result["tool_call_id"] == "test_call_1"
    assert json.loads(result["content"]) == {
        "error": "Order 9999 not found"
    }


@pytest.mark.asyncio
async def test_invalid_arguments():

    # Missing required order_id argument
    tool_call = make_tool_call(
        "get_order_status",
        json.dumps({"wrong_id": "1001"})
    )

    result = await execute_one_tool(tool_call)

    error = json.loads(result["content"])

    assert "error" in error
    assert "Invalid arguments" in error["error"]


@pytest.mark.asyncio
async def test_unknown_tool():

    tool_call = make_tool_call(
        "delete_customer",
        json.dumps({"customer_id": "5"})
    )

    result = await execute_one_tool(tool_call)

    assert json.loads(result["content"]) == {
        "error": "Unknown tool: delete_customer"
    }


@pytest.mark.asyncio
async def test_invalid_json():

    tool_call = make_tool_call(
        "get_order_status",
        '{"order_id": '
    )

    result = await execute_one_tool(tool_call)

    assert json.loads(result["content"]) == {
        "error": "Invalid JSON arguments"
    }