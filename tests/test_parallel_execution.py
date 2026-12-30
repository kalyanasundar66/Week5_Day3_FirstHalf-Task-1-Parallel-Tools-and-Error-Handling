import asyncio
import json
from types import SimpleNamespace

import pytest

from services.tool_executor import execute_tools_parallel


def make_tool_call(name, arguments, call_id):

    return SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(
            name=name,
            arguments=json.dumps(arguments)
        )
    )


@pytest.mark.asyncio
async def test_three_tools_execute_concurrently():

    calls = [
        make_tool_call(
            "get_order_status",
            {"order_id": "1001"},
            "call_1"
        ),
        make_tool_call(
            "get_order_status",
            {"order_id": "1002"},
            "call_2"
        ),
        make_tool_call(
            "get_customer",
            {"customer_id": "5"},
            "call_3"
        )
    ]

    results = await execute_tools_parallel(calls)

    assert len(results) == 3

    assert [
        result["tool_call_id"] for result in results
    ] == ["call_1", "call_2", "call_3"]

    assert json.loads(results[0]["content"])["order_id"] == "1001"
    assert json.loads(results[1]["content"])["order_id"] == "1002"
    assert json.loads(results[2]["content"])["customer_id"] == "5"