
import asyncio
import json
import time
import pytest
import threading
from types import SimpleNamespace
from services import tool_executor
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

    start_time = time.perf_counter()

    results = await execute_tools_parallel(calls)

    elapsed_time = time.perf_counter() - start_time

    assert len(results) == 3

    assert [
        result["tool_call_id"] for result in results
    ] == ["call_1", "call_2", "call_3"]

    assert json.loads(results[0]["content"])["order_id"] == "1001"
    assert json.loads(results[1]["content"])["order_id"] == "1002"
    assert json.loads(results[2]["content"])["customer_id"] == "5"

    print(f"\nParallel execution time: {elapsed_time:.4f} seconds")

    assert elapsed_time < 2.0


@pytest.mark.asyncio
async def test_tools_reach_execution_concurrently(monkeypatch):

    barrier = threading.Barrier(3, timeout=3)

    def fake_tool(**kwargs):
        barrier.wait()
        return {"status": "success", **kwargs}

    monkeypatch.setitem(
        tool_executor.AVAILABLE_TOOLS,
        "fake_tool_1",
        fake_tool
    )
    monkeypatch.setitem(
        tool_executor.AVAILABLE_TOOLS,
        "fake_tool_2",
        fake_tool
    )
    monkeypatch.setitem(
        tool_executor.AVAILABLE_TOOLS,
        "fake_tool_3",
        fake_tool
    )

    calls = [
        make_tool_call("fake_tool_1", {}, "parallel_1"),
        make_tool_call("fake_tool_2", {}, "parallel_2"),
        make_tool_call("fake_tool_3", {}, "parallel_3")
    ]

    results = await execute_tools_parallel(calls)

    assert len(results) == 3

    for result in results:
        data = json.loads(result["content"])
        assert data["status"] == "success"
