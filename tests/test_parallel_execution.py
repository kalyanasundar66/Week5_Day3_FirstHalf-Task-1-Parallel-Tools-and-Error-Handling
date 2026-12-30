import asyncio
import json
import time
import pytest
import threading
from types import SimpleNamespace
from services import tool_executor
from services.tool_executor import execute_tools_parallel
import main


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


@pytest.mark.asyncio
async def test_llm_requests_three_tools_in_one_round(monkeypatch):

    tool_calls = [
        make_tool_call(
            "get_order_status",
            {"order_id": "1001"},
            "llm_call_1"
        ),
        make_tool_call(
            "get_order_status",
            {"order_id": "1002"},
            "llm_call_2"
        ),
        make_tool_call(
            "get_customer",
            {"customer_id": "5"},
            "llm_call_3"
        )
    ]

    tool_message = SimpleNamespace(
        tool_calls=tool_calls,
        content=None,
        model_dump=lambda exclude_none=True: {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.function.name,
                        "arguments": call.function.arguments
                    }
                }
                for call in tool_calls
            ]
        }
    )

    final_message = SimpleNamespace(
        tool_calls=None,
        content="All three tool results were received successfully."
    )

    responses = [
        SimpleNamespace(
            choices=[SimpleNamespace(message=tool_message)]
        ),
        SimpleNamespace(
            choices=[SimpleNamespace(message=final_message)]
        )
    ]

    request_count = 0
    second_request_messages = None

    async def fake_create(**kwargs):
        nonlocal request_count, second_request_messages

        request_count += 1

        if request_count == 1:
            assert kwargs["parallel_tool_calls"] is True
            return responses[0]

        second_request_messages = kwargs["messages"]

        return responses[1]

    monkeypatch.setattr(
        main.client.chat.completions,
        "create",
        fake_create
    )

    result = await main.ask_llm(
        "Check orders 1001 and 1002 and customer 5."
    )

    assert len(tool_calls) == 3
    assert request_count == 2
    assert result == "All three tool results were received successfully."

    # Verify all three tool results reached the second LLM request
    assert second_request_messages is not None

    tool_messages = [
        message
        for message in second_request_messages
        if message.get("role") == "tool"
    ]

    assert len(tool_messages) == 3

    # Verify matching tool_call_id values
    assert [
        message["tool_call_id"] for message in tool_messages
    ] == ["llm_call_1", "llm_call_2", "llm_call_3"]

    # Verify the actual tool results
    assert json.loads(tool_messages[0]["content"])["order_id"] == "1001"
    assert json.loads(tool_messages[1]["content"])["order_id"] == "1002"
    assert json.loads(tool_messages[2]["content"])["customer_id"] == "5"