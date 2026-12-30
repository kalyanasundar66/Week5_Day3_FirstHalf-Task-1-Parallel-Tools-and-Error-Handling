import asyncio
import json
from types import SimpleNamespace
import main
from main import format_tool_error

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


def test_assistant_message_for_unknown_order():
    result = {
        "content": json.dumps({"error": "Order 9999 not found"})
    }

    message = format_tool_error(result)

    assert "check the order ID" in message


def test_assistant_message_for_invalid_arguments():
    result = {
        "content": json.dumps({"error": "Invalid arguments: missing order_id"})
    }

    message = format_tool_error(result)

    assert "required arguments" in message


def test_assistant_message_for_unknown_tool():
    result = {
        "content": json.dumps({"error": "Unknown tool: delete_customer"})
    }

    message = format_tool_error(result)

    assert "tool is unavailable" in message


def test_assistant_message_for_invalid_json():
    result = {
        "content": json.dumps({"error": "Invalid JSON arguments"})
    }

    message = format_tool_error(result)

    assert "incorrectly formatted" in message


@pytest.mark.asyncio
async def test_ask_llm_recovers_from_unknown_order(monkeypatch):

    call_id = "error_order_9999"

    tool_call = SimpleNamespace(
        id=call_id,
        type="function",
        function=SimpleNamespace(
            name="get_order_status",
            arguments=json.dumps({"order_id": "9999"})
        )
    )

    assistant_tool_message = SimpleNamespace(
        tool_calls=[tool_call],
        content=None,
        model_dump=lambda exclude_none=True: {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": "get_order_status",
                        "arguments": json.dumps({"order_id": "9999"})
                    }
                }
            ]
        }
    )

    final_message = SimpleNamespace(
        tool_calls=None,
        content="I could not find order 9999. Please check the order ID."
    )

    responses = [
        SimpleNamespace(
            choices=[SimpleNamespace(message=assistant_tool_message)]
        ),
        SimpleNamespace(
            choices=[SimpleNamespace(message=final_message)]
        )
    ]

    captured_messages = []

    async def fake_create(**kwargs):
        captured_messages.append(kwargs["messages"])
        return responses.pop(0)

    monkeypatch.setattr(
        main.client.chat.completions,
        "create",
        fake_create
    )

    result = await main.ask_llm(
        "Please check order 9999."
    )

    assert "could not find order 9999" in result.lower()

    tool_messages = [
        message for message in captured_messages[1]
        if message.get("role") == "tool"
    ]

    assert len(tool_messages) == 1
    assert tool_messages[0]["tool_call_id"] == call_id

    error_result = json.loads(tool_messages[0]["content"])
    assert error_result == {"error": "Order 9999 not found"}


@pytest.mark.asyncio
async def test_ask_llm_recovers_from_invalid_arguments(monkeypatch):

    call_id = "invalid_arguments_1001"

    tool_call = SimpleNamespace(
        id=call_id,
        type="function",
        function=SimpleNamespace(
            name="get_order_status",
            arguments=json.dumps({"wrong_id": "1001"})
        )
    )

    assistant_tool_message = SimpleNamespace(
        tool_calls=[tool_call],
        content=None,
        model_dump=lambda exclude_none=True: {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": "get_order_status",
                        "arguments": json.dumps({"wrong_id": "1001"})
                    }
                }
            ]
        }
    )

    final_message = SimpleNamespace(
        tool_calls=None,
        content="The order lookup failed because a required argument was missing."
    )

    responses = [
        SimpleNamespace(
            choices=[SimpleNamespace(message=assistant_tool_message)]
        ),
        SimpleNamespace(
            choices=[SimpleNamespace(message=final_message)]
        )
    ]

    captured_messages = []

    async def fake_create(**kwargs):
        captured_messages.append(kwargs["messages"])
        return responses.pop(0)

    monkeypatch.setattr(
        main.client.chat.completions,
        "create",
        fake_create
    )

    result = await main.ask_llm(
        "Check order 1001."
    )

    assert "required argument was missing" in result.lower()

    tool_messages = [
        message for message in captured_messages[1]
        if message.get("role") == "tool"
    ]

    assert len(tool_messages) == 1
    assert tool_messages[0]["tool_call_id"] == call_id

    error_result = json.loads(tool_messages[0]["content"])
    assert "Invalid arguments" in error_result["error"]


@pytest.mark.asyncio
async def test_ask_llm_recovers_from_unknown_tool(monkeypatch):

    call_id = "unknown_tool_call"

    tool_call = SimpleNamespace(
        id=call_id,
        type="function",
        function=SimpleNamespace(
            name="delete_customer",
            arguments=json.dumps({"customer_id": "5"})
        )
    )

    assistant_tool_message = SimpleNamespace(
        tool_calls=[tool_call],
        content=None,
        model_dump=lambda exclude_none=True: {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": "delete_customer",
                        "arguments": json.dumps({"customer_id": "5"})
                    }
                }
            ]
        }
    )

    final_message = SimpleNamespace(
        tool_calls=None,
        content="The requested tool is unavailable. I cannot delete this customer."
    )

    responses = [
        SimpleNamespace(
            choices=[SimpleNamespace(message=assistant_tool_message)]
        ),
        SimpleNamespace(
            choices=[SimpleNamespace(message=final_message)]
        )
    ]

    captured_messages = []

    async def fake_create(**kwargs):
        captured_messages.append(kwargs["messages"])
        return responses.pop(0)

    monkeypatch.setattr(
        main.client.chat.completions,
        "create",
        fake_create
    )

    result = await main.ask_llm(
        "Delete customer 5."
    )

    assert "tool is unavailable" in result.lower()

    tool_messages = [
        message for message in captured_messages[1]
        if message.get("role") == "tool"
    ]

    assert len(tool_messages) == 1
    assert tool_messages[0]["tool_call_id"] == call_id

    error_result = json.loads(tool_messages[0]["content"])
    assert error_result == {
        "error": "Unknown tool: delete_customer"
    }

@pytest.mark.asyncio
async def test_ask_llm_recovers_from_invalid_json(monkeypatch):

    call_id = "invalid_json_call"
    raw_arguments = '{"order_id": '

    tool_call = SimpleNamespace(
        id=call_id,
        type="function",
        function=SimpleNamespace(
            name="get_order_status",
            arguments=raw_arguments
        )
    )

    assistant_tool_message = SimpleNamespace(
        tool_calls=[tool_call],
        content=None,
        model_dump=lambda exclude_none=True: {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": "get_order_status",
                        "arguments": raw_arguments
                    }
                }
            ]
        }
    )

    final_message = SimpleNamespace(
        tool_calls=None,
        content="The tool arguments were incorrectly formatted. Please try again."
    )

    responses = [
        SimpleNamespace(
            choices=[SimpleNamespace(message=assistant_tool_message)]
        ),
        SimpleNamespace(
            choices=[SimpleNamespace(message=final_message)]
        )
    ]

    captured_messages = []

    async def fake_create(**kwargs):
        captured_messages.append(kwargs["messages"])
        return responses.pop(0)

    monkeypatch.setattr(
        main.client.chat.completions,
        "create",
        fake_create
    )

    result = await main.ask_llm(
        "Check the status of order 1001."
    )

    assert "incorrectly formatted" in result.lower()

    tool_messages = [
        message for message in captured_messages[1]
        if message.get("role") == "tool"
    ]

    assert len(tool_messages) == 1
    assert tool_messages[0]["tool_call_id"] == call_id

    error_result = json.loads(tool_messages[0]["content"])
    assert error_result == {
        "error": "Invalid JSON arguments"
    }