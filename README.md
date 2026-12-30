# Parallel Tools and Error Handling

## Overview

This project demonstrates parallel tool execution, asynchronous programming, LLM tool calling, and error handling using Python, `asyncio`, and an OpenAI-compatible LLM API.

The application allows an LLM to request multiple independent tools, executes the requested tools concurrently, and returns their results using the corresponding `tool_call_id`.

It also handles tool execution failures without terminating the application and allows the LLM to recover from errors by providing appropriate user-friendly responses.

## Objectives

- Execute multiple independent tools concurrently.
- Use `asyncio.gather()` for parallel execution.
- Use `asyncio.to_thread()` to execute synchronous functions without blocking the event loop.
- Preserve the original `tool_call_id` for every tool result.
- Handle unknown order IDs.
- Handle invalid tool arguments.
- Handle unknown tool names.
- Handle malformed JSON arguments.
- Return errors as tool results so the LLM can recover.
- Demonstrate successful and failed tool execution together.
- Implement a reusable asynchronous LLM tool-calling loop.
- Enable parallel tool calls using `parallel_tool_calls=True`.
- Verify multiple tool calls returned in a single LLM response.
- Test end-to-end LLM error recovery for four error scenarios.
- Prevent unlimited tool-calling loops using a maximum round limit.

## Project Structure

```text
Parallel Tools and Error Handling/
│
├── tools/
│   ├── __init__.py
│   └── order_tools.py
│
├── services/
│   ├── __init__.py
│   └── tool_executor.py
│
├── tests/
│   ├── __init__.py
│   ├── test_error_handling.py
│   └── test_parallel_execution.py
│
├── config.py
├── main.py
├── check_connection.py
├── requirements.txt
├── pytest.ini
├── .env.example
├── .gitignore
└── README.md
```

## Tools Implemented

### 1. get_order_status(order_id)

Retrieves order information using an order ID.

Example:

```python
get_order_status("1001")
```

Example result:

```json
{
    "order_id": "1001",
    "customer_id": "5",
    "product": "Laptop",
    "status": "Shipped",
    "amount": 55000
}
```

### 2. get_customer(customer_id)

Retrieves customer information using a customer ID.

Example:

```python
get_customer("5")
```

Example result:

```json
{
    "customer_id": "5",
    "name": "John Smith",
    "email": "john@example.com"
}
```

## Parallel Tool Execution

The application executes independent tool calls concurrently using `asyncio.gather()`.

Implementation:

```python
async def execute_tools_parallel(tool_calls):
    results = await asyncio.gather(
        *(
            execute_one_tool(tool_call)
            for tool_call in tool_calls
        )
    )

    return results
```

The synchronous tool functions are executed using `asyncio.to_thread()` so independent calls can run concurrently without blocking the event loop.

### Parallel Execution Demonstration

The application executes three independent operations:

1. Retrieve order 1001.
2. Retrieve order 1002.
3. Retrieve customer 5.

Example output:

```text
========== PARALLEL TOOL EXECUTION ==========

Tool calls in one round: 3
Executing all three independent tools concurrently...

Tool result [parallel_order_1001]:
{"order_id": "1001", "customer_id": "5",
 "product": "Laptop", "status": "Shipped", "amount": 55000}

Tool result [parallel_order_1002]:
{"order_id": "1002", "customer_id": "5",
 "product": "Wireless Mouse", "status": "Processing", "amount": 1500}

Tool result [parallel_customer_5]:
{"customer_id": "5", "name": "John Smith",
 "email": "john@example.com"}
```

This demonstration uses a controlled batch of three independent tool calls to verify concurrent execution.

## Tool Call ID Handling

Every tool result retains its corresponding `tool_call_id`.

This ensures that the LLM can associate each result with the correct tool request.

Example:

```python
return {
    "tool_call_id": tool_call_id,
    "role": "tool",
    "content": json.dumps(result)
}
```

The results are appended to the conversation using their original tool call IDs.

## Error Handling

The application handles four error scenarios.

### 1. Unknown Order ID

When an order does not exist, the executor returns an error.

Example:

```json
{
    "error": "Order 9999 not found"
}
```

### 2. Invalid Arguments

Handles missing or incorrect tool arguments.

Example:

```json
{
    "error": "Invalid arguments: get_order_status() got an unexpected keyword argument 'wrong_id'"
}
```

### 3. Unknown Tool

Handles tool names that are not registered in the application.

Example:

```json
{
    "error": "Unknown tool: delete_customer"
}
```

### 4. Invalid JSON Arguments

Handles malformed JSON supplied to a tool.

Example:

```json
{
    "error": "Invalid JSON arguments"
}
```

Errors are returned as tool results instead of terminating the application.

## Parallel Error Handling Demonstration

The application executes three operations concurrently:

- Retrieve order 1001.
- Retrieve nonexistent order 9999.
- Retrieve customer 5.

Example output:

```text
========== PARALLEL ERROR HANDLING ==========

Executing three tools in parallel, including an invalid order...

Tool result [error_order_1001]:
{"order_id": "1001", "customer_id": "5",
 "product": "Laptop", "status": "Shipped", "amount": 55000}

Error result:
{"error": "Order 9999 not found"}

Tool result [error_customer_5]:
{"customer_id": "5", "name": "John Smith",
 "email": "john@example.com"}
```

The failure of one tool does not prevent the other independent tools from completing.

## LLM Tool-Calling Loop

The project implements a reusable asynchronous tool-calling loop using `ask_llm()`.

### Workflow

1. Send the user request to the LLM.
2. Check whether the model requests tools.
3. Execute all requested independent tools concurrently.
4. Append tool results with matching `tool_call_id` values.
5. Send the results back to the LLM.
6. Continue until the model returns a normal text response.
7. Stop after the configured maximum number of rounds.

The maximum number of tool-calling rounds is configured as:

```python
MAX_ROUNDS = 5
```

Parallel tool execution is enabled using:

```python
parallel_tool_calls=True
```

The model can request multiple independent tools in the same response. Actual grouping depends on the model's tool-selection behaviour and provider support.

## LLM Parallel Tool-Call Verification

### Groq API Configuration

The live application was tested using the following configuration:

```env
OPENAI_BASE_URL=https://api.groq.com/openai/v1
MODEL_NAME=qwen/qwen3.8-27b
```

The API key is stored separately in `.env` and must never be committed to GitHub.

### Actual Live LLM Execution

User request:

```text
Status of orders 1001 and 1002 and customer 5
```

Actual output:

```text
========== LLM TOOL-CALLING DEMO ==========

USER: Status of orders 1001 and 1002 and customer 5

Tool calls in round 1: 3

Tool result [order 1001]:
{"order_id": "1001", "customer_id": "5",
 "product": "Laptop", "status": "Shipped", "amount": 55000}

Tool result [order 1002]:
{"order_id": "1002", "customer_id": "5",
 "product": "Wireless Mouse", "status": "Processing", "amount": 1500}

Tool result [customer 5]:
{"customer_id": "5", "name": "John Smith",
 "email": "john@example.com"}
```

The assistant successfully returned the information for both orders and the customer.

**Important:** This live execution demonstrates that the model requested all three independent tools in a single assistant response.

### Automated Parallel Tool-Call Verification

A mocked LLM response is used in the automated tests to verify that three tool calls can be returned together in a single response.

The test checks:

- Three tool calls are present in the same response.
- `parallel_tool_calls=True` is enabled.
- All three tool calls are processed.
- All three tool results are appended to the next LLM request.
- The original `tool_call_id` values are preserved.
- The tool results contain the expected order and customer information.
- The next LLM response returns final text.

This provides deterministic verification of the application's parallel tool-call handling without depending on live model behaviour.

## LLM Error Recovery

The application demonstrates error recovery through the LLM tool-calling workflow.

Example request:

```text
Please check order 9999 and tell me its status.
```

Tool result:

```json
{
    "error": "Order 9999 not found"
}
```

Example assistant response:

```text
I couldn't find any order with the ID 9999.

Could you double-check the order number
and provide the correct ID?
```

The LLM receives the error as a tool message and generates a user-friendly response.

### Four Error-Recovery Scenarios

The following four scenarios are tested:

| Error scenario | Tool error |
|---|---|
| Unknown order | Order 9999 not found |
| Invalid arguments | Incorrect or missing tool arguments |
| Unknown tool | Unknown tool: delete_customer |
| Invalid JSON | Invalid JSON arguments |

### Final Assistant Responses

The automated recovery tests verify these final responses:

**1. Unknown order**

```text
I could not find order 9999. Please check the order ID.
```

**2. Invalid arguments**

```text
The order lookup failed because a required argument was missing.
```

**3. Unknown tool**

```text
The requested tool is unavailable.
I cannot delete this customer.
```

**4. Invalid JSON**

```text
The tool arguments were incorrectly formatted.
Please try again.
```

### Automated End-to-End Error Recovery Tests

Four additional tests verify that the `ask_llm()` workflow correctly handles tool execution errors.

| Test | Description |
|---|---|
| `test_ask_llm_recovers_from_unknown_order` | Tests recovery from an unknown order. |
| `test_ask_llm_recovers_from_invalid_arguments` | Tests recovery from invalid tool arguments. |
| `test_ask_llm_recovers_from_unknown_tool` | Tests recovery when an unregistered tool is requested. |
| `test_ask_llm_recovers_from_invalid_json` | Tests recovery from malformed JSON arguments. |

Each test verifies:

- The tool execution error is returned as a structured JSON result.
- The original `tool_call_id` is preserved.
- The tool result is included in the next LLM request.
- The assistant returns a final text response.

The automated LLM responses are mocked so these tests run deterministically without requiring external API calls.

## Installation

### 1. Clone the Repository

```powershell
git clone https://github.com/kalyanasundar66/Week5_Day3_FirstHalf-Task-1-Parallel-Tools-and-Error-Handling.git
```

### 2. Navigate to the Project Directory

```powershell
cd Week5_Day3_FirstHalf-Task-1-Parallel-Tools-and-Error-Handling
```

### 3. Create a Virtual Environment

```powershell
python -m venv .venv
```

### 4. Activate the Virtual Environment

```powershell
.venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```powershell
python -m pip install -r requirements.txt
```

## Environment Configuration

Create a `.env` file in the project root directory using `.env.example` as a reference.

Configure the following variables:

```env
OPENAI_API_KEY=your_api_key
OPENAI_BASE_URL=https://api.groq.com/openai/v1
MODEL_NAME=qwen/qwen3.8-27b
```

The project uses an OpenAI-compatible API endpoint.

Never commit your actual API key or `.env` file to GitHub.

## Run the Application

Execute:

```powershell
python main.py
```

The application demonstrates:

1. Parallel execution of three independent tools.
2. Parallel execution with an unknown order.
3. Live LLM parallel tool calling.
4. LLM error recovery for an unknown order.

## Automated Testing

The project uses `pytest` and `pytest-asyncio` for automated testing.

### Run All Tests

```powershell
pytest -v
```

### Run Parallel Execution Tests

```powershell
pytest -v tests/test_parallel_execution.py
```

### Run Error-Handling Tests

```powershell
pytest -v tests/test_error_handling.py
```

### Display Error-Recovery Responses

```powershell
pytest -s -v tests/test_error_handling.py
```

The `-s` option displays the assistant responses printed during the tests.

## Test Coverage

### Error Handling Tests

| Test | Description |
|---|---|
| `test_unknown_order` | Handles nonexistent order IDs. |
| `test_invalid_arguments` | Handles incorrect tool arguments. |
| `test_unknown_tool` | Handles unregistered tools. |
| `test_invalid_json` | Handles malformed JSON. |
| `test_assistant_message_for_unknown_order` | Verifies friendly unknown-order message. |
| `test_assistant_message_for_invalid_arguments` | Verifies friendly invalid-argument message. |
| `test_assistant_message_for_unknown_tool` | Verifies friendly unknown-tool message. |
| `test_assistant_message_for_invalid_json` | Verifies friendly invalid-JSON message. |
| `test_ask_llm_recovers_from_unknown_order` | Tests end-to-end unknown-order recovery. |
| `test_ask_llm_recovers_from_invalid_arguments` | Tests end-to-end invalid-argument recovery. |
| `test_ask_llm_recovers_from_unknown_tool` | Tests end-to-end unknown-tool recovery. |
| `test_ask_llm_recovers_from_invalid_json` | Tests end-to-end malformed-JSON recovery. |

### Parallel Execution Tests

| Test | Description |
|---|---|
| `test_three_tools_execute_concurrently` | Verifies three tool results and matching IDs. |
| `test_tools_reach_execution_concurrently` | Verifies simultaneous tool execution. |
| `test_llm_requests_three_tools_in_one_round` | Verifies three tool calls in one LLM response and checks that all matching tool results reach the next LLM request. |

## Verified Test Results

The complete test suite was executed successfully.

Command:

```powershell
pytest -v
```

Latest verified output:

```text
collected 15 items

tests/test_error_handling.py::test_unknown_order PASSED
tests/test_error_handling.py::test_invalid_arguments PASSED
tests/test_error_handling.py::test_unknown_tool PASSED
tests/test_error_handling.py::test_invalid_json PASSED
tests/test_error_handling.py::test_assistant_message_for_unknown_order PASSED
tests/test_error_handling.py::test_assistant_message_for_invalid_arguments PASSED
tests/test_error_handling.py::test_assistant_message_for_unknown_tool PASSED
tests/test_error_handling.py::test_assistant_message_for_invalid_json PASSED
tests/test_error_handling.py::test_ask_llm_recovers_from_unknown_order PASSED
tests/test_error_handling.py::test_ask_llm_recovers_from_invalid_arguments PASSED
tests/test_error_handling.py::test_ask_llm_recovers_from_unknown_tool PASSED
tests/test_error_handling.py::test_ask_llm_recovers_from_invalid_json PASSED
tests/test_parallel_execution.py::test_three_tools_execute_concurrently PASSED
tests/test_parallel_execution.py::test_tools_reach_execution_concurrently PASSED
tests/test_parallel_execution.py::test_llm_requests_three_tools_in_one_round PASSED

========================
15 passed in 2.67s
========================
```

**All 15 automated tests passed.**

### Additional Verification

The following command checks for whitespace errors in Git changes:

```powershell
git diff --check
```

## Technologies Used

- Python 3.14.10
- asyncio
- asyncio.gather()
- asyncio.to_thread()
- OpenAI Python SDK
- Groq API
- Qwen model
- OpenAI-compatible LLM API
- python-dotenv
- pytest
- pytest-asyncio
- JSON
- Threading

## Key Concepts Learned

- Asynchronous Python programming.
- Concurrent tool execution.
- Parallel execution using `asyncio.gather()`.
- Running synchronous functions in worker threads.
- LLM function and tool calling.
- Parallel tool-call handling.
- Tool-call ID preservation.
- Structured error handling.
- Error recovery through LLM tool responses.
- Mocking asynchronous API responses.
- Automated testing with pytest.
- Testing concurrent execution.
- Preventing unlimited tool-calling loops.

## Author

**Kalyana Sundar**

GitHub: https://github.com/kalyanasundar66

Repository: https://github.com/kalyanasundar66/Week5_Day3_FirstHalf-Task-1-Parallel-Tools-and-Error-Handling

---

**Project:** Week 5 – Day 3 – First Half – Task 1

**Topic:** Parallel Tools and Error Handling

**Status:** Implementation complete; live parallel tool calling verified; 15 automated tests passed.