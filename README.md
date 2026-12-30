# Parallel Tools and Error Handling

## Overview

This project demonstrates parallel tool execution, asynchronous programming, LLM tool calling, and error handling using Python, `asyncio`, and an OpenAI-compatible LLM API.

The application allows an LLM to request multiple independent tools in a single response, executes the requested tools concurrently, and returns their results using the corresponding `tool_call_id`.

It also handles tool execution failures without terminating the application and allows the LLM to interpret error results and generate appropriate user-friendly responses.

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
- Demonstrate live LLM error recovery for four error scenarios.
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

### Manual Parallel Execution Demonstration

The application first uses three manually prepared tool calls to demonstrate concurrent execution.

The manually prepared operations are:

1. Retrieve order 1001.
2. Retrieve order 1002.
3. Retrieve customer 5.

Actual terminal output:

```text
========== MANUAL PARALLEL TOOL EXECUTION ==========

Manual tool calls prepared: 3
Executing all three independent tools concurrently...
Tool result [parallel_order_1001]: {"order_id": "1001", "customer_id": "5", "product": "Laptop", "status": "Shipped", "amount": 55000}
Tool result [parallel_order_1002]: {"order_id": "1002", "customer_id": "5", "product": "Wireless Mouse", "status": "Processing", "amount": 1500}
Tool result [parallel_customer_5]: {"customer_id": "5", "name": "John Smith", "email": "john@example.com"}
```

This is a manually prepared demonstration, not an LLM-generated tool-call response.

The live LLM parallel tool-calling demonstration is documented separately below.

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

The results are appended to the conversation using their original tool-call IDs.

This is important when multiple tools are requested in the same assistant response because each result must be associated with its corresponding tool call.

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
    "error": "Invalid arguments: get_order_status() got an unexpected keyword argument 'wrong_field'"
}
```

### 3. Unknown Tool

Handles tool names that are not registered in the application.

Example:

```json
{
    "error": "Unknown tool: unknown_tool"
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

Errors are returned as structured tool results instead of terminating the application.

## Parallel Error Handling Demonstration

The application executes three operations concurrently:

- Retrieve order 1001.
- Retrieve nonexistent order 9999.
- Retrieve customer 5.

Actual terminal output:

```text
========== PARALLEL ERROR HANDLING ==========

Executing three tools in parallel, including an invalid order...
Tool result [error_order_1001]: {"order_id": "1001", "customer_id": "5", "product": "Laptop", "status": "Shipped", "amount": 55000}
Error result: {"error": "Order 9999 not found"}
Tool result [error_customer_5]: {"customer_id": "5", "name": "John Smith", "email": "john@example.com"}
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

The system prompt gives general instructions to identify independent information requests and request the necessary tools together.

It does not specify the exact three tool calls for the demonstration question.

The model decides which tools are needed based on the user's request.

## LLM Parallel Tool-Call Verification

### API Configuration

The live application was tested using the Groq API through the OpenAI-compatible Python SDK.

Configuration in `.env`:

```env
OPENAI_API_KEY=your_groq_api_key
OPENAI_BASE_URL=https://api.groq.com/openai/v1
MODEL_NAME=qwen/qwen3.8-27b
```

The actual API key is stored separately in `.env` and must never be committed to GitHub.

### Actual Live LLM Execution

User request:

```text
Status of orders 1001 and 1002 and customer 5
```

Actual terminal output from the successful live run:

```text
========== LLM TOOL-CALLING DEMO ==========

USER: Status of orders 1001 and 1002 and customer 5

Tool calls in round 1: 3
Tool result [jn7jb9m6t]: {"order_id": "1001", "customer_id": "5", "product": "Laptop", "status": "Shipped", "amount": 55000}
Tool result [b3s9gnrkn]: {"order_id": "1002", "customer_id": "5", "product": "Wireless Mouse", "status": "Processing", "amount": 1500}
Tool result [8924hgy8q]: {"customer_id": "5", "name": "John Smith", "email": "john@example.com"}

Assistant: Here's the information you requested:

**Order 1001**
- Customer: John Smith (ID 5)
- Product: Laptop
- Status: Shipped
- Amount: 55,000

**Order 1002**
- Customer: John Smith (ID 5)
- Product: Wireless Mouse
- Status: Processing
- Amount: 1,500

**Customer 5**
- Name: John Smith
- Email: john@example.com

Let me know if you need any further details!
```

The live model independently requested three tools in the same assistant response.

All three tool results were returned with their corresponding tool-call IDs, and the LLM generated a final response using the returned information.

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

The application demonstrates how the LLM can interpret tool execution errors and generate user-friendly responses.

Four controlled error scenarios are used to verify this behaviour.

### Error-Recovery Test Approach

The recovery demonstration:

1. Creates a controlled tool-call scenario.
2. Executes the tool using the existing tool executor.
3. Receives the structured error result.
4. Adds the error result to the conversation with the matching tool-call ID.
5. Sends the conversation to the live LLM.
6. Receives and displays the assistant's recovery response.

**Important:** These are deliberately injected tool-error scenarios. They test the LLM's ability to interpret and explain errors; they do not claim that the model independently generated every invalid tool call.

### 1. Unknown Order Recovery

User request:

```text
Please check order 9999.
```

Tool result:

```json
{
    "error": "Order 9999 not found"
}
```

Actual live assistant response:

```text
I’m sorry, but I couldn’t find an order with the ID 9999.

Could you please double-check the order number and provide it again? If you're unsure of the ID, you might also be able to look it up in your order history or confirmation email.
```

### 2. Invalid Arguments Recovery

User request:

```text
Please check the order status.
```

Tool result:

```json
{
    "error": "Invalid arguments: get_order_status() got an unexpected keyword argument 'wrong_field'"
}
```

Actual live assistant response:

```text
I apologize for the error in my previous attempt to check your order status. It seems there was an issue with the parameters I passed to the system.

To help me check your order status accurately, could you please provide your order number?
```

### 3. Unknown Tool Recovery

User request:

```text
Please perform the requested order operation.
```

Tool result:

```json
{
    "error": "Unknown tool: unknown_tool"
}
```

Actual live assistant response:

```text
I’m sorry, but I encountered an error while attempting to perform the order operation. The system returned an “Unknown tool” error, which typically means the specific operation or command wasn’t recognized.

To help me assist you correctly, could you please clarify:

1. What specific order operation you’d like to perform (e.g., cancel, modify, track, update shipping)?
2. Do you have any additional details, such as the order ID?

I don’t want to guess or invent any order or customer details—your confirmation will help me proceed accurately.
```

### 4. Invalid JSON Recovery

User request:

```text
Please check order 1001.
```

The executor receives deliberately malformed JSON arguments.

Tool result:

```json
{
    "error": "Invalid JSON arguments"
}
```

Actual live assistant response:

```text
It looks like there was a technical glitch when I tried to look up order 1001. This wasn't due to anything you did wrong—it was an internal error in my system.

Could you please try asking me to check order 1001 again?
```

### Invalid JSON Compatibility Handling

The provider validates JSON inside assistant tool-call messages.

Therefore, the invalid-JSON recovery demonstration uses valid placeholder arguments in the conversation's assistant tool-call message while passing the original malformed JSON directly to the local executor.

This allows the executor to produce the actual invalid-JSON error and the live LLM to receive that error as a tool result.

### LLM Error Recovery Fallback

The application includes `format_tool_error()` as a fallback for cases where the LLM recovery request fails.

When the LLM API successfully generates a response, its response is used.

If the LLM request fails, the application can use the fallback formatter to provide a friendly error message.

This avoids leaving the user without an explanation when the recovery API request cannot be completed.

## Automated End-to-End Error Recovery Tests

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

The live recovery demonstrations described above are separate from these mocked automated tests.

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

1. Manual parallel execution of three independent tools.
2. Parallel execution with an unknown order.
3. Live LLM parallel tool calling.
4. Live LLM recovery from an unknown order.
5. Live LLM recovery from invalid arguments.
6. Live LLM recovery from an unknown tool.
7. Live LLM recovery from invalid JSON.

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

### Display Test Output

```powershell
pytest -s -v tests/test_error_handling.py
```

The `-s` option displays output printed during test execution.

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

The complete test suite was executed successfully after the application changes.

Command:

```powershell
pytest -v
```

Latest verified output:

```text
platform win32 -- Python 3.14.10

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

======================== 15 passed in 3.66s ========================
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
- Handling malformed tool arguments.
- Provider compatibility considerations.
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

**Status:** Implementation complete; live parallel tool calling verified; four live LLM error-recovery demonstrations completed; 15 automated tests passed.