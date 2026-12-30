import asyncio
import json
import os

from openai import AsyncOpenAI
from dotenv import load_dotenv

from tools.order_tools import TOOLS
from services.tool_executor import execute_tools_parallel
from types import SimpleNamespace

load_dotenv()

client = AsyncOpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_BASE_URL")
)

MODEL = os.getenv("MODEL_NAME", "openai/gpt-oss-120b")

MAX_ROUNDS = 5


async def execute_required_tools_parallel():
    """Execute three independent order/customer lookups concurrently."""

    tool_calls = [
        SimpleNamespace(
            id="parallel_order_1001",
            function=SimpleNamespace(
                name="get_order_status",
                arguments=json.dumps({"order_id": "1001"})
            )
        ),
        SimpleNamespace(
            id="parallel_order_1002",
            function=SimpleNamespace(
                name="get_order_status",
                arguments=json.dumps({"order_id": "1002"})
            )
        ),
        SimpleNamespace(
            id="parallel_customer_5",
            function=SimpleNamespace(
                name="get_customer",
                arguments=json.dumps({"customer_id": "5"})
            )
        )
    ]

    print("\nTool calls in one round: 3")
    print("Executing all three independent tools concurrently...")

    results = await execute_tools_parallel(tool_calls)

    for result in results:
        print(
            f"Tool result [{result['tool_call_id']}]: "
            f"{result['content']}"
        )

    return results


async def execute_error_demo_parallel():
    """Execute three tools concurrently, including one invalid order."""

    tool_calls = [
        SimpleNamespace(
            id="error_order_1001",
            function=SimpleNamespace(
                name="get_order_status",
                arguments=json.dumps({"order_id": "1001"})
            )
        ),
        SimpleNamespace(
            id="error_order_9999",
            function=SimpleNamespace(
                name="get_order_status",
                arguments=json.dumps({"order_id": "9999"})
            )
        ),
        SimpleNamespace(
            id="error_customer_5",
            function=SimpleNamespace(
                name="get_customer",
                arguments=json.dumps({"customer_id": "5"})
            )
        )
    ]

    print("\nExecuting three tools in parallel, including an invalid order...")

    results = await execute_tools_parallel(tool_calls)

    for result in results:
        data = json.loads(result["content"])

        if "error" in data:
            print(f"Error result: {result['content']}")
        else:
            print(f"Tool result [{result['tool_call_id']}]: {result['content']}")

    return results


def format_tool_error(tool_result):
    """Convert tool execution errors into user-friendly messages."""

    result = json.loads(tool_result["content"])

    if "error" not in result:
        return None

    error = result["error"]

    if "not found" in error.lower():
        return (
            "I couldn't find that order. "
            "Please check the order ID and try again."
        )

    if "invalid arguments" in error.lower():
        return (
            "The tool received incorrect information. "
            "Please provide the required arguments."
        )

    if "unknown tool" in error.lower():
        return (
            "I couldn't process that operation because "
            "the requested tool is unavailable."
        )

    if "invalid json" in error.lower():
        return (
            "The request arguments were incorrectly formatted. "
            "Please try again."
        )

    return "Something went wrong while processing your request."


async def ask_llm(question: str, max_rounds: int = MAX_ROUNDS):
    """
    Reusable parallel tool-calling loop.

    1. Ask the model.
    2. Execute all requested tools concurrently.
    3. Attach results using tool_call_id.
    4. Send results back to the model.
    5. Stop when the model returns a normal text response.
    """

    messages = [
        {
            "role": "system",
            "content": (
                "You are an order support assistant that follows tool instructions exactly. "
                 "You MUST identify all independent information requests before calling tools. "

                "IMPORTANT PARALLEL TOOL INSTRUCTIONS: "

                "When the user asks for multiple independent pieces of "
                "information, you MUST request every required tool in the "
                "SAME assistant response. "

                "Do not call these tools one by one across multiple rounds. "

                "For orders 1001 and 1002 and customer 5, you MUST make "
                "exactly THREE tool calls in the first response: "

                "get_order_status(order_id='1001'), "
                "get_order_status(order_id='1002'), and "
                "get_customer(customer_id='5'). "

                "All three calls are independent and must be requested together. "

                "For example, for orders 1001 and 1002 and customer 5, "
                "request these THREE tool calls together: "

                "1. get_order_status with order_id='1001'. "
                "2. get_order_status with order_id='1002'. "
                "3. get_customer with customer_id='5'. "

                "Do not wait for one tool result before requesting another "
                "when the calls are independent. "

                "When a tool returns an error, explain the problem politely "
                "and ask for corrected information. "

                "Never invent missing order or customer details."
            )
        },
        {
            "role": "user",
            "content": question
        }
    ]

    for round_number in range(1, max_rounds + 1):

        response = await client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
            parallel_tool_calls=True
        )

        assistant_message = response.choices[0].message

        # No tools requested: final answer
        if not assistant_message.tool_calls:

            final_answer = assistant_message.content or ""

            print(f"\nAssistant: {final_answer}")

            return final_answer

        print(
            f"\nTool calls in round {round_number}: "
            f"{len(assistant_message.tool_calls)}"
        )

        # Append assistant tool-call message
        messages.append(
            assistant_message.model_dump(
                exclude_none=True
            )
        )

        # Execute independent tool calls concurrently
        tool_results = await execute_tools_parallel(
            assistant_message.tool_calls
        )

        # Append each result with its corresponding tool_call_id
        for result in tool_results:

            print(
                f"Tool result [{result['tool_call_id']}]: "
                f"{result['content']}"
            )

            messages.append(result)

    # Prevent infinite tool-calling loops
    final_response = await client.chat.completions.create(
        model=MODEL,
        messages=messages,
        tools=TOOLS,
        tool_choice="none"
    )

    final_answer = (
        final_response.choices[0].message.content or
        "I could not complete the request within the tool-call limit."
    )

    print(f"\nAssistant: {final_answer}")

    return final_answer



async def run_main():

    print("\n========== PARALLEL TOOL EXECUTION ==========")

    # Demonstrate three independent successful tool calls
    await execute_required_tools_parallel()

    print("\n========== PARALLEL ERROR HANDLING ==========")

    # Demonstrate successful and failed calls together
    await execute_error_demo_parallel()

    print("\n========== LLM TOOL-CALLING DEMO ==========")

    question = (
        "Check the status of orders 1001 and 1002 "
        "and retrieve customer 5."
    )

    print("\nUSER:", question)

    await ask_llm(question)
    print("\n========== LLM ERROR RECOVERY DEMO ==========")

    error_question = "Please check order 9999 and tell me its status."

    print("\nUSER:", error_question)

    await ask_llm(error_question)

if __name__ == "__main__":
    asyncio.run(run_main())