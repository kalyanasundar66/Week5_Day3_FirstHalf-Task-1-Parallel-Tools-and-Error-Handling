import asyncio
import json
import os

from openai import AsyncOpenAI
from dotenv import load_dotenv

from tools.order_tools import TOOLS
from services.tool_executor import execute_tools_parallel

load_dotenv()

client = AsyncOpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_BASE_URL")
)

MODEL = os.getenv("MODEL_NAME", "openai/gpt-oss-120b")

MAX_ROUNDS = 5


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
    "You are a helpful order support assistant. "

    "IMPORTANT PARALLEL TOOL INSTRUCTIONS: "

    "When the user asks about multiple orders and customer "
    "information in the same request, you MUST request all "
    "independent tools in a SINGLE assistant response. "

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

    question = (
        "Status of orders 1001 and 1002 and customer 5"
    )

    print("\nUSER:", question)

    await ask_llm(question)


if __name__ == "__main__":
    asyncio.run(run_main())