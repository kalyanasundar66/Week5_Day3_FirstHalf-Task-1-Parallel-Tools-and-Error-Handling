import asyncio
import os

from dotenv import load_dotenv
from openai import AsyncOpenAI

load_dotenv()

client = AsyncOpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_BASE_URL")
)


async def test():

    try:
        response = await client.chat.completions.create(
            model=os.getenv("MODEL_NAME"),
            messages=[
                {
                    "role": "user",
                    "content": "Say API connection successful."
                }
            ]
        )

        print(response.choices[0].message.content)

    except Exception as e:
        print(type(e).__name__, e)


asyncio.run(test())