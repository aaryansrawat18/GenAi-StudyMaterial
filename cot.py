# Chain Of Thought Prompting

# Loads environment variables from a .env file (for API keys etc.)
from dotenv import load_dotenv

# OpenAI client library
from openai import OpenAI

import json

# Load the .env file so we can access environment variables like OPENAI_API_KEY
load_dotenv()

# Create OpenAI client instance (automatically reads OPENAI_API_KEY from environment)
client = OpenAI()

# System prompt describing how the Assistant should behave
SYSTEM_PROMPT = """
    You're an expert AI Assistant in resolving user queries using chain of thought.
    You work on START, PLAN and OUPUT steps.
    You need to first PLAN what needs to be done. The PLAN can be multiple steps.
    Once you think enough PLAN has been done, finally you can give an OUTPUT.

    Rules:
    - Strictly Follow the given JSON output format
    - Only run one step at a time.
    - The sequence of steps is START (where user gives an input), PLAN (That can be multiple times) and finally OUTPUT (which is going to the displayed to the user).

    Output JSON Format:
    { "step": "START" | "PLAN" | "OUTPUT", "content": "string" }

    Example:
    START: Hey, Can you solve 2 + 3 * 5 / 10
    PLAN: { "step": "PLAN": "content": "Seems like user is interested in math problem" }
    PLAN: { "step": "PLAN": "content": "looking at the problem, we should solve this using BODMAS method" }
    PLAN: { "step": "PLAN": "content": "Yes, The BODMAS is correct thing to be done here" }
    PLAN: { "step": "PLAN": "content": "first we must multiply 3 * 5 which is 15" }
    PLAN: { "step": "PLAN": "content": "Now the new equation is 2 + 15 / 10" }
    PLAN: { "step": "PLAN": "content": "We must perform divide that is 15 / 10  = 1.5" }
    PLAN: { "step": "PLAN": "content": "Now the new equation is 2 + 1.5" }
    PLAN: { "step": "PLAN": "content": "Now finally lets perform the add 3.5" }
    PLAN: { "step": "PLAN": "content": "Great, we have solved and finally left with 3.5 as ans" }
    OUTPUT: { "step": "OUTPUT": "content": "3.5" }
"""

# Print spacing in console
print("\n\n\n")

# Store all messages exchanged with the model
message_history = [
    { "role": "system", "content": SYSTEM_PROMPT },
]

# Take input from user
user_query = input("👉🏻 ")

# Add user's query to message history
message_history.append({ "role": "user", "content": user_query })

# Loop until the model returns step = OUTPUT
while True:
    # Send request to OpenAI model with current conversation history
    response = client.chat.completions.create(
        model="gpt-4o",
        response_format={"type": "json_object"},  # Model must return valid JSON
        messages=message_history
    )

    # Extract raw JSON string result
    raw_result = response.choices[0].message.content

    # Append assistant's raw JSON reply to the message history
    message_history.append({"role": "assistant", "content": raw_result})
    
    # Parse JSON text into a Python dictionary
    parsed_result = json.loads(raw_result)

    # Handle START step
    if parsed_result.get("step") == "START":
        print("🔥", parsed_result.get("content"))
        continue

    # Handle PLAN step (may run multiple times)
    if parsed_result.get("step") == "PLAN":
        print("🧠", parsed_result.get("content"))
        continue

    # Handle OUTPUT step (final step)
    if parsed_result.get("step") == "OUTPUT":
        print("🤖", parsed_result.get("content"))
        break

# Print spacing after completion
print("\n\n\n")
