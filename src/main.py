import os
from dotenv import load_dotenv
from agent.agent import run_agent

if __name__ == "__main__":
    load_dotenv()
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key or api_key == "YOUR_API_KEY":
        raise ValueError("Please set your OPENAI_API_KEY in the .env file.")
    run_agent(api_key=api_key)
