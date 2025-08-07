import os
from llama_index.core.tools import QueryEngineTool
from autogen import AssistantAgent, UserProxyAgent
from search_tool import SearchTool

STORAGE_DIR = "../data"
FASTTEXT_MODEL_PATH = "../models/cc.en.300.bin"

def run_agent(api_key: str):
    search_tool_instance = SearchTool(api_key=api_key)

    # Create a tool for the agent
    search_tool = QueryEngineTool.from_defaults(
        query_engine=search_tool_instance.query_engine,
        name="search_documents",
        description="Search for documents about prompting techniques.",
    )

    # Load the prompt
    with open(os.path.join(os.path.dirname(__file__), "prompt.txt")) as f:
        prompt = f.read()

    llm_config = {
        "functions": [
            {
                "name": search_tool.metadata.name,
                "description": search_tool.metadata.description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "input": {
                            "type": "string",
                            "description": "The query to search for."
                        }
                    },
                    "required": ["input"],
                }
            }
        ],
        "config_list": [
            {
                "model": "gpt-4",
                "api_key": api_key,
                "timeout": 20,
            }
        ],
    }

    # Create the assistant agent
    assistant = AssistantAgent(
        name="assistant",
        system_message=prompt,
        llm_config=llm_config,
    )

    # Create a wrapper function that returns string content
    def search_documents_wrapper(input: str) -> str:
        result = search_tool.call(input)
        content = str(result.content)
        
        # Log search retrieval information
        if hasattr(result, 'source_nodes') and result.source_nodes:
            print(f"🔍 Search retrieved {len(result.source_nodes)} document(s)")
        else:
            print(f"🔍 Search returned {len(content)} characters")
        
        return content

    # Create the user proxy agent
    user_proxy = UserProxyAgent(
        name="user_proxy",
        is_termination_msg=lambda x: x.get("content", "").rstrip().lower() == "bye",
        human_input_mode="ALWAYS",
        max_consecutive_auto_reply=1,
        function_map={
            search_tool.metadata.name: search_documents_wrapper
        }
    )

    # Start the conversation
    print("Agent is ready. Type your questions or 'bye' to exit.")
    user_proxy.initiate_chat(
        assistant,
        message=input("> "),
    )