import os
from dotenv import load_dotenv
from llama_index.core.tools import QueryEngineTool
from autogen import AssistantAgent, UserProxyAgent
from search_tool import SearchTool

def test_agent(api_key: str):
    """Test the agent with predefined questions."""
    search_tool_instance = SearchTool(api_key=api_key)

    # Create a tool for the agent
    search_tool = QueryEngineTool.from_defaults(
        query_engine=search_tool_instance.query_engine,
        name="search_documents",
        description="Search for documents about prompting techniques.",
    )

    # Load the prompt
    with open(os.path.join(os.path.dirname(__file__), "agent", "prompt.txt")) as f:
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

    # Create the user proxy agent (automated for testing)
    user_proxy = UserProxyAgent(
        name="user_proxy",
        is_termination_msg=lambda x: x.get("content", "") and x.get("content", "").rstrip().lower() == "bye",
        human_input_mode="NEVER",  # No human input for testing
        max_consecutive_auto_reply=1,
        function_map={
            search_tool.metadata.name: search_documents_wrapper
        }
    )

    # Test questions to validate the search tool functionality
    test_questions = [
        "What is chain-of-thought prompting?",
        "How does ReAct prompting work?", 
        "Explain self-consistency in prompting",
        "What's the difference between chain-of-thought and ReAct prompting?",
        "How does ReAct interact with external tools?",
        "What prompting technique helps with step-by-step problem solving?"
    ]

    print("Testing agent with predefined questions...")
    print("=" * 60)
    
    for i, question in enumerate(test_questions, 1):
        print(f"\nTest {i}/{len(test_questions)}: {question}")
        print("-" * 40)
        print(f"Question: {question}")
        
        try:
            # Start the conversation with the test question
            chat_result = user_proxy.initiate_chat(
                assistant,
                message=question,
            )
            
            # Extract the assistant's final answer from the chat history
            if hasattr(chat_result, 'chat_history') and chat_result.chat_history:
                # Get the last message from the assistant
                for msg in reversed(chat_result.chat_history):
                    if msg.get('name') == 'assistant' and 'content' in msg:
                        answer = msg['content']
                        if not answer.startswith("***** Suggested function call"):
                            print(f"Answer: {answer}")
                            break
            
            print("✅ Test completed successfully")
        except Exception as e:
            print(f"❌ Test failed: {e}")
        
        print("-" * 40)
    
    print(f"\nAll {len(test_questions)} tests completed!")

if __name__ == "__main__":
    load_dotenv()
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key or api_key == "YOUR_API_KEY":
        raise ValueError("Please set your OPENAI_API_KEY in the .env file.")
    test_agent(api_key=api_key)