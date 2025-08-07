# 🤖 LlamaIndex + OpenAI Agent with Tool Calling Demo

**A vibe-coded experiment in AI agent architecture**

This project showcases a smart AI agent that can search through your documents and have intelligent conversations about them. Built with the modern AI stack: LlamaIndex for RAG (Retrieval-Augmented Generation), OpenAI GPT-4 for reasoning, AutoGen for agent orchestration, and FastText for lightning-fast local embeddings.

Perfect for exploring how agents can augment their knowledge by calling tools and searching through document collections in real-time.

## Architecture Overview

- **Vector Search**: Uses FastText embeddings for semantic document search (no LLM calls for retrieval)
- **Agent Conversations**: Uses OpenAI GPT-4 for natural language responses
- **Document Indexing**: Automatically builds search indices from text documents
- **Testing**: Includes automated test suite with real API calls

## Directory Structure

```
/Users/flo/projects/agent-tool-calling
├── Makefile
├── data/                           # Generated index files
│   ├── default__vector_store.json
│   ├── docstore.json
│   ├── graph_store.json
│   ├── image__vector_store.json
│   └── index_store.json
├── docs/                           # Source documents to index
│   ├── chain_of_thought.txt
│   ├── react.txt
│   └── self_consistency.txt
├── models/                         # FastText embedding model
│   └── cc.en.300.bin
├── pyproject.toml                  # Python dependencies
├── src/
│   ├── agent/
│   │   ├── __init__.py
│   │   ├── agent.py               # Main agent implementation
│   │   └── prompt.txt             # System prompt for agent
│   ├── main.py                    # Interactive CLI entry point
│   ├── reindex.py                 # Document indexing script
│   ├── search_tool.py             # Document search functionality
│   └── test_agent.py              # Automated test suite
└── uv.lock                        # Dependency lock file
```

## Prerequisites

1. Python 3.11+
2. OpenAI API key

## Setup

1. Copy the environment template and add your OpenAI API key:
   ```bash
   cp .env.template .env
   ```
   
2. Edit `.env` file and replace `YOUR_API_KEY` with your actual OpenAI API key:
   ```
   OPENAI_API_KEY=sk-your-actual-openai-api-key-here
   ```

## Make Commands

### `make init`
Installs dependencies using uv sync.

### `make download`
Downloads the FastText English model (cc.en.300.bin) required for embeddings. This is a ~7GB file that provides multilingual word vectors.

### `make index`
Runs the document indexing process:
- Reads all `.txt` and `.md` files from the `docs/` directory
- Generates FastText embeddings for each document
- Builds and persists a vector search index to the `data/` directory
- **Note**: This automatically rebuilds the index when you add new documents

### `make run`
Starts the interactive agent CLI where you can ask questions about the indexed documents.

### `make test`
Runs the automated test suite with 6 predefined questions to validate agent functionality. Shows:
- Each test question and the agent's response
- Search retrieval information (characters returned)
- Real OpenAI API calls for natural responses

### `make check`
Runs code linting and formatting with ruff.

### `make clean`
Removes Python cache files and bytecode.

## Adding Your Own Documents

1. Add `.txt` or `.md` files to the `docs/` directory
2. Run `make index` to rebuild the search index
3. Your documents will now be searchable by the agent

### Example Document Format

```txt
# docs/my_topic.txt
This is information about my topic. The agent will be able to search
and find this content when users ask related questions.

You can include multiple paragraphs and the indexer will process
the entire document for semantic search.
```

## How Indexing Works

The indexing process (`src/reindex.py`):

1. **Document Loading**: Scans the `docs/` directory for `.txt` and `.md` files
2. **Embedding Generation**: Uses FastText (cc.en.300.bin) to generate 300-dimensional vectors for document content
3. **Index Building**: Creates a LlamaIndex VectorStoreIndex for semantic search
4. **Persistence**: Saves the index to JSON files in the `data/` directory for fast loading

### Key Features:
- **Incremental**: Only rebuilds when you run `make index`
- **Local Embeddings**: Uses FastText locally (no API calls for embeddings)
- **Fast Retrieval**: Semantic search without LLM calls during search
- **Flexible**: Supports both `.txt` and `.md` file formats

## How the Agent Works

### Search Process:
1. User asks a question
2. Agent calls `search_documents` function
3. FastText embeddings find semantically similar documents
4. Retrieved content is passed to GPT-4 for natural language response

### Agent Components:
- **SearchTool**: Handles document retrieval using FastText embeddings
- **AutoGen**: Manages conversation flow between user and assistant
- **OpenAI GPT-4**: Generates natural language responses based on retrieved context

## Example Usage

```bash
# Set up the environment
make download  # Download FastText model (one-time)
make index     # Build document index
make run       # Start interactive agent

# In the interactive session:
> What is chain-of-thought prompting?
> How does ReAct interact with external tools?
> Explain self-consistency in prompting
```

## Testing

The test suite (`make test`) validates:
- Document retrieval functionality
- Real OpenAI API integration  
- Agent response quality
- Search logging and monitoring

Each test shows:
- 🔍 Search retrieval stats (characters returned)
- Question and Answer pairs
- ✅ Test completion status

## Demo Output

Here's what a successful `make test` looks like:

```bash
$ make test
uv sync
find . -type f -name "*.pyc" -delete
find . -type d -name "__pycache__" -delete
cd src && uv run python test_agent.py
Loading llama_index.core.storage.kvstore.simple_kvstore from ../data/docstore.json.
Loading llama_index.core.storage.kvstore.simple_kvstore from ../data/index_store.json.
Testing agent with predefined questions...

Test 1/6: What is chain-of-thought prompting?
----------------------------------------
🔍 Search returned 289 characters
Answer: Chain-of-thought prompting is a technique used in large language models, which prompts the model to explain its reasoning process in a step-by-step manner. This approach breaks down a complex problem into a series of intermediate steps, which can help guide the model to arrive at the correct answer more accurately.
✅ Test completed successfully

Test 2/6: How does ReAct prompting work?
----------------------------------------
🔍 Search returned 267 characters  
Answer: ReAct prompting is a unique method that combines reasoning and acting in a single framework. It encourages a model to generate both a reasoning trace and an action related to a particular task. The primary advantage is that it allows the model to interact with external tools and incorporate new information into its reasoning process.
✅ Test completed successfully

Test 3/6: Explain self-consistency in prompting
----------------------------------------
🔍 Search returned 280 characters
Answer: Self-consistency in prompting refers to a technique where various reasoning paths are exploited from a language model, and the answer that displays the most consistency is chosen. This method can help to improve the accuracy of the model's responses, especially in tasks that demand complex reasoning.
✅ Test completed successfully

All 6 tests completed!
```

The test suite demonstrates the agent successfully:
- 🔍 Retrieving relevant document content using FastText embeddings
- 🤖 Generating natural language responses with OpenAI GPT-4
- ✅ Completing all test questions with contextually accurate answers

## Technical Notes

- **No LLM calls for search**: FastText embeddings enable fast, local semantic search
- **LLM only for responses**: OpenAI GPT-4 is only used to generate natural language answers
- **Persistent indices**: Built indices are saved and reloaded for performance
- **Modular design**: Search, indexing, and agent components are separated for maintainability