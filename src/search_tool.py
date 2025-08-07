from llama_index.core import StorageContext, load_index_from_storage
from llama_index.core.settings import Settings
from llama_index.embeddings.fastembed import FastEmbedEmbedding
from llama_index.llms.openai import OpenAI

STORAGE_DIR = "../data"
FASTTEXT_MODEL_PATH = "../models/cc.en.300.bin"

class SearchTool:
    def __init__(self, api_key: str = None):
        # Initialize FastText embedding model
        Settings.embed_model = FastEmbedEmbedding(model_path=FASTTEXT_MODEL_PATH)
        
        # Set LLM based on whether API key is provided
        if api_key:
            Settings.llm = OpenAI(api_key=api_key, model="gpt-4")
        else:
            Settings.llm = None

        # Load the pre-built index
        storage_context = StorageContext.from_defaults(persist_dir=STORAGE_DIR)
        self.index = load_index_from_storage(storage_context)
        self.query_engine = self.index.as_query_engine()

    def search_documents(self, query: str) -> str:
        """Searches for documents about prompting techniques."""
        response = self.query_engine.query(query)
        return str(response)
