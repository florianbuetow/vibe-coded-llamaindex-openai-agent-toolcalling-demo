import os
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex
from llama_index.embeddings.fastembed import FastEmbedEmbedding
from llama_index.core.settings import Settings

STORAGE_DIR = "./data"
DOCS_DIR = "./docs"
FASTTEXT_MODEL_PATH = "./models/cc.en.300.bin"

def reindex_documents():
    if not os.path.exists(STORAGE_DIR):
        os.makedirs(STORAGE_DIR)

    # Load documents from the docs directory
    reader = SimpleDirectoryReader(input_dir=DOCS_DIR, required_exts=[".txt", ".md"])
    documents = reader.load_data()

    if not documents:
        print(f"No .txt or .md files found in {DOCS_DIR}. No index was built.")
        return

    print(f"Found {len(documents)} files to index.")

    # Initialize FastText embedding model
    Settings.embed_model = FastEmbedEmbedding(model_path=FASTTEXT_MODEL_PATH)
    
    # Create a new index from the documents with FastText embeddings
    # Process and print each filename
    for i, doc in enumerate(documents):
        print(f"Processing file {i+1}/{len(documents)}... {doc.metadata.get('file_name', 'Unknown File')}")

    index = VectorStoreIndex.from_documents(documents)

    # Persist the index to disk
    index.storage_context.persist(persist_dir=STORAGE_DIR)
    print(f"Index rebuilt and saved to {STORAGE_DIR}")

    # Test queries
    print("\nRunning test queries...")
    from llama_index.core import StorageContext, load_index_from_storage
    Settings.llm = None
    
    storage_context = StorageContext.from_defaults(persist_dir=STORAGE_DIR)
    loaded_index = load_index_from_storage(storage_context)
    query_engine = loaded_index.as_query_engine()

    test_queries = [
        "What is chain-of-thought prompting?",
        "Explain ReAct prompting.",
        "What is self-consistency?"
    ]

    for i, query_text in enumerate(test_queries):
        print(f"\nQuery {i+1}: {query_text}")
        response = query_engine.query(query_text)
        print(f"Response: {response}")

    print("\nTest queries completed.")

if __name__ == "__main__":
    reindex_documents()