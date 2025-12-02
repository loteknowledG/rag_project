# rag_app.py
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.core import StorageContext, load_index_from_storage
import os
import chainlit as cl

# ------------------ CONFIG ------------------
# Best free embedding model (Dec 2025)
Settings.embed_model = HuggingFaceEmbedding(
    model_name="BAAI/bge-small-en-v1.5"
)

# Change this to whatever model you pulled in Ollama
Settings.llm = llm = Ollama(model="gemma2:2b", request_timeout=120.0)

# Ollama(model="llama3.1", request_timeout=360.0)

DATA_DIR = "./data"
INDEX_DIR = "./index_storage"

# ------------------ BUILD OR LOAD INDEX ------------------
def build_or_load_index():
    if os.path.exists(INDEX_DIR):
        print("Loading existing index...")
        storage_context = StorageContext.from_defaults(persist_dir=INDEX_DIR)
        index = load_index_from_storage(storage_context)
    else:
        print("No index found → building new one from ./data folder...")
        if not os.path.exists(DATA_DIR):
            os.makedirs(DATA_DIR)
        documents = SimpleDirectoryReader(DATA_DIR, recursive=True).load_data()
        if len(documents) == 0:
            print("Warning: No documents found in ./data – add some files and restart!")
        index = VectorStoreIndex.from_documents(documents)
        index.storage_context.persist(persist_dir=INDEX_DIR)
        print(f"Index created with {len(documents)} chunks")
    return index

# Build/load the index once at startup
index = build_or_load_index()
query_engine = index.as_query_engine(similarity_top_k=5)

# ------------------ CHAINLIT UI ------------------
@cl.on_chat_start
async def start():
    await cl.Message(content="RAG bot is ready! Ask anything about the files in your ./data folder.").send()

@cl.on_message
async def main(message: cl.Message):
    response = query_engine.query(message.content)
    # In your main function, after response = query_engine.query(message.content)
    if hasattr(response, 'async_response_gen'):
        # Newer LlamaIndex — use streaming
        async for token in response.async_response_gen():
            await cl.aastream(token, parent=message)
    else:
        # Older LlamaIndex — use sync response
        await cl.Message(content=str(response)).send()
        # Stream the answer
        msg = cl.Message(content="")
        await msg.send()

        async for token in response.async_response_gen():
            await msg.stream_token(token)
        await msg.update()

    # Show sources (optional but nice)
    if response.source_nodes:
        sources = "\n\nSources:\n"
        for node in response.source_nodes[:4]:
            file_name = node.node.metadata.get("file_name", "Unknown")
            sources += f"• {file_name}\n"
        await cl.Message(content=sources).send()