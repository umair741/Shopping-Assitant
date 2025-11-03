import os
from langchain_community.document_loaders import CSVLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
import os
from langchain_community.document_loaders import CSVLoader
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import Chroma


EMBEDDING_MODEL = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
DATA_PATH = "data"

def load_all_csvs():
    
    documents = []

    for file_name in os.listdir(DATA_PATH):
        if file_name.endswith(".csv"):
            file_path = os.path.join(DATA_PATH, file_name)
            loader = CSVLoader(file_path=file_path)
            docs = loader.load()
            documents.extend(docs)
    
    return documents


def chunk_documents(documents, chunk_size=200, chunk_overlap=20):
   
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size,chunk_overlap=chunk_overlap)

    chunks = text_splitter.split_documents(documents)
    print(f"✅ Total chunks created: {len(chunks)}")

    if chunks:
        print(f"🔹 Sample chunk: {chunks[0].page_content[:120]}...")
    return chunks

if __name__ == "__main__":
    documents = load_all_csvs()
    chunked_docs = chunk_documents(documents, chunk_size=200, chunk_overlap=20)
