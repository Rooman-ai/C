Project summary
This repo is a Streamlit-based Document Q&A chatbot that accepts PDF or DOCX files (including embedded images), indexes both text and image-derived content, and answers user questions by retrieving relevant chunks from a combined text+image vector store and asking an LLM to produce the final answer.

        ┌─────────────┐
        │  User File  │
        └──────┬──────┘
               │
        ┌──────▼──────┐
        │ process_file│──► text + image_bytes
        └──────┬──────┘
               │
        ├─────► text → embedding
        │
        └─────► image_bytes → GPT-4o-mini → image_description → embedding
               │
        ┌──────▼──────┐
        │  FAISS DB   │
        └──────┬──────┘
               │
        ┌──────▼──────┐
        │   QA Chain  │
        └──────┬──────┘
               │
        ┌──────▼──────┐
        │   Response  │
        └─────────────┘

High-level flow (end-to-end):
1_User uploads a PDF or DOCX in the Streamlit UI
2_file_processing file extracts:
text chunks as langchain.docstore.document.Document objects (metadata includes page/paragraph).
image bytes (as raw bytes) with simple metadata indicating source page/index.
3_image bytes -> an LLM prompt and uses AzureChatOpenAI to generate a concise description/caption. Each caption is returned as a Document (so images become text documents).
4_splits long text pages into chunks,
concatenates text chunks + image-caption documents,
creates embeddings (Azure embeddings),
builds a FAISS vector store and retriever,
constructs a RetrievalQA chain (AzureChatOpenAI) using a custom prompt.
5_When the user asks a question, the retriever finds similar chunks from BOTH text and image-caption docs and the chain synthesizes the final answer.