## Gemini RAG Chat — Chat with Your Documents
A simple Retrieval-Augmented Generation (RAG) chatbot built with Streamlit that allows users to upload documents and ask questions about their content. The app uses Google Gemini models for responses and FAISS for semantic search over the document.

## Features
- Upload PDF, DOCX, or TXT files.
- Extracts text from documents automatically.
- Splits text into chunks for better retrieval.
- Generates embeddings using Gemini.
- Stores vectors locally with FAISS.
- Chat interface powered by Streamlit.
- Choose between Gemini 2.5 Flash and Pro models.
- Answers based only on document context.

## How It Works
- Upload a document from the sidebar.
- The app extracts text from the file.
- Text is split into overlapping chunks.
- Gemini embedding model converts chunks into vectors.
- Vectors are stored in a FAISS index.
- When a question is asked, relevant chunks are retrieved.
- Gemini generates an answer using only that context.

## Tech Stack
- Streamlit - Web interface.
- LangChain - RAG pipeline.
- Google Gemini API - LLM + Embeddings.
- FAISS - Vector database.
- PyPDF - PDF text extraction.
