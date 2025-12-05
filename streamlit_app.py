import streamlit as st
import os
import time
from pypdf import PdfReader
from docx import Document

from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

def get_pdf_text(pdf_docs):
    text = ""
    pdf_reader = PdfReader(pdf_docs)
    for page in pdf_reader.pages:
        text += page.extract_text()
    return text

def get_docx_text(file):
    doc = Document(file)
    full_text = []
    for para in doc.paragraphs:
        full_text.append(para.text)
    return '\n'.join(full_text)

def get_txt_text(file):
    content = file.read()
    try:
        return str(content, "utf-8")
    except UnicodeDecodeError:
        try:
            return str(content, "latin-1")
        except:
            return str(content, "utf-8", errors="ignore")

def process_file(uploaded_file):
    """Router to handle different file types"""
    if uploaded_file.type == "application/pdf":
        return get_pdf_text(uploaded_file)
    elif uploaded_file.type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
        return get_docx_text(uploaded_file)
    elif uploaded_file.type == "text/plain":
        return get_txt_text(uploaded_file)
    return ""

def create_vector_store(text_content, api_key):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )
    chunks = text_splitter.split_text(text_content)

    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/text-embedding-004", 
        google_api_key=api_key
    )

    vector_store = None
    
    batch_size = 5 
    
    progress_bar = st.progress(0, text="Embedding document... 0%")
    
    try:
        total_chunks = len(chunks)
        for i in range(0, total_chunks, batch_size):
            batch_chunks = chunks[i : i + batch_size]
            
            success = False
            for attempt in range(5):
                try:
                    if vector_store is None:
                        vector_store = FAISS.from_texts(texts=batch_chunks, embedding=embeddings)
                    else:
                        vector_store.add_texts(texts=batch_chunks)
                    success = True
                    break 
                except Exception as e:
                    if "429" in str(e):
                        if "PerDay" in str(e):
                             st.error("Error: You have hit your DAILY quota limit for the Gemini API. Please try again tomorrow or use a different API key.")
                             raise e

                        wait_time = 10 * (attempt + 1)
                        time.sleep(wait_time)
                    else:
                        raise e
            
            if not success:
                st.error("Failed to process a batch due to persistent rate limits. Please try again later.")
                break

            progress = min((i + batch_size) / total_chunks, 1.0)
            progress_bar.progress(progress, text=f"Embedding document... {int(progress * 100)}%")
            
            time.sleep(2) 
            
        progress_bar.empty()
        return vector_store
        
    except Exception as e:
        progress_bar.empty()
        raise e

st.set_page_config(page_title="Gemini RAG Chat", layout="wide")

with st.sidebar:    
    st.subheader('Enter Gemini API Key')
    gemini_api_key = st.text_input("", type="password", key="api_key", label_visibility="collapsed")
    
    st.subheader('Select Chat Model')
    selected_model = st.selectbox(
        '', 
        ['gemini-2.5-flash', 'gemini-2.5-pro'], 
        key="model_select", label_visibility="collapsed"
    )

    st.subheader("Upload Document")
    uploaded_file = st.file_uploader(
        "",
        type=["pdf", "docx", "txt"],
        help="Scanned documents are not supported yet!",
        label_visibility="collapsed"
    )
    
    if st.button("Process Document"):
        if not gemini_api_key:
            st.error("Please provide an API Key first.")
        elif not uploaded_file:
            st.error("Please upload a file.")
        else:
            with st.spinner("Processing... Splitting text and creating Embeddings..."):
                try:
                    raw_text = process_file(uploaded_file)
                    
                    vector_store = create_vector_store(raw_text, gemini_api_key)
                    
                    if vector_store:
                        st.session_state.vector_store = vector_store
                        st.success("Done! You can now ask questions about the file.")
                except Exception as e:
                    st.error(f"Error processing file: {e}")

    if st.button("Clear Chat History"):
        st.session_state.messages = []

st.title("💬 Chat with your Document")

if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Upload a document in the sidebar to get started!"}
    ]

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

if prompt := st.chat_input("Ask a question about your document..."):
    
    if not gemini_api_key:
        st.info("Please add your Gemini API key in the sidebar.")
        st.stop()

    if "vector_store" not in st.session_state:
        st.warning("Please upload and process a document first.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)

    try:
        llm = ChatGoogleGenerativeAI(
            google_api_key=gemini_api_key,
            model=selected_model,
            temperature=0.7
        )

        template = """You are a helpful assistant. Answer the question based ONLY on the following context:
        
        {context}
        
        Question: {question}
        """
        prompt_template = ChatPromptTemplate.from_template(template)
        output_parser = StrOutputParser()

        retriever = st.session_state.vector_store.as_retriever(search_kwargs={"k": 5})
        
        def format_docs(docs):
            return "\n\n".join(doc.page_content for doc in docs)

        rag_chain = (
            {"context": retriever | format_docs, "question": RunnablePassthrough()}
            | prompt_template
            | llm
            | output_parser
        )

        with st.chat_message("assistant"):
            with st.spinner("Analyzing document..."):
                response = rag_chain.invoke(prompt)
                st.write(response)

        st.session_state.messages.append({"role": "assistant", "content": response})

    except Exception as e:
        st.error(f"An error occurred: {e}")