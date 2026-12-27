
import os
import tempfile

import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings
)
from langchain_community.vectorstores import FAISS


# ----------------------------------
# 1. Load API Key
# ----------------------------------

load_dotenv()

API_KEY = os.getenv("GOOGLE_API_KEY")

if not API_KEY:
    st.error("Gemini API key not found. Check your .env file.")
    st.stop()


# ----------------------------------
# 2. Initialize Gemini
# ----------------------------------

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=API_KEY,
    temperature=0.2
)

embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
    google_api_key=API_KEY
)


# ----------------------------------
# 3. Streamlit Interface
# ----------------------------------

st.set_page_config(
    page_title="PDF AI Assistant",
    page_icon="📚"
)

st.title("📚 PDF Question Answering Assistant")

st.write(
    "Upload a PDF and ask questions about its contents."
)


# ----------------------------------
# 4. Upload PDF
# ----------------------------------

uploaded_file = st.file_uploader(
    "Upload your PDF document",
    type=["pdf"]
)


# ----------------------------------
# 5. Process PDF
# ----------------------------------

if uploaded_file is not None:

    if st.button("Process PDF"):

        with st.spinner("Reading and processing PDF..."):

            temp_path = None

            try:
                # Save uploaded PDF temporarily

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".pdf"
                ) as temp_file:

                    temp_file.write(uploaded_file.getvalue())
                    temp_path = temp_file.name

                # Extract PDF text

                loader = PyPDFLoader(temp_path)

                documents = loader.load()

                if not documents:
                    st.error("No pages found in PDF.")
                    st.stop()

                # Remove empty pages

                documents = [
                    doc for doc in documents
                    if doc.page_content.strip()
                ]

                if not documents:
                    st.error(
                        "No readable text found in this PDF."
                    )
                    st.stop()

                # Split text into chunks

                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=1000,
                    chunk_overlap=200
                )

                chunks = splitter.split_documents(documents)

                # Generate embeddings and store in FAISS

                vectorstore = FAISS.from_documents(
                    chunks,
                    embeddings
                )

                # Store in Streamlit session

                st.session_state.vectorstore = vectorstore
                st.session_state.pdf_name = uploaded_file.name

                st.success("PDF processed successfully!")

                st.write("Total pages:", len(documents))
                st.write("Total text chunks:", len(chunks))

            except Exception as e:
                st.error(f"Error processing PDF: {e}")

            finally:
                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)


# ----------------------------------
# 6. Ask Questions
# ----------------------------------

if "vectorstore" in st.session_state:

    st.subheader("Ask a Question")

    question = st.text_input(
        "Enter your question:"
    )

    if st.button("Get Answer"):

        if question.strip():

            with st.spinner("Searching your PDF..."):

                try:
                    # Retrieve relevant chunks

                    relevant_docs = (
                        st.session_state.vectorstore
                        .similarity_search(
                            question,
                            k=4
                        )
                    )

                    if not relevant_docs:
                        st.warning(
                            "No relevant information found."
                        )

                    else:

                        # Prepare retrieved context

                        context = "\n\n".join(
                            doc.page_content
                            for doc in relevant_docs
                        )

                        # Create prompt

                        prompt = f"""
You are a helpful company document assistant.

Answer the question using ONLY the
information provided in the context below.

If the answer is not available in the
context, clearly say:

"The answer was not found in the
provided PDF document."

Do not make up information.

Context:
{context}

Question:
{question}

Provide a clear and simple answer.
"""

                        # Generate answer using Gemini

                        response = llm.invoke(prompt)

                        st.subheader("Answer")

                        st.write(response.content)

                        # Display sources

                        st.subheader("Sources")

                        seen_sources = set()

                        for doc in relevant_docs:

                            page = (
                                doc.metadata.get("page", 0) + 1
                            )

                            source = (
                                doc.metadata.get(
                                    "source",
                                    st.session_state.pdf_name
                                )
                            )

                            source_key = (source, page)

                            if source_key not in seen_sources:

                                seen_sources.add(source_key)

                                st.write(
                                    f"📄 {source} — Page {page}"
                                )

                                with st.expander(
                                    f"View source text - Page {page}"
                                ):
                                    st.write(doc.page_content)

                except Exception as e:
                    st.error(f"Error generating answer: {e}")

        else:
            st.warning("Please enter a question.")
