
import os
import tempfile

import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


# --------------------------------------------------
# 1. APP CONFIGURATION
# --------------------------------------------------

load_dotenv(override=True)

st.set_page_config(
    page_title="Multi-PDF RAG Assistant",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Multi-PDF RAG Assistant")
st.write("Upload multiple PDFs and ask questions across all of them.")

api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    st.error(
        "OPENAI_API_KEY was not found. "
        "Please add it to your .env file."
    )
    st.stop()


# --------------------------------------------------
# 2. INITIALIZE SESSION STATE
# --------------------------------------------------

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "chunk_count" not in st.session_state:
    st.session_state.chunk_count = 0


# --------------------------------------------------
# 3. UPLOAD MULTIPLE PDF FILES
# --------------------------------------------------

st.header("Step 1: Upload your PDFs")

uploaded_files = st.file_uploader(
    "Choose one or more PDF files",
    type=["pdf"],
    accept_multiple_files=True
)


# --------------------------------------------------
# 4. LOAD, CHUNK, EMBED AND INDEX THE PDFS
# --------------------------------------------------

if st.button("Build Knowledge Base", type="primary"):

    if not uploaded_files:
        st.warning("Please upload at least one PDF.")
    else:

        all_documents = []

        try:
            with st.spinner("Reading your PDF files..."):

                for uploaded_file in uploaded_files:

                    # Save uploaded PDF temporarily.
                    temp_path = None

                    try:
                        with tempfile.NamedTemporaryFile(
                            delete=False,
                            suffix=".pdf"
                        ) as temp_file:

                            temp_file.write(uploaded_file.getvalue())
                            temp_path = temp_file.name

                        # Load the PDF one page at a time.
                        loader = PyPDFLoader(temp_path)
                        pdf_documents = loader.load()

                        # Store filename and readable page number.
                        for document in pdf_documents:

                            document.metadata["file_name"] = (
                                uploaded_file.name
                            )

                            # PyPDFLoader page metadata starts at zero.
                            document.metadata["page_number"] = (
                                int(document.metadata.get("page", 0)) + 1
                            )

                        all_documents.extend(pdf_documents)

                    finally:
                        if temp_path and os.path.exists(temp_path):
                            os.remove(temp_path)

            # Remove empty pages.
            all_documents = [
                doc for doc in all_documents
                if doc.page_content.strip()
            ]

            if not all_documents:
                st.error(
                    "No readable text was found in the uploaded PDFs."
                )
                st.stop()

            with st.spinner("Splitting documents into chunks..."):

                text_splitter = RecursiveCharacterTextSplitter(
                    chunk_size=1000,
                    chunk_overlap=150
                )

                chunks = text_splitter.split_documents(all_documents)

            if not chunks:
                st.error("No text chunks were created.")
                st.stop()

            with st.spinner("Creating embeddings and building FAISS..."):

                embeddings = OpenAIEmbeddings(
                    model="text-embedding-3-small"
                )

                # All PDFs go into ONE FAISS vector store.
                vector_store = FAISS.from_documents(
                    documents=chunks,
                    embedding=embeddings
                )

                # Keep the vector store in Streamlit session state.
                st.session_state.vector_store = vector_store
                st.session_state.chunk_count = len(chunks)

            st.success("Knowledge base created successfully!")

            st.metric(
                label="Total chunks indexed",
                value=len(chunks)
            )

            st.write(
                f"Successfully indexed {len(uploaded_files)} PDF file(s)."
            )

        except Exception as error:
            st.error(f"Something went wrong: {error}")


# --------------------------------------------------
# 5. ASK QUESTIONS ACROSS ALL UPLOADED PDFS
# --------------------------------------------------

st.divider()
st.header("Step 2: Ask a question")

if st.session_state.vector_store is None:

    st.info("Upload your PDFs and build the knowledge base first.")

else:

    st.success(
        f"Knowledge base is ready: "
        f"{st.session_state.chunk_count} chunks indexed."
    )

    question = st.text_input(
        "Enter your question",
        placeholder="Example: What are the main findings in these documents?"
    )

    if st.button("Get Answer"):

        if not question.strip():
            st.warning("Please enter a question.")

        else:

            try:
                with st.spinner("Searching documents and generating an answer..."):

                    # Retrieve relevant chunks from the combined FAISS store.
                    retrieved_docs = (
                        st.session_state.vector_store.similarity_search(
                            question,
                            k=5
                        )
                    )

                    if not retrieved_docs:
                        st.warning("No relevant information was found.")

                    else:

                        # Include filename and page with each context chunk.
                        context_parts = []

                        for index, doc in enumerate(retrieved_docs, start=1):

                            file_name = doc.metadata.get(
                                "file_name", "Unknown file"
                            )

                            page_number = doc.metadata.get(
                                "page_number", "Unknown"
                            )

                            context_parts.append(
                                f"""
                                SOURCE {index}
                                File: {file_name}
                                Page: {page_number}

                                Content:
                                {doc.page_content}
                                """
                            )

                        context = "\n\n".join(context_parts)

                        # Ask the LLM to answer only from retrieved context.
                        prompt = f"""
                        You are a helpful assistant that answers questions
                        using the provided PDF document excerpts.

                        Rules:
                        1. Answer using only the supplied context.
                        2. Do not invent facts or references.
                        3. If the context does not contain the answer,
                           clearly say that the uploaded documents do not
                           provide enough information.
                        4. Add citations in this format:
                           [filename, page N]
                        5. Cite the relevant source for each important claim.

                        Context:
                        {context}

                        User question:
                        {question}

                        Answer:
                        """

                        llm = ChatOpenAI(
                            model="gpt-4o-mini",
                            temperature=0
                        )

                        response = llm.invoke(prompt)

                st.subheader("Answer")
                st.markdown(response.content)

                # Show sources independently of the model's answer.
                st.subheader("Sources retrieved")

                seen_sources = set()

                for doc in retrieved_docs:

                    file_name = doc.metadata.get(
                        "file_name", "Unknown file"
                    )

                    page_number = doc.metadata.get(
                        "page_number", "Unknown"
                    )

                    source_key = (file_name, page_number)

                    if source_key not in seen_sources:

                        seen_sources.add(source_key)

                        with st.expander(
                            f"📄 {file_name} — Page {page_number}"
                        ):
                            st.write(doc.page_content)

            except Exception as error:
                st.error(f"Question answering failed: {error}")
