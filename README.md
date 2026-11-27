# multi-pdf-rag
# Multi-PDF RAG Application using LangChain and Streamlit

A Retrieval-Augmented Generation (RAG) application that allows users to upload multiple PDF documents and ask questions across all uploaded documents simultaneously.

The application uses LangChain, OpenAI embeddings, FAISS vector search, and Streamlit to retrieve relevant information and generate answers with source citations.

## Features

- Upload multiple PDF documents simultaneously.
- Extract text from uploaded PDF files.
- Split documents into smaller chunks for efficient retrieval.
- Generate embeddings using OpenAI.
- Store all document embeddings in a single FAISS vector database.
- Maintain the vector store in Streamlit session state.
- Ask questions across all uploaded documents.
- Generate answers using an OpenAI language model.
- Display source references for answers, including:
  - PDF filename
  - Page number
- Display the total number of chunks indexed after processing.

## Technology Stack

- **Python** – Programming language
- **LangChain** – RAG application framework
- **Streamlit** – Web application interface
- **OpenAI** – Language model and embeddings
- **FAISS** – Vector database for similarity search
- **PyPDF** – PDF text extraction
- **python-dotenv** – Environment variable management

## Project Structure

```text
Multi-PDF-RAG/
│
├── pdf-rag-app.py
├── README.md
├── requirements.txt
├── .env
├── .gitignore
└── venv/
```

Note: `.env` and `venv/` should not be committed to GitHub.

## Prerequisites

- Python 3.10 or later
- OpenAI API key
- Git
- VS Code or another Python editor

## Installation and Setup

### 1. Clone the repository

```bash
git clone <your-github-repository-url>
cd multi-pdf-rag
```

### 2. Create a virtual environment

```bash
python3 -m venv venv
```

### 3. Activate the virtual environment

For macOS/Linux:

```bash
source venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure the OpenAI API key

Create a `.env` file in the project root directory.

Add your API key:

```env
OPENAI_API_KEY=your_openai_api_key
```

Replace the placeholder with your actual OpenAI API key.

**Important:** Never commit your `.env` file or expose your API key publicly.

### 6. Run the application

```bash
streamlit run pdf-rag-app.py
```

The application will open in your browser, usually at:

```text
http://localhost:8501
```

## How to Use

1. Launch the Streamlit application.
2. Upload multiple PDF documents using the file uploader.
3. Build the vector database by processing the uploaded PDFs.
4. Wait for document chunking and embedding to finish.
5. Check the total number of indexed chunks.
6. Enter a question in the chat interface.
7. View the generated answer.
8. Verify the answer using the displayed PDF filename and page number.

## Example Use Cases

- Ask questions across multiple research papers.
- Search information across business reports.
- Retrieve answers from technical documentation.
- Query multiple educational materials.
- Extract information from multiple PDF manuals.

## Security

- API keys are loaded from environment variables.
- The `.env` file should be excluded from version control.
- Do not upload private API keys or confidential documents to a public repository.

## Future Enhancements

- Support additional document formats such as DOCX and TXT.
- Add conversation history.
- Allow users to download answers and source references.
- Persist FAISS indexes for reuse between sessions.
- Improve retrieval using metadata filtering and reranking.

## Author

Developed as a hands-on project to learn LangChain, Retrieval-Augmented Generation (RAG), vector databases, embeddings, and Streamlit application development.