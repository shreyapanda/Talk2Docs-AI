# Talk2Docs AI

Conversational Document Intelligence Platform

## Overview

Talk2Docs AI is an advanced AI-powered system that enables users to interact with documents through natural language. The platform supports document summarization, keyword extraction, intelligent visualization, dictionary lookup, and context-aware question answering using a Retrieval-Augmented Generation (RAG) pipeline.

## Features

* Document upload and parsing (PDF, DOCX, TXT)
* AI-based summarization and content generation
* Keyword extraction and word cloud visualization
* Smart visual representations (flowcharts, mind maps, concept graphs)
* Dictionary integration using Free Dictionary API
* Identification of difficult words within documents
* Context-aware conversational document querying (RAG)

## Technology Stack

* Frontend: Streamlit
* Backend: Python
* LLM: Groq API
* NLP: YAKE
* Document Parsing: PyPDF2, python-docx
* RAG Framework: LangChain
* Embeddings: HuggingFace
* Vector Database: FAISS
* Visualization: WordCloud, Matplotlib, NetworkX, Pyvis
* External API: Free Dictionary API

## System Workflow

1. User uploads or inputs text
2. Text is extracted and preprocessed
3. Content is split into chunks
4. Embeddings are generated
5. Stored in FAISS vector database
6. User queries retrieve relevant chunks
7. Groq LLM generates context-aware responses

## Setup Instructions

```bash
git clone https://github.com/your-username/Talk2Docs-AI.git
cd Talk2Docs-AI
pip install -r requirements.txt
streamlit run app.py
```

## Environment Variables

Create a `.env` file and add:
GROQ_API_KEY

## Future Enhancements

* Multi-level summarization
* Resume analysis system
* Voice interaction
* Multi-document comparison

## Author

Shreya Pandey
