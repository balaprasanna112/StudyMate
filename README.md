# StudyMate
An AI-powered PDF Study Assistant built with Python, LangChain, LangGraph, and CrewAI. It uses Retrieval-Augmented Generation (RAG) to answer questions from uploaded documents, generate interactive quizzes, and create structured study guides, with LangSmith for monitoring and tracing.

# 🎓 StudyMate – AI-Powered Intelligent Study Assistant

> 🚀 **Upload your study materials. 💬 Ask questions. 🧠 Generate quizzes. 📚 Create intelligent study guides.**

StudyMate is an **AI-powered learning assistant** designed to transform static PDF learning materials into an interactive learning experience. 📖 It allows students to upload academic documents, ask questions in natural language, generate topic-based quizzes, and create structured study guides using a multi-agent AI workflow.

By combining **Retrieval-Augmented Generation (RAG), hybrid document retrieval, Large Language Models (LLMs), workflow orchestration, and multi-agent collaboration**, StudyMate makes learning materials easier to understand, explore, and revise. ✨

---

## ✨ Key Features

### 📄 1. Intelligent PDF Processing

StudyMate converts uploaded PDF documents into searchable knowledge sources. 🔍 It extracts document text, divides large content into smaller chunks, generates vector embeddings, and stores them in ChromaDB. This prepares the uploaded materials for efficient information retrieval.

### 💬 2. Context-Aware Question Answering

Students can ask questions about their uploaded documents using natural language. 💭 StudyMate retrieves relevant PDF content using semantic and keyword-based search, then provides the retrieved context to Google's Gemini LLM to generate an answer. This helps students understand topics without manually searching through lengthy textbooks.

### 🧠 3. Intelligent Quiz Generation

StudyMate transforms uploaded learning materials into topic-based quizzes. 📝 It retrieves relevant document sections, uses Gemini to generate structured questions, and applies Pydantic validation to check the generated output structure. This helps students test their understanding using their own learning materials.

### 📚 4. Multi-Agent Study Guide Generation

StudyMate uses **CrewAI** to coordinate three specialized AI agents that work together to prepare structured study guides. 🤝 The Researcher Agent identifies and organizes relevant information, the Writer Agent converts the findings into a structured study guide, and the Reviewer Agent reviews the generated content.

**🔄 Sequential Agent Workflow:**

`🔍 Researcher → ✍️ Writer → 📝 Reviewer → 📚 Final Study Guide`

🧠 Gemini acts as the language model powering the CrewAI agents, while CrewAI manages their roles, tasks, and execution order.

### 🤖 5. Smart Assistant – Intent-Based Routing

The Smart Assistant allows users to request different operations through natural-language messages. 💬 LangGraph identifies whether the user wants Question Answering, Quiz Generation, or Study Guide Generation and routes the request to the appropriate workflow. It can also handle greetings and unclear requests through dedicated workflow nodes.

### 📊 6. AI Workflow Observability

StudyMate includes LangSmith integration for AI workflow tracing and observability. 📈 It helps developers inspect execution behavior and investigate issues in retrieval and generation. Successful trace capture depends on the configured environment and should be verified.

---

## 🛠️ Technology Stack

StudyMate combines Python-based development with modern AI frameworks and tools. ⚙️

| Technology | Purpose |
|---|---|
| 🐍 **Python** | Core programming language used to develop the application and AI workflows. |
| 🎈 **Streamlit** | Builds the interactive user interface for PDF uploads, questions, quizzes, and study guides. |
| 🦜 **LangChain** | Supports document processing, text splitting, embeddings, retrieval, and LLM integration. |
| 🔀 **LangGraph** | Manages Smart Assistant state, intent classification, and conditional workflow routing. |
| 👥 **CrewAI** | Coordinates the Researcher, Writer, and Reviewer agents for study guide generation. |
| 💎 **Google Gemini** | Generates answers, quiz questions, and CrewAI agent outputs. |
| 🤗 **Hugging Face** | Provides the embedding model used to convert document text into vector representations. |
| 🗄️ **ChromaDB** | Stores and retrieves document chunks and their vector embeddings. |
| 📐 **Pydantic** | Validates structured quiz output. |
| 📊 **LangSmith** | Provides AI workflow tracing and observability integration. |

---

## 🧠 Important AI Concepts Used

### 1. 🔎 Retrieval-Augmented Generation (RAG)

RAG combines information retrieval with LLM generation. Instead of relying only on the model's pretrained knowledge, StudyMate first retrieves relevant information from uploaded PDF documents and provides it as context to Gemini. This helps generate answers grounded in the user's learning materials.

### 2. ✂️ Text Chunking

Text chunking divides large PDF documents into smaller sections called chunks. Processing smaller sections makes document indexing and information retrieval more manageable. Each chunk can be searched independently to find relevant content.

### 3. 🧮 Embeddings

Embeddings convert text into numerical vector representations. These vectors capture semantic information about the text, allowing the application to identify document chunks that are conceptually related to a user's question.

### 4. 🗄️ ChromaDB – Vector Database

ChromaDB stores document chunks along with their vector embeddings. When a user submits a query, the application searches the stored vectors to find content that is semantically similar to the query.

### 5. 🔍 Semantic Search

Semantic search identifies content based on meaning rather than requiring exact keyword matches. For example, a question about *artificial intelligence* may retrieve a document section discussing *machine learning* if the concepts are related.

### 6. 🔤 BM25-Style Keyword Scoring

Keyword-based retrieval identifies document sections by matching important words in the query with words in the document. StudyMate uses BM25-style scoring to complement semantic search and help retrieve content containing relevant terms.

### 7. 🔗 Hybrid Retrieval

Hybrid retrieval combines semantic search and keyword-based scoring. This helps the application find information through both conceptual similarity and matching terms, improving the range of potentially relevant results.

### 8. 🎯 CrossEncoder Reranking

CrossEncoder reranking is an optional retrieval improvement. It evaluates the relationship between a query and retrieved document chunks and can reorder the results so that more relevant content appears first.

### 9. 💎 Large Language Model (LLM)

A Large Language Model is an AI model trained to understand and generate human language. StudyMate uses Google's Gemini to generate answers, create quiz questions, and power the CrewAI agents.

### 10. 📐 Pydantic Validation

Pydantic validates data against a defined structure. In StudyMate, it helps check whether generated quiz content follows the expected output format before the application uses it.

### 11. 🔀 LangGraph – Workflow Orchestration

LangGraph is used to build the Smart Assistant workflow. It maintains workflow state, classifies user intent, and uses conditional routing to decide which feature should handle a request.

### 12. 👥 CrewAI – Multi-Agent Orchestration

CrewAI coordinates multiple specialized AI agents. In StudyMate, the Researcher, Writer, and Reviewer agents execute sequentially to produce a structured study guide. Gemini provides the language-generation capability used by these agents.

### 13. 📊 LangSmith – Observability

LangSmith helps developers trace and inspect AI application execution. It can be used to investigate model calls, workflow behavior, and potential problems in the retrieval and generation process.

---

## 🏗️ System Architecture

StudyMate follows a modular architecture that separates document processing, retrieval, workflow orchestration, and AI generation. 🧩

The application provides two ways to access its main functionalities:

- 🎛️ **Dedicated Feature Interfaces:** Users can directly select Question Answering, Quiz Generation, or Study Guide Generation from the application.
- 🤖 **Smart Assistant:** Users can enter a natural-language request, and LangGraph identifies the intent and routes it to the appropriate feature.

Both access methods use the same feature modules and document retrieval functionality. The Smart Assistant adds an intelligent routing layer rather than creating separate implementations of the features.

### 🗺️ Complete StudyMate Architecture Diagram

The following architecture illustrates the complete execution flow, from PDF upload and document processing to retrieval, AI generation, and final result display.

![StudyMate Complete System Architecture](assets/studymate-architecture.webp)

### 🔍 Understanding the Architecture

**📄 1. PDF Processing – `document.py`**

When a user uploads a PDF, the document-processing module extracts its text and divides it into smaller chunks. Hugging Face embeddings convert these chunks into vector representations, which are stored in ChromaDB for future retrieval.

**🔎 2. Document Retrieval – `search_documents()`**

When a user requests an answer, quiz, or study guide, the corresponding feature module calls the shared document retrieval function. It combines semantic search and BM25-style keyword scoring, applies optional CrossEncoder reranking, and returns relevant PDF context.

**💬 3. Question Answering – `qa.py`**

The Q&A module receives the user's question and retrieves relevant document content. It sends the question along with the retrieved context to Gemini, which generates the final answer for display in Streamlit.

**🧠 4. Quiz Generation – `quiz.py`**

The Quiz module retrieves relevant PDF content and provides it to Gemini for question generation. Pydantic validates the structured quiz output before it is returned to the application.

**📚 5. Study Guide – `study_guide.py`**

The Study Guide module retrieves relevant PDF context and starts the CrewAI sequential workflow. The Researcher organizes information, the Writer prepares the study guide, and the Reviewer checks the generated content. Gemini powers the agents' language-generation tasks.

**🔀 6. Smart Assistant – `workflow.py`**

The Smart Assistant uses LangGraph to classify the user's intent and select the appropriate workflow. Based on the request, it invokes the Q&A, Quiz, or Study Guide functionality. It can also route greetings and unclear requests to the corresponding handling nodes.

**📊 7. LangSmith – Observability**

LangSmith is integrated separately from the main feature execution flow. Its purpose is to help trace and inspect AI workflow activity, rather than generate answers or retrieve PDF content.

---

## ⚙️ How StudyMate Works – Step by Step

### Step 1: 📤 Upload PDF

The user uploads an academic PDF through the Streamlit interface. The uploaded document is passed to the document-processing module for extraction and preparation.

### Step 2: 📄 Extract and Process Text

The application extracts text from the PDF and divides it into smaller chunks. This makes the document easier to index and search.

### Step 3: 🧠 Generate Embeddings

The Hugging Face embedding model converts each text chunk into a numerical vector representation. These vectors help the application identify semantically related content.

### Step 4: 🗄️ Store Document Information

The document chunks and their embeddings are stored in ChromaDB. This creates a searchable collection of the uploaded learning materials.

### Step 5: 🔎 Retrieve Relevant Information

When the user submits a request, the feature module calls `search_documents()`. The retrieval process combines semantic search and BM25-style keyword scoring, merges the results, and optionally applies CrossEncoder reranking.

**🎯 Result:** The application obtains relevant PDF context for the requested task.

### Step 6: 🤖 Generate the Requested Output

Based on the requested feature:

- 💬 **Q&A:** Gemini generates an answer using the question and retrieved PDF context.
- 🧠 **Quiz:** Gemini generates structured quiz questions, and Pydantic validates the output.
- 📚 **Study Guide:** CrewAI coordinates the Researcher, Writer, and Reviewer agents, powered by Gemini, to prepare the final study guide.

### Step 7: 🎈 Display the Result

The generated answer, quiz, or study guide is returned to the Streamlit interface and displayed to the user.

---

## 🔀 Two Ways to Access StudyMate Features

### 🎛️ Dedicated Feature Interfaces

Users can directly select a feature from the Streamlit application. Each feature interface invokes its corresponding module:

- `qa.py` – Question Answering.
- `quiz.py` – Quiz Generation.
- `study_guide.py` – Study Guide Generation.

This approach allows users to directly access the functionality they need.

### 🤖 Smart Assistant – LangGraph Routing

The Smart Assistant provides a conversational way to access the same features.

1. 💬 The user enters a natural-language request.
2. 🧠 LangGraph identifies the user's intent.
3. 🔀 Conditional routing selects the appropriate workflow.
4. ⚙️ The selected node invokes the corresponding feature module.
5. 📦 The generated result is returned to Streamlit.

If the request is unclear, the workflow can route it to clarification instead of selecting a feature.

---

## 📚 Multi-Agent Workflow – Study Guide Generation

The Study Guide feature uses CrewAI to coordinate three specialized agents. Each agent has a separate responsibility in the content-generation process.

| Agent | Role | What it does |
|---|---|---|
| 🔍 Researcher | Information Research | Organizes relevant information retrieved from the uploaded PDF. |
| ✍️ Writer | Content Creation | Converts research findings into a structured study guide. |
| 📝 Reviewer | Content Review | Reviews the generated guide for relevance and unsupported information. |

### 🔄 Sequential Execution

```text
📚 Study Guide Request
          ↓
📄 Document Retrieval
          ↓
📚 Relevant PDF Context
          ↓
👥 CrewAI Workflow
          ↓
🔍 Researcher Agent
          ↓
✍️ Writer Agent
          ↓
📝 Reviewer Agent
          ↓
📖 Final Study Guide
          ↓
🎈 Streamlit Display
```

CrewAI manages the agents and their task sequence, while Gemini provides the language-generation capability. This separates **agent orchestration** from **language generation**.

---

## 📁 Project Structure

The project follows a modular Python structure, with separate files for document processing, AI generation, and workflow orchestration. 🧩

```text
StudyMate/
│
├── app.py                 # 🎈 Streamlit application
├── config.py              # ⚙️ Application configuration
├── document.py            # 📄 PDF processing and retrieval
├── qa.py                  # 💬 Question answering functionality
├── quiz.py                # 🧠 Quiz generation functionality
├── study_guide.py         # 👥 CrewAI study guide workflow
├── workflow.py            # 🔀 LangGraph Smart Assistant workflow
│
├── tests/
│   └── test_flows.py      # 🧪 Workflow tests
│
├── requirements.txt       # 📦 Python dependencies
├── .env                   # 🔐 Environment variables (local only)
├── .gitignore             # 🚫 Git ignored files
└── README.md              # 📖 Project documentation
```

---

## 🚀 Installation and Setup

Follow these steps to run StudyMate locally. 💻

### 📌 Prerequisites

Make sure the following are installed:

- 🐍 Python 3.10 or a compatible version required by the dependencies.
- 🌿 Git.
- 🔑 Google Gemini API key.
- 💻 VS Code or another code editor.

### 1. 📥 Clone the Repository

```bash
git clone https://github.com/balaprasanna112/StudyMate.git
cd StudyMate
```

### 2. 🐍 Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment on Windows:

```powershell
.venv\Scripts\activate
```

### 3. 📦 Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. 🔐 Configure Environment Variables

Create a `.env` file in the project root and add the required API credentials.

Example:

```env
GEMINI_API_KEY=your_gemini_api_key

LANGSMITH_API_KEY=your_langsmith_api_key
LANGCHAIN_TRACING_V2=true
LANGCHAIN_PROJECT=StudyMate
```

⚠️ Use the exact environment-variable names expected by your `config.py` and LangSmith configuration. Never upload real API keys or secrets to GitHub.

### 5. ▶️ Run the Application

```bash
python -m streamlit run app.py
```

Open the local URL displayed in your terminal, usually:

```text
http://localhost:8501
```

🎉 StudyMate is now ready to run locally!

---

## 🧪 Testing

StudyMate includes a test module for checking application flows. Run the tests using:

```bash
pytest
```

---

## 🎯 What This Project Demonstrates

Building StudyMate demonstrates the practical integration of modern Generative AI technologies and concepts. 🚀

- 🔎 Retrieval-Augmented Generation (RAG).
- 📄 PDF document ingestion and preprocessing.
- ✂️ Text chunking and vector embeddings.
- 🧠 Semantic search and hybrid retrieval.
- 🗄️ Vector database integration using ChromaDB.
- 💬 Context-aware LLM question answering.
- 📝 Structured quiz generation and validation using Pydantic.
- 🔀 Intent classification and conditional routing using LangGraph.
- 👥 Multi-agent orchestration using CrewAI.
- 📊 AI workflow tracing integration using LangSmith.
- 🧩 Modular Python application development.

---

## 🔮 Future Enhancements

Some possible improvements to make StudyMate more powerful include:

- 📊 Improve retrieval quality through systematic evaluation.
- 🧪 Add a larger evaluation dataset for RAG performance.
- 📈 Improve LangSmith tracing and monitoring.
- 📚 Support additional document formats.
- 🎯 Add quiz difficulty levels and performance tracking.
- 💾 Add persistent user sessions and document management.
- ☁️ Deploy the application for public access.

---

## 👨‍💻 Author

**Bala Prasanna M J**

🎓 Electronics and Communication Engineering Graduate

💻 Interests: Generative AI | Python | Agentic AI | RAG | AI Application Development

🐙 GitHub: [@balaprasanna112](https://github.com/balaprasanna112)
    
