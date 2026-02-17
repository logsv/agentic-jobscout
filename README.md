# JobScout: AI-Powered Job Search Agent

JobScout is an autonomous agent that automates the process of searching for and applying to jobs. It leverages local and cloud-based large language models (LLMs) to score job postings based on your resume, generate tailored cover letters, and track your applications.

## Quick Start

```bash
# 1. Install Ollama and pull a model
curl -fsSL https://ollama.ai/install.sh | sh
ollama serve
ollama pull llama3.2:latest

# 2. Install JobScout
git clone <repository-url>
cd jobscout
uv sync

# 3. Run the interactive chat CLI
CONTROLLER_MODEL=llama3.2:latest PARSER_MODEL=llama3.2:latest LETTER_MODEL=llama3.2:latest \
uv run python -m jobscout.chat_cli --resume /path/to/your/resume.pdf
```

## Features

- **Multi-Source Job Scraping:** Fetches job postings from popular platforms like Greenhouse, Lever, Ashby, RemoteOK, and Remotive.
- **AI-Powered Job Scoring:** Uses sentence transformers to score jobs based on their relevance to your resume and skills, ensuring you focus on the best opportunities.
- **Local LLM Support:** Run everything locally with Ollama for privacy and cost-effectiveness.
- **Resume OCR & Parsing:** Extract and parse resumes from PDFs, images, and text files using OCR and LLM-based structured extraction.
- **Intelligent Caching:** Smart caching system to avoid expensive re-processing of resumes and other data.
- **Automated Cover Letter Generation:** Generates personalized cover letters for your top job matches using local or cloud LLMs.
- **Application Tracking:** Keeps track of your job applications in a local database.
- **Notion Integration:** Syncs your shortlisted jobs and applications to a Notion database for easy management.
- **Gmail Integration:** Watches your Gmail inbox for application confirmation emails and automatically updates the application status.
- **Flexible Configuration:** Easy model switching and configuration management without code changes.
- **Command-Line Interface:** Easy-to-use CLI for running job searches and managing your applications.

## How It Works

JobScout follows a simple yet powerful workflow:

1.  **Parse Resume:** Extract and parse your resume using OCR (if needed) and local LLM for structured data extraction.
2.  **Scrape:** Scrape job postings from the sources you configure (e.g., Greenhouse, Lever).
3.  **Filter & Score:** Filter scraped jobs based on your criteria and score them against your resume and skills using sentence transformers.
4.  **Shortlist:** The top-scoring jobs are shortlisted for further action.
5.  **Generate Cover Letters:** For shortlisted jobs, generate personalized cover letters using local or cloud LLMs.
6.  **Sync & Track:** Save shortlisted jobs and generated cover letters to a local database and optionally sync to Notion.
7.  **Watch for Confirmations:** Monitor your Gmail inbox for application confirmation emails and update application status.

```mermaid
graph TD
    A[Start] --> B{Parse Resume};
    B --> C{Scrape Jobs};
    C --> D{Filter & Score};
    D --> E{Shortlist};
    E --> F{Generate Cover Letters};
    F --> G{Save to DB};
    G --> H{Sync to Notion};
    A --> I{Watch Gmail};
    I --> G;
```

## Installation

1.  **Clone the repository:**

    ```bash
    git clone https://github.com/your-username/jobscout.git
    cd jobscout
    ```

2.  **Install dependencies using uv:**

    ```bash
    uv sync --extra dev
    ```

## Configuration

1.  **Create a `.env` file:**

    Copy the `.env.example` file to `.env` and configure your settings.

    ```bash
    cp .env.example .env
    ```

2.  **Core Configuration Options:**

    ### LLM Provider Settings
    -   `LLM_PROVIDER`: Choose between `ollama`, `openai`, `claude`, or `stub` (default: `ollama`)
    -   `OPENAI_API_KEY`: Your OpenAI API key (if using OpenAI)
    -   `ANTHROPIC_API_KEY`: Your Anthropic API key (if using Claude)

    ### Ollama Configuration (Recommended for Local Usage)
    -   `OLLAMA_BASE_URL`: Ollama server URL (default: `http://localhost:11434`)
    -   `LETTER_MODEL`: Model for cover letter generation (default: `llama3.1:8b-instruct-q4_K_M`)
    -   `PARSER_MODEL`: Model for resume parsing (default: `qwen2.5:3b-instruct`)
    -   `OLLAMA_EMBEDDING_MODEL`: Model for embeddings (default: `all-minilm`)
    -   `USE_OLLAMA_EMBEDDINGS`: Set to `true` to use Ollama for embeddings

    ### Database & Integrations
    -   `DATABASE_URL`: Database connection string (default: `sqlite:///jobscout.db`)
    -   `NOTION_TOKEN`: Your Notion API token for syncing
    -   `NOTION_DB_ID`: The ID of your Notion database
    -   `GOOGLE_CLIENT_SECRET_PATH`: Path to your Google OAuth credentials JSON file
    -   `GOOGLE_TOKEN_PATH`: Path to store your Google OAuth token

    ### Caching & Performance
    -   `CACHE_DIR`: Directory for caching parsed resumes and other data (default: `.cache`)
    -   `CACHE_ENABLED`: Enable/disable caching (default: `true`)
    -   `CACHE_MAX_AGE_DAYS`: Maximum age for cached data (default: `30`)

## Ollama Setup (Recommended for Privacy & Cost-Effectiveness)

Ollama provides local LLM inference, offering privacy and no per-request costs. JobScout is optimized for Ollama usage.

1.  **Install and start Ollama:**

    ```bash
    # Install Ollama (visit https://ollama.ai for platform-specific instructions)
    curl -fsSL https://ollama.ai/install.sh | sh
    
    # Start Ollama service
    ollama serve
    ```

2.  **Pull the required models:**

    ```bash
    # Quick start with llama3.2 (lighter model, good for testing)
    ollama pull llama3.2:latest
    
    # Or use higher performance models (if you have sufficient resources)
    ollama pull llama3.1:8b-instruct
    ollama pull qwen2.5:3b-instruct
    
    # For embeddings (optional, enables local embeddings)
    ollama pull all-minilm
    ```

3.  **Configure your environment for Ollama:**

    ```bash
    # Quick start configuration (using llama3.2 for all tasks)
    export CONTROLLER_MODEL=llama3.2:latest
    export PARSER_MODEL=llama3.2:latest  
    export LETTER_MODEL=llama3.2:latest
    
    # Or use specialized models for better performance
    export CONTROLLER_MODEL=llama3.1:8b-instruct
    export PARSER_MODEL=qwen2.5:3b-instruct
    export LETTER_MODEL=llama3.1:8b-instruct
    
    # Optional: Use Ollama for embeddings too
    export USE_OLLAMA_EMBEDDINGS=true
    export OLLAMA_EMBEDDING_MODEL=all-minilm
    ```

### Model Selection Tips

- **High-performance setup**: Use `llama3.1:70b-instruct-q4_K_M` and `qwen2.5:14b-instruct` if you have sufficient VRAM
- **Lightweight setup**: Use `llama3.2:3b-instruct-q4_K_M` and `qwen2.5:1.5b-instruct` for lower resource usage
- **Easy model switching**: Change models anytime by updating environment variables - no code changes needed!

## Usage

JobScout provides two main interfaces: an interactive chat CLI for conversational job searching and a command-line tool for automated batch processing.

### Interactive Chat CLI (Recommended)

The chat CLI provides an intelligent conversational interface where you can interact with JobScout to find jobs, generate cover letters, and manage your applications.

**Basic usage:**

```bash
# Make sure you have the correct models available in Ollama
CONTROLLER_MODEL=llama3.2:latest PARSER_MODEL=llama3.2:latest LETTER_MODEL=llama3.2:latest \
uv run python -m jobscout.chat_cli --resume /path/to/your/resume.pdf
```

**With initial prompt:**

```bash
CONTROLLER_MODEL=llama3.2:latest PARSER_MODEL=llama3.2:latest LETTER_MODEL=llama3.2:latest \
uv run python -m jobscout.chat_cli --resume /path/to/your/resume.pdf --prompt "Find EM roles in APAC, prefer YC companies"
```

#### Important: Model Configuration

You **must** set the model environment variables to match your available Ollama models. To check what models you have:

```bash
# Check available models in Ollama
curl -s http://localhost:11434/api/tags | jq '.models[].name'
```

Common model configurations:

```bash
# If you have llama3.2:latest (recommended for testing)
export CONTROLLER_MODEL=llama3.2:latest
export PARSER_MODEL=llama3.2:latest  
export LETTER_MODEL=llama3.2:latest

# If you have llama3.1 models (better performance)
export CONTROLLER_MODEL=llama3.1:8b-instruct
export PARSER_MODEL=llama3.1:8b-instruct
export LETTER_MODEL=llama3.1:8b-instruct
```

#### Chat CLI Commands

Once in the chat interface, you can use natural language commands:

- `"Find Python engineering jobs in Singapore"`
- `"List 10 jobs"`
- `"Show me YC company jobs"`
- `"Generate cover letter for the first job"`
- `"Set my location to India"`
- `"Add FastAPI to my skills"`
- `"Show current search settings"`

### Batch Processing CLI

For automated job searching and processing:

**Basic job search:**

```bash
uv run python -m jobscout.run --query "python django" --skills "Python,Django,PostgreSQL"
```

**With resume parsing and cover letter generation:**

```bash
uv run python -m jobscout.run \
  --query "senior python developer" \
  --skills "Python,Django,FastAPI,AWS" \
  --resume-path /path/to/resume.pdf \
  --generate-letters
```

### Model Switching

Switch models easily without code changes:

```bash
# Use high-performance models (if available)
LETTER_MODEL=llama3.1:70b-instruct PARSER_MODEL=qwen2.5:14b-instruct \
uv run python -m jobscout.chat_cli --resume resume.pdf

# Use lightweight models  
LETTER_MODEL=llama3.2:3b-instruct PARSER_MODEL=llama3.2:3b-instruct \
uv run python -m jobscout.chat_cli --resume resume.pdf
```

### Resume Format Support

JobScout supports multiple resume formats:

- **PDF files**: `.pdf` (recommended)
- **Text files**: `.txt` (for testing)
- **Image files**: `.png`, `.jpg` (with OCR)

### Troubleshooting

**Error: "404 Client Error: Not Found for url: http://localhost:11434/api/generate"**

This means the specified model is not available in Ollama. Check available models and update your environment variables:

```bash
# Check what models you have
ollama list

# Pull a model if needed
ollama pull llama3.2:latest

# Use the correct model name
PARSER_MODEL=llama3.2:latest uv run python -m jobscout.chat_cli --resume resume.pdf
```

## Key Features in Detail

### Resume OCR & Parsing
- **Multi-format support**: Handles PDF, images (PNG, JPG), and text files
- **OCR pipeline**: Automatic text extraction with fallbacks (digital extraction → ocrmypdf → pytesseract)  
- **LLM-based parsing**: Converts unstructured resume text to structured JSON using local models
- **Smart caching**: Avoids expensive re-processing with file-based caching and hash validation

### Local LLM Integration
- **Ollama-first design**: Optimized for local inference with privacy and cost benefits
- **Model specialization**: Different models for different tasks (instruction-following vs structured output)
- **Flexible fallbacks**: Graceful degradation from Ollama → cloud LLMs → template fallbacks
- **Easy model switching**: Change models via environment variables without code changes

### Intelligent Workflow
- **Resume-aware scoring**: Job matching based on parsed resume data and skills
- **Personalized cover letters**: Generated using actual resume achievements and job requirements
- **Application tracking**: Complete pipeline from job discovery to application confirmation
- **Multi-source aggregation**: Unified interface for multiple job board APIs

## Architecture

### Core Modules

-   `run.py`: CLI entry point and workflow orchestration
-   `config.py`: Configuration management with dataclass-based settings
-   `resume_ocr.py`: Multi-format text extraction and OCR processing
-   `resume_parser.py`: LLM-based resume parsing to structured JSON
-   `cache.py`: File-based caching system for parsed data
-   `llm/ollama_adapter.py`: Direct Ollama API integration for local inference
-   `letters.py`: Cover letter generation with multiple LLM backends
-   `scoring.py`: Job relevance scoring using sentence transformers
-   `db.py`: Database operations using SQLAlchemy
-   `models.py`: Pydantic data models for jobs, applications, and resume data

### Integration Modules
-   `sources/`: Job board scrapers (Greenhouse, Lever, Ashby, etc.)
-   `integrations/`: External service connectors (Notion, Gmail)

## Dependencies

### Core Dependencies
-   [Pydantic](https://pydantic-docs.helpmanual.io/): Data validation and settings management
-   [SQLAlchemy](https://www.sqlalchemy.org/): Database operations and ORM
-   [Sentence-Transformers](https://www.sbert.net/): Job scoring and similarity matching
-   [Requests](https://requests.readthedocs.io/en/latest/): HTTP requests for job board APIs

### Resume Processing
-   [pdfplumber](https://github.com/jsvine/pdfplumber): PDF text extraction
-   [pytesseract](https://pypi.org/project/pytesseract/): OCR for image-based text extraction
-   [Pillow (PIL)](https://pillow.readthedocs.io/): Image processing and manipulation
-   [ocrmypdf](https://ocrmypdf.readthedocs.io/): PDF OCR processing

### LLM Integration
-   [LangChain](https://python.langchain.com/): LLM abstraction and cloud provider integration
-   Native Ollama integration: Direct API calls for local inference

### External Integrations
-   [Notion API](https://developers.notion.com/): Job tracking and database syncing
-   [Gmail API](https://developers.google.com/gmail/api): Application confirmation monitoring

## Contributing

Contributions are welcome! Please feel free to open an issue or submit a pull request.

1.  Fork the repository.
2.  Create a new branch (`git checkout -b feature/your-feature`).
3.  Make your changes.
4.  Commit your changes (`git commit -am 'Add some feature'`).
5.  Push to the branch (`git push origin feature/your-feature`).
6.  Open a pull request.

## License

This project is licensed under the MIT License. See the `LICENSE` file for details.
