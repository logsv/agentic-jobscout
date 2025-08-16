# JobScout: AI-Powered Job Search Agent

JobScout is an autonomous agent that automates the process of searching for and applying to jobs. It leverages large language models (LLMs) to score job postings based on your resume, generate tailored cover letters, and track your applications.

## Features

- **Multi-Source Job Scraping:** Fetches job postings from popular platforms like Greenhouse, Lever, Ashby, RemoteOK, and Remotive.
- **AI-Powered Job Scoring:** Uses sentence transformers to score jobs based on their relevance to your resume and skills, ensuring you focus on the best opportunities.
- **Automated Cover Letter Generation:** Generates personalized cover letters for your top job matches using an LLM.
- **Application Tracking:** Keeps track of your job applications in a local database.
- **Notion Integration:** Syncs your shortlisted jobs and applications to a Notion database for easy management.
- **Gmail Integration:** Watches your Gmail inbox for application confirmation emails and automatically updates the application status.
- **Highly Customizable:** Configure job sources, search queries, skills, and more to tailor the search to your needs.
- **Command-Line Interface:** Easy-to-use CLI for running job searches and managing your applications.

## How It Works

JobScout follows a simple yet powerful workflow:

1.  **Scrape:** It starts by scraping job postings from the sources you configure (e.g., Greenhouse, Lever).
2.  **Filter & Score:** The scraped jobs are then filtered based on your criteria and scored against your resume and skills using a sentence transformer model.
3.  **Shortlist:** The top-scoring jobs are shortlisted for further action.
4.  **Generate Cover Letters:** For the shortlisted jobs, it generates personalized cover letters using an LLM.
5.  **Sync & Track:** The shortlisted jobs and generated cover letters are saved to a local database and can be synced to a Notion database.
6.  **Watch for Confirmations:** The Gmail watcher monitors your inbox for application confirmation emails and updates the status of your applications in the database.

```mermaid
graph TD
    A[Start] --> B{Scrape Jobs};
    B --> C{Filter & Score};
    C --> D{Shortlist};
    D --> E{Generate Cover Letters};
    E --> F{Save to DB};
    F --> G{Sync to Notion};
    A --> H{Watch Gmail};
    H --> F;
```

## Installation

1.  **Clone the repository:**

    ```bash
    git clone https://github.com/your-username/jobscout.git
    cd jobscout
    ```

2.  **Create a virtual environment and install dependencies:**

    ```bash
    python3 -m venv venv
    source venv/bin/activate
    pip install -e .
    ```

## Configuration

1.  **Create a `.env` file:**

    Copy the `.env.example` file to `.env` and fill in the required values.

    ```bash
    cp .env.example .env
    ```

2.  **Set up your environment variables:**

    -   `DATABASE_URL`: The connection string for your database (e.g., `sqlite:///jobscout.db`).
    -   `OPENAI_API_KEY`: Your OpenAI API key for generating cover letters.
    -   `NOTION_TOKEN`: Your Notion API token for syncing to a Notion database.
    -   `NOTION_DB_ID`: The ID of your Notion database.
    -   `GOOGLE_CLIENT_SECRET_PATH`: The path to your Google client secret JSON file for the Gmail watcher.
    -   `GOOGLE_TOKEN_PATH`: The path to store your Google OAuth token.

## Usage

You can run JobScout from the command line.

**Basic Search:**

```bash
python -m jobscout.run --query "python django" --skills "Python,Django,PostgreSQL"
```

**Full Search with Cover Letter Generation:**

```bash
python -m jobscout.run \
  --query "senior python developer" \
  --skills "Python,Django,FastAPI,AWS" \
  --lever-companies "techcorp,webcorp" \
  --greenhouse-boards "datacorp,aicompany" \
  --resume-path resume.txt \
  --bullets-path achievements.txt \
  --generate-letters
```

For a full list of options, run:

```bash
python -m jobscout.run --help
```

## Modules

-   `run.py`: The main entry point for the CLI.
-   `db.py`: Handles all database operations using SQLAlchemy.
-   `models.py`: Defines the Pydantic models for jobs, applications, and other data structures.
-   `scoring.py`: Contains the logic for scoring jobs using sentence transformers.
-   `filters.py`: Provides functions for filtering jobs based on various criteria.
-   `letters.py`: Handles the generation of cover letters using an LLM.
-   `graph.py`: Defines the main job search workflow as a graph of operations.
-   `sources/`: Contains the modules for scraping jobs from different sources (e.g., `greenhouse.py`, `lever.py`).
-   `integrations/`: Contains the modules for integrating with external services (e.g., `notion_sync.py`, `gmail_watcher.py`).

## Dependencies

-   [Pydantic](https://pydantic-docs.helpmanual.io/): For data validation and settings management.
-   [SQLAlchemy](https://www.sqlalchemy.org/): For database operations.
-   [Sentence-Transformers](https://www.sbert.net/): For scoring jobs.
-   [LangChain](https://python.langchain.com/): For interacting with LLMs.
-   [Notion API](https://developers.notion.com/): For syncing with Notion.
-   [Gmail API](https://developers.google.com/gmail/api): For watching for application confirmations.
-   [Requests](https://requests.readthedocs.io/en/latest/): For making HTTP requests.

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
