# Interview Coach

I use this Streamlit app to review a resume, compare its technical skills with
a job description, prepare a study plan, practise interview questions, and ask
questions about notes PDFs.

## What I can do

- I upload a text-based resume PDF. The app extracts technical skills and
  projects, then checks that the extracted details appear in the resume text.
- I compare my resume skills with technical skills extracted from a pasted job
  description. The score is skill overlap, not a chance of selection. DSA and
  Data Structures & Algorithms, and ML and Machine Learning, count as the same
  skill.
- I choose Data Scientist, ML Engineer, Data Analyst, or AI Engineer for a
  Target Role Check. The check compares my resume with the editable expected
  skills in `ROLE_EXPECTED_SKILLS` and suggests resume lines to improve or move
  lower.
- I create and download a study plan from the skills missing in my Target Role
  Check.
- I start a mock interview based on my verified projects and target role. I
  choose Easy, Medium, or Hard; Written or MCQ; and 5, 10, 20, 30, or 50
  questions. Questions load in batches of five. Written answers receive
  AI-generated feedback; MCQ answers are checked in Python.
- I upload a notes PDF, index its text with Cohere embeddings, and ask questions
  about it. Answers use retrieved note excerpts and show the page numbers used.
- I chat with the Coach Agent in my own words. It can compare job skills, make
  a study plan, search indexed notes, and report weak topics from scored mock
  interview answers. It shows the tools it used and asks me for missing inputs.

## Coach Agent flow

```text
My request
    |
    v
LangGraph agent (maximum 5 steps)
    |
    +--> Compare resume skills with the job description
    +--> Make a plan from Target Role Check results
    +--> Search the indexed notes
    +--> Read mock-interview weak topics
    |
    v
Short answer and the tools used
```

## Tech stack

- I use Python and Streamlit for the app.
- I use pypdf to read PDF text.
- I use LangChain integrations and Groq's `openai/gpt-oss-120b` model for
  extraction, job-skill analysis, mock interviews, and answers from notes.
- I use Cohere embeddings and LangChain's in-memory vector store for notes
  search.
- I use LangGraph to route Coach Agent requests to tools.
- I use Pydantic for structured model outputs and python-dotenv to load `.env`.

## How I run it

I run these commands from the project folder:

```sh
python -m venv .venv
```

On macOS or Linux, I activate the environment with:

```sh
source .venv/bin/activate
```

On Windows PowerShell, I activate it with:

```powershell
.\.venv\Scripts\Activate.ps1
```

Then I install the packages:

```sh
python -m pip install -r requirements.txt
```

I create a `.env` file and set these key names to my own values:

```text
GROQ_API_KEY
COHERE_API_KEY
```

I need `GROQ_API_KEY` for Groq features and `COHERE_API_KEY` to index or search
notes. I start the app with:

```sh
streamlit run app.py
```

## Current limitations

- I can use only PDFs with selectable text. Resume and notes PDFs do not get
  OCR, so scanned pages cannot be read.
- My notes vector store stays in memory for the current Streamlit session; it
  is not a permanent database.
- My Target Role Check uses the expected-skill lists in
  `ROLE_EXPECTED_SKILLS`; it does not fetch current job-market requirements.
- My study plan uses fixed topic and practice templates and does not provide
  course links.
- My Job Match score measures technical-skill overlap only.
- My mock interview feedback and generated MCQ answer keys can be wrong.
- My Coach Agent stops after five graph steps. If it cannot finish a request
  within that limit, I can ask for fewer things at once.
- I need working Groq and Cohere API keys and internet access. Those services
  can apply rate limits.
