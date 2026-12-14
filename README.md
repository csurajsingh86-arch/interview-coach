# AI Interview Coach

I am building this app one step at a time to practise for internships.

## What I built

Step 1 lets me upload a text-based PDF resume. The app extracts its text and
asks the Groq model to find skills and projects. It only displays skills,
project names, and project evidence that also appear in the resume text.

Scanned PDFs are not supported yet because this step does not include OCR.

## How to run it

I create and activate a virtual environment, then install the packages:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

I copy `.env.example` to `.env` and add my Groq API key:

```text
GROQ_API_KEY=put_my_key_here
```

I start the app with:

```powershell
streamlit run app.py
```

## How to test it

I upload a PDF with selectable text and choose **Extract skills and projects**.
I can also try an empty or scanned PDF, or temporarily leave `GROQ_API_KEY`
blank, to see the app's error messages.

## What does not work yet

The app does not compare the resume with a job description, create a study
plan, run interview practice, answer questions from notes, suggest roles, use
speech-to-text, or connect tools with LangGraph. Those are later steps.
