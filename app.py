import os
import re

import streamlit as st
from dotenv import load_dotenv
from groq import APIError
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field, ValidationError
from pypdf import PdfReader
from pypdf.errors import PdfReadError


MODEL_NAME = "openai/gpt-oss-120b"


class Project(BaseModel):
    name: str = Field(description="The project name as written in the resume")
    evidence: str = Field(
        description="A sentence copied exactly from the resume about this project"
    )


class ResumeDetails(BaseModel):
    skills: list[str] = Field(
        description="Skills explicitly written in the resume, using their original wording"
    )
    projects: list[Project] = Field(
        description="Projects named in the resume, with exact supporting text"
    )


def read_resume_text(uploaded_file) -> str:
    pdf = PdfReader(uploaded_file)
    pages = [page.extract_text() or "" for page in pdf.pages]
    return "\n".join(pages).strip()


def normalize_text(text: str) -> str:
    return " ".join(text.casefold().split())


def appears_in_resume(text: str, normalized_resume: str) -> bool:
    phrase = normalize_text(text)
    if not phrase:
        return False

    pattern = rf"(?<!\w){re.escape(phrase)}(?!\w)"
    return re.search(pattern, normalized_resume) is not None


def extract_resume_details(resume_text: str, api_key: str) -> ResumeDetails:
    model = ChatGroq(
        model=MODEL_NAME,
        temperature=0,
        api_key=api_key,
    )
    extractor = model.with_structured_output(ResumeDetails, method="json_schema")
    details = extractor.invoke(
        [
            (
                "system",
                "Extract skills and projects from the resume. Only return skills "
                "explicitly stated in the resume. Do not infer or add information. "
                "For each project, copy its name and one supporting sentence exactly "
                "from the resume. Return empty lists when none are stated.",
            ),
            ("human", resume_text),
        ]
    )
    return details


load_dotenv()

st.set_page_config(page_title="AI Interview Coach")
st.title("AI Interview Coach")
st.write("Step 1: upload a resume and extract its skills and projects.")

uploaded_file = st.file_uploader("Choose a resume PDF", type=["pdf"])

if uploaded_file is not None and st.button("Extract skills and projects"):
    try:
        resume_text = read_resume_text(uploaded_file)
    except PdfReadError as error:
        st.error(f"Could not read this PDF: {error}")
    else:
        if not resume_text:
            st.warning(
                "No selectable text was found. This may be an empty or scanned PDF."
            )
        else:
            api_key = os.getenv("GROQ_API_KEY")
            if not api_key:
                st.error("GROQ_API_KEY is missing. Add it to your .env file.")
            else:
                try:
                    details = extract_resume_details(resume_text, api_key)
                except APIError as error:
                    st.error(f"The Groq request failed: {error}")
                except ValidationError as error:
                    st.error(f"Groq returned resume data in an invalid format: {error}")
                else:
                    normalized_resume = normalize_text(resume_text)
                    skills = [
                        skill
                        for skill in details.skills
                        if appears_in_resume(skill, normalized_resume)
                    ]
                    projects = [
                        project
                        for project in details.projects
                        if appears_in_resume(project.name, normalized_resume)
                        and appears_in_resume(project.evidence, normalized_resume)
                    ]

                    st.subheader("Skills found in the resume")
                    if skills:
                        st.write(", ".join(skills))
                    else:
                        st.info("No explicitly stated skills were found.")

                    st.subheader("Projects found in the resume")
                    if projects:
                        for project in projects:
                            st.markdown(f"**{project.name}**")
                            st.write(project.evidence)
                    else:
                        st.info("No projects with supporting text were found.")
