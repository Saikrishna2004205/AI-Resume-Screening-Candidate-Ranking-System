import streamlit as st
from PyPDF2 import PdfReader
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def extract_text_from_pdf(file):
    pdf = PdfReader(file)
    return "\n".join(page.extract_text() or "" for page in pdf.pages)


def rank_resumes(job_description, resumes):
    """Score each resume in a vocabulary fixed by this job description.

    Without a separate reference corpus, fitting on one job description gives
    uniform IDF weights. Cosine similarity then compares term frequency for
    job terms only. Extra non-job terms are ignored. Scores are text-match
    indicators, not measured qualifications or hiring recommendations.
    """
    if not resumes:
        return []

    vectorizer = TfidfVectorizer()
    try:
        job_vector = vectorizer.fit_transform([job_description])
    except ValueError as exc:
        raise ValueError("Enter a job description with searchable words.") from exc

    resume_vectors = vectorizer.transform(resumes)
    return cosine_similarity(job_vector, resume_vectors).flatten()


def main():
    st.title("AI Resume Screening & Candidate Ranking System")
    st.caption(
        "Text similarity in a fixed job-description vocabulary. Scores do not "
        "change when other resumes are uploaded, and are not hiring decisions."
    )
    st.header("Job Description")
    job_description = st.text_area("Enter the job description")

    st.header("Upload Resumes")
    uploaded_files = st.file_uploader(
        "Upload PDF files", type=["pdf"], accept_multiple_files=True
    )

    if uploaded_files and job_description.strip():
        st.header("Ranking Resumes")
        resumes, names = [], []
        for file in uploaded_files:
            try:
                resume_text = extract_text_from_pdf(file)
            except Exception:
                st.warning(f"Could not read {file.name}; no score assigned.")
                continue
            if not resume_text.strip():
                st.warning(f"No extractable text in {file.name}; no score assigned.")
                continue
            resumes.append(resume_text)
            names.append(file.name)

        if not resumes:
            st.info("Upload a readable text-based PDF to calculate similarity.")
            return

        try:
            scores = rank_resumes(job_description, resumes)
        except ValueError as exc:
            st.warning(str(exc))
            return

        results = pd.DataFrame({"Resume": names, "Score": scores})
        results = results.sort_values(by="Score", ascending=False, kind="stable")
        st.write(results)


if __name__ == "__main__":
    main()
