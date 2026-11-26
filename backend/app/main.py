import re
from pathlib import Path

import joblib
import pymupdf
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from starlette.datastructures import UploadFile

BASE_DIR = Path(__file__).resolve().parents[2]
MODEL_PATH = BASE_DIR / "model_training" / "resume_classifier.pkl"

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Trained model not found at {MODEL_PATH}")

classifier_pipeline = joblib.load(MODEL_PATH)

CONFIDENCE_THRESHOLD = 0.60
MAX_FILE_SIZE_BYTES = 5 * 1024 * 1024

CATEGORY_SKILLS: dict[str, list[tuple[str, str]]] = {
    "Software Engineer": [
        ("Python", r"\bpython\b"),
        ("FastAPI", r"\bfastapi\b"),
        ("TypeScript", r"\btypescript\b"),
        ("JavaScript", r"\bjavascript\b"),
        ("React", r"\breact\b"),
        ("Node.js", r"\bnode\.?js\b"),
        ("Java", r"\bjava\b"),
        ("Go", r"\bgolang\b|\bgo\b"),
        ("C++", r"(?<!\w)c\+\+(?!\w)"),
        ("Rust", r"\brust\b"),
        ("Spring Boot", r"\bspring\s+boot\b"),
        ("REST APIs", r"\brest\s+apis?\b|\bapi\b"),
        ("GraphQL", r"\bgraphql\b"),
        ("Docker", r"\bdocker\b"),
        ("Kubernetes", r"\bkubernetes\b"),
        ("PostgreSQL", r"\bpostgresql\b"),
        ("Redis", r"\bredis\b"),
        ("CI/CD", r"\bci/cd\b"),
        ("Git", r"\bgit\b"),
        ("microservices", r"\bmicroservices\b"),
        ("backend development", r"\bbackend\b"),
        ("frontend development", r"\bfrontend\b"),
        ("full-stack development", r"\bfull[\s-]stack\b"),
        ("unit testing", r"\bunit\s+test(?:ing|s)?\b"),
        ("system design", r"\bsystem\s+design\b"),
    ],
    "Data Analyst": [
        ("SQL", r"\bsql\b"),
        ("Python", r"\bpython\b"),
        ("pandas", r"\bpandas\b"),
        ("Excel", r"\bexcel\b"),
        ("Tableau", r"\btableau\b"),
        ("Power BI", r"\bpower\s+bi\b"),
        ("Looker", r"\blooker\b"),
        ("BigQuery", r"\bbigquery\b"),
        ("Snowflake", r"\bsnowflake\b"),
        ("ETL", r"\betl\b"),
        ("A/B testing", r"\ba/b\s+testing\b"),
        ("statistical analysis", r"\bstatistical\s+analysis\b"),
        ("data visualization", r"\bdata\s+visualization\b"),
        ("dashboards", r"\bdashboards?\b"),
        ("KPIs", r"\bkpis?\b"),
        ("R", r"(?<![\w.])r(?![\w.])"),
        ("reporting", r"\breporting\b"),
        ("data cleaning", r"\bdata\s+cleaning\b"),
    ],
    "Product Manager": [
        ("product roadmap", r"\broadmaps?\b"),
        ("PRDs", r"\bprds?\b"),
        ("user stories", r"\buser\s+stories\b"),
        ("agile", r"\bagile\b"),
        ("scrum", r"\bscrum\b"),
        ("Jira", r"\bjira\b"),
        ("OKRs", r"\bokrs?\b"),
        ("backlog prioritization", r"\bbacklog\b"),
        ("sprint planning", r"\bsprint\s+planning\b|\bsprints?\b"),
        ("stakeholder management", r"\bstakeholders?\b"),
        ("go-to-market strategy", r"\bgo-to-market\b"),
        ("customer discovery", r"\bcustomer\s+(?:discovery|interviews|feedback)\b"),
        ("product strategy", r"\bproduct\s+(?:strategy|vision|management)\b"),
        ("feature launches", r"\bfeature\s+(?:launches|releases)\b"),
        ("market research", r"\bmarket\s+research\b"),
        ("KPIs", r"\bkpis?\b"),
    ],
    "Designer": [
        ("Figma", r"\bfigma\b"),
        ("Sketch", r"\bsketch\b"),
        ("Adobe XD", r"\badobe\s+xd\b"),
        ("UI/UX", r"\bui/ux\b|\bux\b|\bui\b"),
        ("wireframes", r"\bwireframes?\b"),
        ("prototypes", r"\bprototyp(?:e|es|ing)\b"),
        ("design systems", r"\bdesign\s+systems?\b"),
        ("user research", r"\buser\s+research\b"),
        ("usability testing", r"\busability\s+testing\b"),
        ("interaction design", r"\binteraction\s+design\b"),
        ("visual design", r"\bvisual\s+(?:design|hierarchy)\b"),
        ("accessibility (WCAG)", r"\bwcag\b|\baccessibility\b"),
        ("typography", r"\btypography\b"),
        ("information architecture", r"\binformation\s+architecture\b"),
        ("responsive layouts", r"\bresponsive\s+(?:layouts?|design)\b"),
    ],
}


class ClassifyResponse(BaseModel):
    category: str
    confidence: float
    needs_review: bool
    explanation: str


def format_skill_list(skills: list[str]) -> str:
    """Format a short list of skills into natural English."""
    if len(skills) == 1:
        return skills[0]
    if len(skills) == 2:
        return f"{skills[0]} and {skills[1]}"
    return f"{', '.join(skills[:-1])}, and {skills[-1]}"


def build_explanation(resume_text: str, category: str, needs_review: bool) -> str:
    """Generate a concise explanation based on relevant skills found in the resume."""
    matched_skills = [
        label
        for label, pattern in CATEGORY_SKILLS.get(category, [])
        if re.search(pattern, resume_text, re.IGNORECASE)
    ][:4]

    if matched_skills:
        skill_summary = format_skill_list(matched_skills)
        if needs_review:
            return (
                f"The resume mentions {skill_summary}, but confidence is low "
                f"and the {category} prediction should be reviewed."
            )
        return f"The resume highlights {skill_summary} experience, matching {category} profiles."

    if needs_review:
        return (
            f"The resume shows limited role-specific keywords for {category} "
            "and requires manual review."
        )
    return f"The overall terminology in the resume aligns with {category} experience."


async def extract_text_from_pdf_upload(uploaded_file: UploadFile) -> str:
    """Validate an uploaded PDF file and extract its text using PyMuPDF."""
    filename = (uploaded_file.filename or "").strip()
    if Path(filename).suffix.lower() != ".pdf":
        raise HTTPException(
            status_code=400,
            detail="Unsupported file format. Please upload a PDF (.pdf) file.",
        )

    content = await uploaded_file.read(MAX_FILE_SIZE_BYTES + 1)
    if len(content) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=413,
            detail="File size exceeds the 5 MB limit.",
        )
    if not content:
        raise HTTPException(
            status_code=400,
            detail="The uploaded PDF file is empty.",
        )

    try:
        doc = pymupdf.open(stream=content, filetype="pdf")
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail="Unable to read the uploaded file. Please upload a valid, uncorrupted PDF.",
        ) from exc

    try:
        if doc.needs_pass:
            raise HTTPException(
                status_code=400,
                detail="Password-protected PDF files are not supported.",
            )
        pages_text = [page.get_text("text") for page in doc]
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail="Failed to extract text from the uploaded PDF file.",
        ) from exc
    finally:
        doc.close()

    extracted_text = "\n".join(pages_text).strip()
    if not extracted_text:
        raise HTTPException(
            status_code=400,
            detail="No readable text was found in the uploaded PDF.",
        )
    return extracted_text


def classify_resume_text(raw_text: str) -> ClassifyResponse:
    """Classify resume text into a job category with confidence and explanation."""
    cleaned_text = raw_text.strip()
    if not cleaned_text:
        raise HTTPException(
            status_code=400,
            detail="Resume text cannot be empty. Please provide resume content to classify.",
        )

    probabilities = classifier_pipeline.predict_proba([cleaned_text])[0]
    best_index = int(probabilities.argmax())
    category = str(classifier_pipeline.classes_[best_index])
    confidence = round(float(probabilities[best_index]), 2)
    needs_review = confidence < CONFIDENCE_THRESHOLD
    explanation = build_explanation(cleaned_text, category, needs_review)

    return ClassifyResponse(
        category=category,
        confidence=confidence,
        needs_review=needs_review,
        explanation=explanation,
    )


app = FastAPI(
    title="AI Resume Classifier API",
    description="Backend API for classifying resumes into job categories.",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health_check() -> dict[str, str]:
    """Basic health check endpoint for verifying the backend dev server."""
    return {"status": "ok"}


@app.post("/api/classify", response_model=ClassifyResponse)
@app.post("/classify", response_model=ClassifyResponse, include_in_schema=False)
async def classify_resume(request: Request) -> ClassifyResponse:
    """Classify pasted resume text (JSON) or an uploaded PDF file (multipart/form-data)."""
    content_type = request.headers.get("content-type", "").lower()

    if "multipart/form-data" in content_type:
        form = await request.form()
        uploaded_file = form.get("file")
        resume_text = form.get("resume_text")

        if isinstance(uploaded_file, UploadFile) and uploaded_file.filename:
            extracted_text = await extract_text_from_pdf_upload(uploaded_file)
            return classify_resume_text(extracted_text)

        if isinstance(resume_text, str):
            return classify_resume_text(resume_text)

        raise HTTPException(
            status_code=400,
            detail="Please upload a PDF file or provide resume text.",
        )

    if "application/json" in content_type or not content_type:
        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(
                status_code=400,
                detail="Invalid JSON request body.",
            ) from exc

        if not isinstance(body, dict) or not isinstance(body.get("resume_text"), str):
            raise HTTPException(
                status_code=422,
                detail="Request body must include a 'resume_text' string.",
            )
        return classify_resume_text(body["resume_text"])

    raise HTTPException(
        status_code=415,
        detail="Unsupported content type. Send JSON or multipart/form-data.",
    )
