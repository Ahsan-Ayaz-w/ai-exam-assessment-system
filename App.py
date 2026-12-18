import streamlit as st
from google import genai
from google.genai import types
import json
import io
import time
import pandas as pd
from datetime import datetime
from pypdf import PdfReader, PdfWriter

# ==========================================================
# PASTE YOUR API KEY INSIDE THE QUOTES BELOW (FOR LOCAL RUN):
LOCAL_API_KEY = "PASTE_YOUR_AQ_KEY_HERE"
# ==========================================================

# 1. Page Configuration & Clean Light Theme
st.set_page_config(
    page_title="AI-Powered Exam Assessment System",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .stApp {
        background-color: #f8fafc !important;
        color: #0f172a !important;
    }
    .stApp p, .stApp span, .stApp label, .stApp li, .stApp h1, .stApp h2, .stApp h3, .stApp h4 {
        color: #0f172a !important;
    }
    section[data-testid="stSidebar"] {
        background-color: #e2e8f0 !important;
        border-right: 1px solid #cbd5e1;
    }
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3 {
        color: #0f172a !important;
    }
    section[data-testid="stSidebar"] input {
        background-color: #ffffff !important;
        color: #0f172a !important;
        border: 1px solid #94a3b8 !important;
    }
    .banner-card {
        background: linear-gradient(120deg, #0d9488 0%, #0284c7 100%);
        padding: 1.6rem 2rem;
        border-radius: 14px;
        margin-bottom: 1.5rem;
        box-shadow: 0 4px 14px rgba(13, 148, 136, 0.18);
    }
    .banner-title {
        font-size: 1.95rem;
        font-weight: 700;
        color: #ffffff !important;
        margin: 0;
    }
    .info-panel {
        background-color: #ffffff;
        padding: 1.3rem;
        border-radius: 12px;
        border: 1px solid #cbd5e1;
        border-top: 4px solid #0d9488;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.05);
        height: 100%;
    }
    .info-panel h4 {
        color: #0f172a !important;
        font-weight: 700;
        margin-top: 0;
        margin-bottom: 0.5rem;
    }
    .info-panel p {
        color: #334155 !important;
        font-size: 0.95rem;
        margin-bottom: 0;
    }
    div[data-testid="stMetric"] {
        background-color: #ffffff;
        border: 1px solid #cbd5e1;
        padding: 1rem 1.2rem;
        border-radius: 12px;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
    }
    div[data-testid="stMetric"] label,
    div[data-testid="stMetric"] label p {
        color: #475569 !important;
        font-weight: 600;
    }
    div[data-testid="stMetricValue"] div {
        color: #0d9488 !important;
        font-weight: 700;
    }
    section[data-testid="stFileUploaderDropzone"] {
        background-color: #ffffff !important;
        border: 2px dashed #94a3b8 !important;
        border-radius: 10px;
    }
    section[data-testid="stFileUploaderDropzone"] span,
    section[data-testid="stFileUploaderDropzone"] small,
    section[data-testid="stFileUploaderDropzone"] button {
        color: #0f172a !important;
    }
    button[kind="primary"] {
        background-color: #0d9488 !important;
        border: none !important;
    }
    button[kind="primary"] p {
        color: #ffffff !important;
        font-weight: 600;
    }
    button[kind="secondary"],
    div[data-testid="stDownloadButton"] button {
        background-color: #ffffff !important;
        border: 1px solid #0d9488 !important;
    }
    button[kind="secondary"] p,
    div[data-testid="stDownloadButton"] button p {
        color: #0d9488 !important;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# 2. Load API Key
def get_api_key():
    try:
        if "GEMINI_API_KEY" in st.secrets:
            return st.secrets["GEMINI_API_KEY"].strip()
    except Exception:
        pass
    return LOCAL_API_KEY.strip()

API_KEY = get_api_key()

# 3. Private Per-User Browser Session Storage
if "graded_records" not in st.session_state:
    st.session_state.graded_records = []
if "school_name" not in st.session_state:
    st.session_state.school_name = "Lahore Model High School"
if "exam_title" not in st.session_state:
    st.session_state.exam_title = "Annual Examination 2026"
if "subject_name" not in st.session_state:
    st.session_state.subject_name = "Physics"
if "class_grade" not in st.session_state:
    st.session_state.class_grade = "Grade 9 - A"

# 4. Auto-Discover Active Models Available on Your API Key
@st.cache_data(ttl=600)
def get_available_gemini_models(api_key):
    fallback_defaults = ["gemini-3.5-flash-lite", "gemini-2.5-flash-lite", "gemini-2.5-pro", "gemini-2.0-flash"]
    if not api_key or api_key == "PASTE_YOUR_AQ_KEY_HERE":
        return fallback_defaults
    try:
        client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                api_version="v1beta",
                headers={"x-goog-api-key": api_key}
            )
        )
        discovered = []
        for m in client.models.list():
            name = getattr(m, "name", "") or ""
            short_name = name.replace("models/", "")
            methods = getattr(m, "supported_generation_methods", []) or []
            if "gemini" in short_name and (not methods or "generateContent" in methods):
                if "embedding" not in short_name and "imagen" not in short_name and "veo" not in short_name and "tts" not in short_name:
                    discovered.append(short_name)

        # Rank best vision-capable models first
        priority_keywords = ["3.5-flash", "3-flash", "2.5-pro", "2.5-flash", "2.0-flash", "flash", "pro"]
        ranked = []
        for kw in priority_keywords:
            for d in discovered:
                if kw in d and d not in ranked:
                    ranked.append(d)
        for d in discovered:
            if d not in ranked:
                ranked.append(d)

        return ranked[:5] if ranked else fallback_defaults
    except Exception:
        return fallback_defaults

# 5. Grading & Result Card Generators (Supports 1 or Multiple Students per Page/Image!)
def calculate_grade_and_status(obtained, maximum):
    if maximum <= 0:
        return 0.0, "F", "FAIL"
    pct = round((obtained / maximum) * 100, 1)
    if pct >= 90:
        grade = "A+"
    elif pct >= 80:
        grade = "A"
    elif pct >= 70:
        grade = "B"
    elif pct >= 60:
        grade = "C"
    elif pct >= 40:
        grade = "D"
    else:
        grade = "F"
    status = "PASS" if pct >= 40 else "FAIL"
    return pct, grade, status

def evaluate_page_with_ai(rubric_bytes, rubric_mime, student_bytes, student_mime, models_list):
    client = genai.Client(
        api_key=API_KEY,
        http_options=types.HttpOptions(
            api_version="v1beta",
            headers={"x-goog-api-key": API_KEY}
        )
    )

    prompt = """
    You are a fair, accurate, and impartial school exam evaluator.
    You are given TWO files:
    1. First file: The Teacher's Question Paper and Marking Key / Rubric.
    2. Second file: Student Answer Sheet(s) (may contain 1 student OR multiple students on the same page/scan, and may be rotated sideways).

    Grading Rules (CRITICAL):
    - Detect EVERY distinct student answer sheet visible in the second file. Return a JSON list inside "evaluations" with one entry per student found.
    - Extract student details written at the top of each sheet (Name, Roll Number, Class). If missing, write "Not Mentioned".
    - Transcribe every handwritten answer accurately, including chemical formulas (e.g., H2O, CO2) and crossed-out text.
    - Grade strictly according to the point breakdown in the Marking Key / Rubric:
      * AWARD FULL MARKS for any component where the student provides an accepted synonym, equivalent scientific phrasing, or valid chemical formula listed in the rubric.
      * NEVER invent extra unstated requirements or deduct marks when all rubric criteria are satisfied.
      * ONLY deduct marks when a required concept, point, unit, or definition from the rubric is genuinely missing, incomplete, or scientifically incorrect.

    Return ONLY valid JSON matching this exact schema:
    {
      "evaluations": [
        {
          "student_info": {
            "name": "string",
            "roll_no": "string",
            "additional_details": "string"
          },
          "questions": [
            {
              "q_no": "Q1",
              "question_summary": "string",
              "transcribed_answer": "string",
              "max_marks": 5.0,
              "obtained_marks": 5.0,
              "deduction_reason": "string"
            }
          ],
          "teacher_remarks": "string"
        }
      ]
    }
    """

    last_error = None

    for model_name in models_list:
        for attempt in range(3):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=[
                        types.Part.from_bytes(data=rubric_bytes, mime_type=rubric_mime),
                        types.Part.from_bytes(data=student_bytes, mime_type=student_mime),
                        prompt
                    ],
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        temperature=0.0
                    )
                )
                raw = json.loads(response.text)

                # Support both {"evaluations": [...]} and single-object fallback
                eval_list = raw.get("evaluations") if isinstance(raw, dict) and "evaluations" in raw else [raw]
                results = []

                for item in eval_list:
                    questions = item.get("questions", [])
                    total_max = sum(float(q.get("max_marks", 0)) for q in questions)
                    total_obt = sum(float(q.get("obtained_marks", 0)) for q in questions)
                    pct, grade, status = calculate_grade_and_status(total_obt, total_max)

                    results.append({
                        "student_info": item.get("student_info", {"name": "Unknown", "roll_no": "N/A"}),
                        "questions": questions,
                        "summary": {
                            "total_max_marks": total_max,
                            "total_obtained_marks": total_obt,
                            "percentage": pct,
                            "grade": grade,
                            "status": status,
                            "teacher_remarks": item.get("teacher_remarks", "Evaluated strictly per rubric.")
                        },
                        "evaluated_at": datetime.now().strftime("%d-%b-%Y %I:%M %p"),
                        "model_used": model_name
                    })
                return results

            except Exception as e:
                last_error = e
                err_str = str(e)
                # If model is 404 Not Found / deprecated, skip immediately to next model
                if "404" in err_str or "NOT_FOUND" in err_str or "not found" in err_str.lower():
                    break
                # If 503 overloaded or 429 rate limit, wait and retry
                if "503" in err_str or "UNAVAILABLE" in err_str or "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                    time.sleep(3 * (attempt + 1))
                    continue
                raise e

    raise RuntimeError(f"Could not evaluate after trying models {models_list}. Last error: {last_error}")

def build_single_card_body(record, school, exam, subject, grade_class):
    student = record["student_info"]
    summary = record["summary"]
    rows_html = ""
    for q in record["questions"]:
        rows_html += f"""
        <tr>
            <td><strong>{q['q_no']}</strong></td>
            <td>{q['question_summary']}</td>
            <td style="text-align:center;">{q['max_marks']}</td>
            <td style="text-align:center;"><strong>{q['obtained_marks']}</strong></td>
            <td>{q['deduction_reason']}</td>
        </tr>
        """

    status_color = "#15803d" if summary["status"] == "PASS" else "#b91c1c"

    return f"""
    <div class="card page-break">
        <div class="header">
            <h1>{school}</h1>
            <p>{exam} &mdash; OFFICIAL RESULT CARD</p>
        </div>
        <div class="info-grid">
            <div><strong>Student Name:</strong> {student.get('name', 'N/A')}<br><strong>Class / Section:</strong> {grade_class}</div>
            <div><strong>Roll Number:</strong> {student.get('roll_no', 'N/A')}<br><strong>Subject:</strong> {subject}</div>
            <div><strong>Date Evaluated:</strong> {record.get('evaluated_at', 'N/A')}<br><strong>Evaluation ID:</strong> {student.get('roll_no', '000')}-2026</div>
        </div>
        <table>
            <thead>
                <tr>
                    <th>Q.No</th>
                    <th>Question / Topic</th>
                    <th style="text-align:center;">Max</th>
                    <th style="text-align:center;">Obtained</th>
                    <th>Evaluation &amp; Deduction Reason</th>
                </tr>
            </thead>
            <tbody>
                {rows_html}
            </tbody>
        </table>
        <div class="summary-box">
            <div class="summary-item"><span>Total Marks</span><h3>{summary['total_obtained_marks']} / {summary['total_max_marks']}</h3></div>
            <div class="summary-item"><span>Percentage</span><h3>{summary['percentage']}%</h3></div>
            <div class="summary-item"><span>Grade</span><h3>{summary['grade']}</h3></div>
            <div class="summary-item"><span>Status</span><h3 style="color:{status_color};">{summary['status']}</h3></div>
        </div>
        <div class="remarks">
            <strong>Examiner Remarks:</strong> {summary['teacher_remarks']}
        </div>
        <div class="signatures">
            <div class="sig-line">System Verification</div>
            <div class="sig-line">Subject Teacher</div>
            <div class="sig-line">Controller of Examinations</div>
        </div>
    </div>
    """

def generate_printable_document(records, school, exam, subject, grade_class, title="Result Card"):
    cards_html = "\n".join(
        build_single_card_body(rec, school, exam, subject, grade_class)
        for rec in records
    )
    return f"""
    <!DOCTYPE html>
    <html>
    <head>
    <meta charset="utf-8">
    <title>{title}</title>
    <style>
        body {{ font-family: 'Segoe UI', Arial, sans-serif; background: #f1f5f9; padding: 24px; margin: 0; color: #0f172a; }}
        .print-toolbar {{ max-width: 850px; margin: 0 auto 16px auto; text-align: right; }}
        .print-btn {{ background: #0d9488; color: white; border: none; padding: 10px 20px; border-radius: 6px; font-size: 14px; font-weight: 600; cursor: pointer; }}
        .card {{ max-width: 850px; margin: 0 auto 30px auto; background: white; padding: 38px; border: 2px solid #0f172a; border-radius: 8px; box-shadow: 0 4px 12px rgba(0,0,0,0.08); }}
        .header {{ text-align: center; border-bottom: 2px solid #0d9488; padding-bottom: 14px; margin-bottom: 18px; }}
        .header h1 {{ margin: 0; color: #0f172a; font-size: 24px; text-transform: uppercase; letter-spacing: 0.5px; }}
        .header p {{ margin: 5px 0 0; color: #0d9488; font-weight: 600; font-size: 14px; }}
        .info-grid {{ display: flex; justify-content: space-between; background: #f8fafc; padding: 14px; border-radius: 6px; margin-bottom: 18px; border: 1px solid #cbd5e1; font-size: 14px; line-height: 1.6; }}
        table {{ width: 100%; border-collapse: collapse; margin-bottom: 18px; }}
        th {{ background: #0f172a; color: white; padding: 10px; text-align: left; font-size: 13px; }}
        td {{ border: 1px solid #cbd5e1; padding: 9px 10px; font-size: 13.5px; color: #0f172a; }}
        .summary-box {{ display: flex; justify-content: space-around; background: #f0fdfa; padding: 14px; border-radius: 6px; border: 1px solid #99f6e4; text-align: center; margin-bottom: 18px; }}
        .summary-item h3 {{ margin: 4px 0 0; color: #0f172a; font-size: 19px; }}
        .summary-item span {{ font-size: 11px; color: #475569; text-transform: uppercase; font-weight: 600; }}
        .remarks {{ background: #f8fafc; border-left: 4px solid #0d9488; padding: 11px 14px; margin-bottom: 32px; font-size: 13.5px; color: #1e293b; }}
        .signatures {{ display: flex; justify-content: space-between; margin-top: 36px; }}
        .sig-line {{ border-top: 1px solid #475569; width: 190px; text-align: center; padding-top: 6px; font-size: 12.5px; color: #334155; }}
        @media print {{
            body {{ background: white; padding: 0; }}
            .print-toolbar {{ display: none; }}
            .card {{ box-shadow: none; margin: 0; border: 2px solid #0f172a; }}
            .page-break {{ page-break-after: always; }}
            .page-break:last-child {{ page-break-after: auto; }}
        }}
    </style>
    </head>
    <body>
        <div class="print-toolbar">
            <button class="print-btn" onclick="window.print()">🖨️ Print / Save as PDF ({len(records)} Page{"s" if len(records) > 1 else ""})</button>
        </div>
        {cards_html}
    </body>
    </html>
    """

# 6. Sidebar Navigation & Institution Settings
active_models = get_available_gemini_models(API_KEY)

with st.sidebar:
    st.markdown("## 🎓 Exam Assessment")
    st.divider()

    page = st.radio(
        "Navigation",
        [
            "🏠 Dashboard",
            "📝 Evaluate Papers & Merit List",
            "🎓 Result Card Studio"
        ]
    )

    st.divider()
    st.markdown("### Institution Settings")
    st.session_state.school_name = st.text_input("School Name", value=st.session_state.school_name)
    st.session_state.exam_title = st.text_input("Exam Title", value=st.session_state.exam_title)
    st.session_state.subject_name = st.text_input("Subject", value=st.session_state.subject_name)
    st.session_state.class_grade = st.text_input("Class / Section", value=st.session_state.class_grade)

    st.divider()
    st.caption(f"Active AI Engine: **{active_models[0]}**")
    st.caption(f"Session Records: **{len(st.session_state.graded_records)}**")
    if st.session_state.graded_records:
        if st.button("Clear Session Records", use_container_width=True):
            st.session_state.graded_records = []
            st.rerun()

if not API_KEY or API_KEY == "PASTE_YOUR_AQ_KEY_HERE":
    st.error("API key missing. Add your key on Line 13 of `app.py` or in `.streamlit/secrets.toml`.")

# ==========================================================
# SCREEN 1: DASHBOARD
# ==========================================================
if page == "🏠 Dashboard":
    st.markdown("""
    <div class="banner-card">
        <div class="banner-title">AI-Powered Exam Assessment System</div>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("""
        <div class="info-panel">
            <h4>Handwriting Recognition</h4>
            <p>Reads scanned answer sheets and extracts student names, roll numbers, and written responses.</p>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown("""
        <div class="info-panel">
            <h4>Rubric-Based Evaluation</h4>
            <p>Scores each answer strictly against the uploaded marking key with clear deduction notes.</p>
        </div>
        """, unsafe_allow_html=True)
    with c3:
        st.markdown("""
        <div class="info-panel">
            <h4>Flexible Volume Processing</h4>
            <p>Upload 1 sheet or an entire class batch—compiles merit lists and printable transcripts automatically.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("### Session Overview")
    m1, m2, m3, m4 = st.columns(4)
    total_graded = len(st.session_state.graded_records)
    if total_graded > 0:
        avg_pct = round(sum(r["summary"]["percentage"] for r in st.session_state.graded_records) / total_graded, 1)
        pass_count = sum(1 for r in st.session_state.graded_records if r["summary"]["status"] == "PASS")
        pass_rate = round((pass_count / total_graded) * 100, 1)
        top_student = max(st.session_state.graded_records, key=lambda r: r["summary"]["percentage"])["student_info"]["name"]
    else:
        avg_pct, pass_rate, top_student = 0.0, 0.0, "—"

    m1.metric("Papers Evaluated", total_graded)
    m2.metric("Class Average", f"{avg_pct}%")
    m3.metric("Pass Rate", f"{pass_rate}%")
    m4.metric("Top Scorer", top_student)

# ==========================================================
# SCREEN 2: UNIFIED EVALUATE PAPERS & MERIT LIST (1 TO ANY NUMBER)
# ==========================================================
elif page == "📝 Evaluate Papers & Merit List":
    st.header("Evaluate Exam Papers (Single or Multiple)")

    u_col1, u_col2 = st.columns(2)
    with u_col1:
        st.subheader("1. Marking Key / Rubric")
        rubric_file = st.file_uploader(
            "Upload Marking Key / Rubric (PDF or Image)",
            type=["pdf", "png", "jpg", "jpeg"],
            key="unified_rubric"
        )
        if rubric_file:
            st.success(f"Rubric loaded: {rubric_file.name}")

    with u_col2:
        st.subheader("2. Student Answer Sheet(s)")
        student_files = st.file_uploader(
            "Upload 1 or More Answer Sheets (Images or Multi-Page PDF)",
            type=["png", "jpg", "jpeg", "pdf"],
            accept_multiple_files=True,
            key="unified_students"
        )
        if student_files:
            st.success(f"{len(student_files)} file(s) ready for evaluation.")

    st.divider()

    if st.button("Evaluate Uploaded Paper(s)", type="primary", use_container_width=True):
        if not rubric_file or not student_files:
            st.warning("Please upload the Marking Rubric and at least one Student Answer Sheet.")
        else:
            rubric_bytes = rubric_file.getvalue()
            rubric_mime = rubric_file.type

            papers_queue = []
            for s_file in student_files:
                if s_file.type == "application/pdf":
                    reader = PdfReader(io.BytesIO(s_file.getvalue()))
                    for page_idx, pdf_page in enumerate(reader.pages):
                        writer = PdfWriter()
                        writer.add_page(pdf_page)
                        buf = io.BytesIO()
                        writer.write(buf)
                        papers_queue.append((f"{s_file.name} — Page {page_idx + 1}", buf.getvalue(), "application/pdf"))
                else:
                    papers_queue.append((s_file.name, s_file.getvalue(), s_file.type))

            st.info(f"Detected **{len(papers_queue)} total page(s)/image(s)** to process using **{active_models[0]}**.")
            progress_bar = st.progress(0)
            status_text = st.empty()
            succeeded_pages = 0
            failed_pages = []

            for idx, (label, p_bytes, p_mime) in enumerate(papers_queue):
                status_text.text(f"Evaluating page {idx + 1} of {len(papers_queue)}: {label}...")
                try:
                    student_results = evaluate_page_with_ai(rubric_bytes, rubric_mime, p_bytes, p_mime, active_models)
                    st.session_state.graded_records.extend(student_results)
                    succeeded_pages += 1
                except Exception as e:
                    failed_pages.append((label, str(e)))
                progress_bar.progress((idx + 1) / len(papers_queue))
                if idx < len(papers_queue) - 1:
                    time.sleep(2.5)

            status_text.text("Batch run finished.")
            if succeeded_pages > 0:
                st.success(f"Evaluated {succeeded_pages} of {len(papers_queue)} page(s) successfully!")
            if failed_pages:
                for f_label, f_err in failed_pages:
                    st.error(f"Failed on {f_label}: {f_err}")

    if st.session_state.graded_records:
        st.markdown("---")
        st.subheader(f"Evaluated Results & Merit List ({len(st.session_state.graded_records)} Student{'s' if len(st.session_state.graded_records) > 1 else ''})")

        sorted_records = sorted(
            st.session_state.graded_records,
            key=lambda x: x["summary"]["percentage"],
            reverse=True
        )

        merit_rows = []
        for rank, r in enumerate(sorted_records, start=1):
            merit_rows.append({
                "Rank": rank,
                "Roll No": str(r["student_info"].get("roll_no", "N/A")),
                "Student Name": str(r["student_info"].get("name", "Unknown")),
                "Obtained Marks": float(r["summary"]["total_obtained_marks"]),
                "Max Marks": float(r["summary"]["total_max_marks"]),
                "Percentage (%)": float(r["summary"]["percentage"]),
                "Grade": str(r["summary"]["grade"]),
                "Status": str(r["summary"]["status"])
            })

        df_merit = pd.DataFrame(merit_rows)
        st.caption("Click the checkbox on any student's row below to view their full graded paper, transcribed answers, and deduction reasons.")
        event = st.dataframe(
            df_merit,
            use_container_width=True,
            hide_index=True,
            on_select="rerun",
            selection_mode="single-row",
            key=f"merit_table_{len(df_merit)}"
        )

        dl_col1, dl_col2 = st.columns(2)
        with dl_col1:
            csv_data = df_merit.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="📥 Download Merit List (.csv)",
                data=csv_data,
                file_name=f"Merit_List_{st.session_state.class_grade.replace(' ', '_')}.csv",
                mime="text/csv",
                use_container_width=True
            )
        with dl_col2:
            batch_doc = generate_printable_document(
                sorted_records,
                st.session_state.school_name,
                st.session_state.exam_title,
                st.session_state.subject_name,
                st.session_state.class_grade,
                title=f"Result_Cards_{len(sorted_records)}_Students"
            )
            st.download_button(
                label=f"📥 Download All {len(sorted_records)} Result Card(s) (Print/PDF)",
                data=batch_doc,
                file_name=f"Result_Cards_{len(sorted_records)}_Students.html",
                mime="text/html",
                type="primary",
                use_container_width=True
            )

        selected_rows = event.selection.rows if event and hasattr(event, "selection") else []
        chosen_idx = selected_rows[0] if selected_rows else (0 if len(sorted_records) == 1 else None)

        if chosen_idx is not None and chosen_idx < len(sorted_records):
            chosen_student = sorted_records[chosen_idx]
            s_info = chosen_student["student_info"]
            s_sum = chosen_student["summary"]

            st.markdown("---")
            st.subheader(f"Graded Paper Breakdown: {s_info.get('name', 'Unknown')} (Roll No: {s_info.get('roll_no', 'N/A')})")

            sm1, sm2, sm3, sm4 = st.columns(4)
            sm1.metric("Total Marks", f"{s_sum['total_obtained_marks']} / {s_sum['total_max_marks']}")
            sm2.metric("Percentage", f"{s_sum['percentage']}%")
            sm3.metric("Grade", s_sum["grade"])
            sm4.metric("Status", s_sum["status"])

            for q in chosen_student["questions"]:
                with st.container(border=True):
                    st.markdown(f"**{q['q_no']}: {q['question_summary']}** — **{q['obtained_marks']} / {q['max_marks']} Marks**")
                    st.markdown(f"**Transcribed Answer:** *{q['transcribed_answer']}*")
                    st.markdown(f"**Deduction / Marking Note:** {q['deduction_reason']}")

            st.info(f"**Examiner Remarks:** {s_sum['teacher_remarks']}")

            single_card_doc = generate_printable_document(
                [chosen_student],
                st.session_state.school_name,
                st.session_state.exam_title,
                st.session_state.subject_name,
                st.session_state.class_grade,
                title=f"Result_Card_{s_info.get('roll_no', 'Student')}"
            )
            st.download_button(
                label=f"📥 Download {s_info.get('name', 'Student')}'s Result Card (1 Page)",
                data=single_card_doc,
                file_name=f"Result_Card_{s_info.get('roll_no', 'Student')}.html",
                mime="text/html",
                use_container_width=True
            )

# ==========================================================
# SCREEN 3: RESULT CARD STUDIO
# ==========================================================
elif page == "🎓 Result Card Studio":
    st.header("Result Card Studio")

    if not st.session_state.graded_records:
        st.warning("No evaluated papers found. Upload and evaluate papers first.")
    else:
        options = [
            f"{i+1}. {r['student_info'].get('name', 'Unknown')} (Roll No: {r['student_info'].get('roll_no', 'N/A')}) — {r['summary']['grade']}"
            for i, r in enumerate(st.session_state.graded_records)
        ]
        selected_label = st.selectbox("Select Student:", options)
        selected_index = options.index(selected_label)
        selected_record = st.session_state.graded_records[selected_index]

        single_html = generate_printable_document(
            [selected_record],
            st.session_state.school_name,
            st.session_state.exam_title,
            st.session_state.subject_name,
            st.session_state.class_grade,
            title=f"Result_Card_{selected_record['student_info'].get('roll_no', 'Student')}"
        )

        st.components.v1.html(single_html, height=660, scrolling=True)

        c_btn1, c_btn2 = st.columns(2)
        with c_btn1:
            st.download_button(
                label="📥 Download This Result Card (1 Page)",
                data=single_html,
                file_name=f"Result_Card_{selected_record['student_info'].get('roll_no', 'Student')}.html",
                mime="text/html",
                type="primary",
                use_container_width=True
            )
        with c_btn2:
            all_html = generate_printable_document(
                st.session_state.graded_records,
                st.session_state.school_name,
                st.session_state.exam_title,
                st.session_state.subject_name,
                st.session_state.class_grade,
                title=f"All_Result_Cards_{len(st.session_state.graded_records)}_Students"
            )
            st.download_button(
                label=f"📥 Download All {len(st.session_state.graded_records)} Cards ({len(st.session_state.graded_records)} Pages)",
                data=all_html,
                file_name=f"All_Result_Cards_{len(st.session_state.graded_records)}_Students.html",
                mime="text/html",
                use_container_width=True
            )
