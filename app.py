import streamlit as st
from src import rag_vanilla, rag_agentic


st.set_page_config(
    page_title="AI Medline Assistant",
    page_icon="🩺",
    layout="wide",
)

PRIMARY = "#1E5B7A"
ACCENT = "#E89B2C"
INK = "#0E1B26"
MUTED = "#5C6A73"
BG = "#F2F4F6"
CARD = "#FFFFFF"
SOFT = "#E7EEF2"

st.markdown(
    f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700&family=Fraunces:wght@400;600;700&display=swap');

html, body, [class*="css"] {{
  font-family: "Manrope", sans-serif;
  color: {INK};
}}

.app-root {{
  background: radial-gradient(1000px 480px at 15% -10%, #DCEFF6 0%, transparent 60%),
              radial-gradient(820px 360px at 95% 0%, #FFE6BF 0%, transparent 55%),
              {BG};
  padding: 2rem 3rem 3rem 3rem;
  border-radius: 24px;
}}

.banner {{
  background: linear-gradient(120deg, {PRIMARY} 0%, #1F6A8D 55%, #2B7FA3 100%);
  border-radius: 18px;
  padding: 1.75rem 2rem;
  color: #fff;
  box-shadow: 0 16px 32px rgba(14, 94, 111, 0.18);
}}

.banner h1 {{
  font-family: "Fraunces", serif;
  font-weight: 700;
  letter-spacing: -0.5px;
  margin: 0;
}}

.banner p {{
  margin: 0.4rem 0 0;
  color: #E9F7FA;
}}

.pill {{
  display: inline-flex;
  align-items: center;
  gap: 0.4rem;
  background: rgba(255, 255, 255, 0.16);
  border: 1px solid rgba(255, 255, 255, 0.25);
  padding: 0.35rem 0.75rem;
  border-radius: 999px;
  font-size: 0.85rem;
}}

.mode-pill {{
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
  background: {SOFT};
  border: 1px solid #D6DEE2;
  padding: 0.25rem 0.65rem;
  border-radius: 999px;
  font-size: 0.85rem;
  color: {INK};
}}

.mode-toggle {{
  display: inline-flex;
  align-items: center;
  background: {SOFT};
  border: 1px solid #D6DEE2;
  border-radius: 999px;
  padding: 0.2rem;
  gap: 0.2rem;
}}

.mode-option {{
  padding: 0.25rem 0.75rem;
  border-radius: 999px;
  font-size: 0.85rem;
  color: {MUTED};
}}

.mode-option.active {{
  background: {PRIMARY};
  color: #fff;
}}

.card {{
  background: {CARD};
  border-radius: 18px;
  padding: 1.5rem;
  box-shadow: 0 14px 32px rgba(11, 31, 42, 0.08);
  border: 1px solid #E7ECEE;
}}

.section-title {{
  font-size: 1.15rem;
  text-transform: uppercase;
  letter-spacing: 0.12rem;
  color: {MUTED};
  margin-bottom: 0.6rem;
}}

.answer-title {{
  font-family: "Fraunces", serif;
  font-size: 1.55rem;
  margin-bottom: 0.5rem;
}}

.helper {{
  font-size: 1.05rem;
  color: {MUTED};
  margin-top: -0.25rem;
}}

.chip {{
  display: inline-block;
  padding: 0.25rem 0.6rem;
  border-radius: 999px;
  background: {SOFT};
  color: {INK};
  font-size: 0.8rem;
  margin-right: 0.35rem;
  margin-bottom: 0.35rem;
}}

.prompt-area div[data-testid="stButton"] > button {{
  background: {SOFT};
  color: {INK};
  border: 1px solid #D6DEE2;
  border-radius: 999px;
  padding: 0.35rem 0.75rem;
  font-weight: 500;
}}

.prompt-area div[data-testid="stButton"] > button:hover {{
  background: #DDE7ED;
}}

.evidence-list a {{
  color: {PRIMARY};
  text-decoration: none;
}}

.evidence-list li {{
  margin-bottom: 0.5rem;
}}

.muted {{
  color: {MUTED};
}}

.divider {{
  height: 1px;
  background: #E1E6E9;
  margin: 1.25rem 0;
}}

.response-body {{
  font-size: 1.05rem;
}}

div[data-testid="stTextArea"] textarea {{
  border-radius: 14px;
  border: 1px solid #D6DEE2;
  padding: 0.85rem;
  min-height: 150px;
  background: #FBFCFD;
  font-size: 1.05rem;
}}

div[data-testid="stTextInput"] input {{
  border-radius: 12px;
  border: 1px solid #D6DEE2;
  padding: 0.65rem 0.75rem;
  background: #FBFCFD;
  font-size: 1.02rem;
}}

div[data-testid="stButton"] > button {{
  background: {PRIMARY};
  color: #fff;
  border: 0;
  border-radius: 999px;
  padding: 0.6rem 1.2rem;
  font-weight: 600;
}}

div[data-testid="stButton"] > button:hover {{
  background: #184E68;
}}
</style>
""",
    unsafe_allow_html=True,
)


def parse_sections(text: str):
    sections = {}
    current = None
    buffer = []
    for raw in text.splitlines():
        line = raw.strip()
        if line.endswith("----"):
            if current and buffer:
                sections[current] = "\n".join(buffer).strip()
                buffer = []
            current = line.replace("----", "").strip()
            continue
        if current is None:
            continue
        buffer.append(raw)
    if current and buffer:
        sections[current] = "\n".join(buffer).strip()
    return sections


def set_prompt(prompt: str):
    st.session_state.question_input = prompt


with st.container():
    st.markdown('<div class="app-root">', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="banner">
          <div class="pill">MedlinePlus · Evidence-grounded RAG</div>
          <h1>AI Medline Assistant</h1>
          <p>Clinical-quality summaries with traceable evidence, powered by your MedlinePlus index.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")
    col1, col2 = st.columns([1.15, 1])

    with col1:
        if "question_input" not in st.session_state:
            st.session_state.question_input = ""

        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Ask</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="helper">Describe a condition, symptom, or prevention topic. '
            'Keep it short and specific.</div>',
            unsafe_allow_html=True,
        )
        st.write("")
        follow_up = False
        with st.form("ask-form", clear_on_submit=False):
            question = st.text_area(
                "Ask a health question",
                placeholder="Example: What are the risk factors for cardiovascular disease?",
                height=150,
                label_visibility="collapsed",
                key="question_input",
            )
            follow_up = st.checkbox("Enable follow-up mode (use prior answers for context)")
            submit = st.form_submit_button("Get evidence-based answer")
        vanilla_class = "mode-option active" if not follow_up else "mode-option"
        agentic_class = "mode-option active" if follow_up else "mode-option"
        st.markdown(
            f'<div class="mode-toggle">'
            f'<span class="{vanilla_class}">Vanilla</span>'
            f'<span class="{agentic_class}">Agentic</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)

        st.write("")
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Quick prompts</div>', unsafe_allow_html=True)
        st.markdown('<div class="prompt-area">', unsafe_allow_html=True)
        prompts = [
            "Causes of diabetes",
            "Hypertension risk factors",
            "Preventing heart disease",
            "Stroke warning signs",
        ]
        cols = st.columns(2)
        for idx, prompt in enumerate(prompts):
            with cols[idx % 2]:
                st.button(
                    prompt,
                    key=f"prompt_{idx}",
                    on_click=set_prompt,
                    args=(prompt,),
                )
        st.markdown("</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

        st.write("")
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Notes</div>', unsafe_allow_html=True)
        st.markdown(
            """
            - Answers are grounded in MedlinePlus excerpts.
            - This tool does not provide medical diagnosis.
            - For urgent symptoms, seek immediate care.
            """,
        )
        clear_history = st.button("Clear conversation")
        if clear_history:
            st.session_state.agentic_history = []
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Response</div>', unsafe_allow_html=True)
        st.markdown('<div class="response-body">', unsafe_allow_html=True)
        if "agentic_history" not in st.session_state:
            st.session_state.agentic_history = []
        if "last_result" not in st.session_state:
            st.session_state.last_result = ""

        if submit and question.strip():
            with st.spinner("Retrieving evidence and drafting response..."):
                if follow_up:
                    history_text = "\n".join(
                        [f"User: {h['user']}\nAssistant: {h['assistant']}" for h in st.session_state.agentic_history]
                    )
                    result = rag_agentic.answer(question.strip(), history=history_text)
                    st.session_state.agentic_history.append(
                        {"user": question.strip(), "assistant": result}
                    )
                else:
                    result = rag_vanilla.answer(question.strip())

            st.session_state.last_result = result

        result = st.session_state.last_result
        if result:
            sections = parse_sections(result)
            if not sections:
                st.markdown(result)
            else:
                if "Answer" in sections:
                    st.markdown('<div class="answer-title">Answer</div>', unsafe_allow_html=True)
                    st.markdown(sections["Answer"])
                    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
                if "Mechanism/Why it matters" in sections:
                    st.markdown("**Mechanism / Why it matters**")
                    st.markdown(sections["Mechanism/Why it matters"])
                if "General guidance" in sections:
                    st.markdown("**General guidance**")
                    st.markdown(sections["General guidance"])
                if "When to consult a clinician" in sections:
                    st.markdown("**When to consult a clinician**")
                    st.markdown(sections["When to consult a clinician"])
                if "Evidence bullets" in sections:
                    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
                    st.markdown("**Evidence**")
                    st.markdown(sections["Evidence bullets"])
        else:
            st.markdown(
                '<div class="muted">Your answer will appear here once you ask a question.</div>',
                unsafe_allow_html=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)
