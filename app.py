
import streamlit as st
from streamlit_mic_recorder import speech_to_text
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Configuration
CSV_FILE = "Bursary_Bilingual_FAQ_Knowledge_Base (2).csv"
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

st.set_page_config(
    page_title="Greenfield University Bursary Helpdesk",
    page_icon="🎓",
    layout="centered"
)

# Interpret CSV Boolean values correctly
def is_true(value):
    return str(value).strip().lower() in ["true", "1", "yes"]

# Load FAQ information and language model
@st.cache_resource
def load_resources():
    data = pd.read_csv(CSV_FILE)
    model = SentenceTransformer(MODEL_NAME)
    rows = []

    for _, faq in data.iterrows():
        common = {
            "FAQ ID": faq["FAQ ID"],
            "Verified": faq["Verified"],
            "Requires Escalation": faq["Requires Escalation"]
        }

        rows.append({
            **common,
            "Question": faq["Question (English)"],
            "Language": "English"
        })

        rows.append({
            **common,
            "Question": faq["Question (Pidgin)"],
            "Language": "Pidgin"
        })

    # Additional English installment-payment expressions
    installment_phrases = [
        "Can I split my tuition payment into smaller amounts?",
        "Can I pay my school fees in installments?",
        "Is it possible to pay my tuition little by little?",
        "Can I make partial payments toward my tuition?",
        "Can I pay my university fees in separate payments?",
        "Does the university allow payment plans?",
        "Can I spread my tuition payments over several weeks?",
        "I cannot afford to pay all my school fees at once. What can I do?",
        "Can I pay part of my tuition now and the rest later?",
        "Is there an installment plan for school fees?"
    ]

    faq007 = data[data["FAQ ID"] == "FAQ007"].iloc[0]

    for phrase in installment_phrases:
        rows.append({
            "FAQ ID": "FAQ007",
            "Question": phrase,
            "Language": "English",
            "Verified": faq007["Verified"],
            "Requires Escalation": faq007["Requires Escalation"]
        })

    # Additional Pidgin payment-not-showing expressions
    payment_phrases = [
        "I don transfer money but e never show for my account.",
        "I don make payment but my school account never update.",
        "My bank don debit me but school fees still dey show.",
        "I don pay school fees but dem never confirm am."
    ]

    faq008 = data[data["FAQ ID"] == "FAQ008"].iloc[0]

    for phrase in payment_phrases:
        rows.append({
            "FAQ ID": "FAQ008",
            "Question": phrase,
            "Language": "Pidgin",
            "Verified": faq008["Verified"],
            "Requires Escalation": faq008["Requires Escalation"]
        })

    search_data = pd.DataFrame(rows)
    questions = search_data["Question"].tolist()

    embeddings = model.encode(
        questions,
        convert_to_tensor=False,
        show_progress_bar=False
    )

    return data, model, search_data, embeddings


# Improved FAQ matching engine
def find_faq(user_question, search_data, embeddings, model):
    user_embedding = model.encode([user_question])

    scores = cosine_similarity(
        user_embedding, embeddings
    )[0]

    adjusted_scores = scores.copy()
    question = user_question.lower()

    missing_signals = [
        "no show", "never show", "never reflect",
        "no reflect", "never update", "still dey show",
        "payment missing"
    ]

    payment_made_signals = [
        "don pay", "bank don debit", "money don leave",
        "don transfer", "i have paid", "i paid"
    ]

    payment_missing = any(
        phrase in question for phrase in missing_signals
    )

    payment_made = any(
        phrase in question for phrase in payment_made_signals
    )

    payment_not_showing = (
        payment_missing and "payment" in question
    ) or (payment_made and payment_missing)

    if payment_not_showing:
        for i, row in search_data.iterrows():
            if row["FAQ ID"] == "FAQ008":
                adjusted_scores[i] += 0.15

    best_index = adjusted_scores.argmax()

    return (
        search_data.iloc[best_index],
        float(scores[best_index])
    )


# Response safeguards and answer retrieval
def make_response(faq, data, language):
    original = data[
        data["FAQ ID"] == faq["FAQ ID"]
    ].iloc[0]

    if not is_true(original["Verified"]):
        if language == "Pidgin":
            return (
                "Abeg, this information never get official "
                "confirmation yet. Please contact the Bursary "
                "Office for accurate guidance."
            )

        return (
            "This information has not yet been officially "
            "verified. Please contact the Bursary Office "
            "for accurate guidance."
        )

    if is_true(original["Requires Escalation"]):
        if language == "Pidgin":
            return (
                "This matter needs help from the Bursary Office. "
                "Abeg, contact their team for further assistance."
            )

        return (
            "This matter requires assistance from the Bursary "
            "Office. Please contact their team for further help."
        )

    if language == "Pidgin":
        return original["Answer (Pidgin)"]

    return original["Answer (English)"]


# Load application resources
try:
    data, model, search_data, embeddings = load_resources()

except Exception as error:
    st.error(f"Unable to load chatbot resources: {error}")
    st.stop()


# Redesigned application styling
st.markdown("""
<style>
    .stApp {
        background-color: #EDF3F8;
        color: #24364B;
    }

    [data-testid="stAppViewContainer"] {
        background-color: #EDF3F8;
    }

    [data-testid="stHeader"] {
        background: rgba(237, 243, 248, 0.85);
    }

    .block-container {
        max-width: 850px;
        padding-top: 2.2rem;
        padding-bottom: 3rem;
    }

    h1 {
        color: #17365D !important;
        font-weight: 750;
    }

    h2, h3 {
        color: #315B7D !important;
    }

    p, label, .stMarkdown {
        color: #24364B;
    }

    [data-testid="stWidgetLabel"] p {
        color: #17365D !important;
        font-weight: 600;
    }

    .stTextInput input {
        background-color: #FFFFFF;
        color: #24364B;
        border: 1px solid #B8C9D9;
        border-radius: 9px;
    }

    div[data-baseweb="select"] > div {
        background-color: #FFFFFF;
        border-color: #B8C9D9;
        color: #24364B;
        border-radius: 9px;
    }

    .stButton > button,
    .stFormSubmitButton > button {
        background-color: #174A72;
        color: #FFFFFF !important;
        border-radius: 9px;
        border: none;
        padding: 0.65rem 1.5rem;
        font-weight: 600;
    }

    .stButton > button:hover,
    .stFormSubmitButton > button:hover {
        background-color: #315B7D;
        color: #FFFFFF !important;
        border: none;
    }

    [data-testid="stAlert"] {
        border-radius: 10px;
    }

    [data-testid="stCaptionContainer"] {
        color: #52677D;
    }

    footer {
        visibility: hidden;
    }
</style>
""", unsafe_allow_html=True)


# Page design
st.title("🎓 Greenfield University")
st.subheader("Bursary Bilingual Helpdesk")

st.write(
    "Welcome! Ask questions about tuition, payments, "
    "scholarships, refunds, and other bursary matters."
)

st.markdown("""
<div style="
    background-color: #E2EDF7;
    color: #17365D;
    padding: 16px 19px;
    border-radius: 10px;
    border-left: 5px solid #315B7D;
    margin-bottom: 20px;
">
<strong>Prototype notice</strong><br>
This is an illustrative prototype. Its FAQ information
has not yet been officially verified by the university.
</div>
""", unsafe_allow_html=True)


# Language selection
language_choice = st.selectbox(
    "Choose your preferred language:",
    ["English", "Nigerian Pidgin"]
)

language = (
    "Pidgin" if language_choice == "Nigerian Pidgin"
    else "English"
)

if language == "English":
    st.write("How can we help you today?")
    question_label = "Enter your question:"
    button_label = "Send Question"
else:
    st.write("How we fit help you today?")
    question_label = "Ask your question:"
    button_label = "Send Question"




# Student question

if language == "English":
    spoken_question = speech_to_text(
        language="en",
        start_prompt="🎤 Start speaking",
        stop_prompt="⏹️ Stop recording",
        key="speech_input"
    )

    if spoken_question and spoken_question.strip():
        st.session_state["user_question"] = spoken_question

else:
    st.caption("For Nigerian Pidgin, please type your question.")

user_question = st.text_input(
    question_label,
    key="user_question"
)




# Process student question
if st.button(button_label):
    if user_question.strip():
        with st.spinner("Finding the most relevant FAQ..."):
            faq, score = find_faq(
                user_question,
                search_data,
                embeddings,
                model
            )

            response = make_response(
                faq, data, language
            )

        st.session_state["last_result"] = {
            "question": user_question,
            "faq_id": faq["FAQ ID"],
            "response": response
        }

    else:
        st.warning("Please enter a question first.")


# Display response
if "last_result" in st.session_state:
    result = st.session_state["last_result"]

    with st.container(border=True):
        st.markdown("### Your question")
        st.write(result["question"])

        st.markdown("### Bursary Helpdesk Response")
        st.write(result["response"])

        st.caption(
            f"Prototype FAQ reference: {result['faq_id']}"
        )

        st.caption(
            "Similarity score is a retrieval measure, "
            "not a probability of correctness."
        )

    # Feedback
    with st.form("feedback_form"):
        feedback = st.radio(
            "Was this response helpful?",
            ["Yes", "No"],
            horizontal=True
        )

        submitted = st.form_submit_button("Submit Feedback")

        if submitted:
            st.success("Thank you for your feedback!")


st.divider()
st.markdown("""
<div style="
    background-color: #FFFFFF;
    color: #24364B;
    border: 2px solid #B8C9D9;
    border-radius: 10px;
    padding: 18px;
    margin-top: 15px;
">
    <h3 style="color: #24364B;">🔒 Privacy and Data Protection</h3>
    <p style="color: #24364B; font-size: 16px; line-height: 1.6;">
        This is a demonstration prototype. When you use the microphone,
        your spoken question may be sent to Google's speech-recognition
        service for transcription. Please do not share passwords, bank
        details, or other sensitive personal information. You can type
        your question instead.
    </p>
</div>
""", unsafe_allow_html=True)
st.caption(
    "Greenfield University | Bursary Helpdesk Prototype"
)
