import streamlit as st
from env.environment import EmailTriageEnv
from env.models import Action

# ---------------------------
# Page Config
# ---------------------------
st.set_page_config(page_title="AI Email Triage", page_icon="📧")

st.title("📧 AI Email Triage Environment")

# ---------------------------
# Initialize Environment (persistent)
# ---------------------------
if "env" not in st.session_state:
    st.session_state.env = EmailTriageEnv()
    st.session_state.obs = st.session_state.env.reset()

env = st.session_state.env
obs = st.session_state.obs

# ---------------------------
# Display Email
# ---------------------------
st.subheader("📨 Incoming Email")

st.markdown(f"**Subject:** {obs.email.subject}")
st.markdown(f"**Body:** {obs.email.body}")

# ---------------------------
# User Inputs
# ---------------------------
st.subheader("🧠 Agent Action")

category = st.selectbox(
    "Category",
    ["bug", "billing", "feature", "spam"]
)

priority = st.selectbox(
    "Priority",
    ["low", "medium", "high"]
)

response = st.text_area(
    "Response",
    placeholder="Write a helpful reply..."
)

# ---------------------------
# Buttons
# ---------------------------
col1, col2 = st.columns(2)

with col1:
    submit = st.button("✅ Submit")

with col2:
    next_email = st.button("➡️ Next Email")

# ---------------------------
# Handle Submit
# ---------------------------
if submit:
    action = Action(
        category=category,
        priority=priority,
        extracted_entities={"keywords": []},
        response=response
    )

    _, reward, _, _ = env.step(action)

    st.subheader("📊 Result")

    st.success(f"Score: {reward.score:.2f}")

    if reward.score > 0.8:
        st.balloons()

    if reward.feedback:
        st.warning(f"Feedback: {reward.feedback}")
    else:
        st.info("Perfect response 🎯")

# ---------------------------
# Handle Next Email
# ---------------------------
if next_email:
    st.session_state.obs = env.reset()
    st.rerun()
