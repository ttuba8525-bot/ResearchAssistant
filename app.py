import streamlit as st
import os
from langchain_core.messages import HumanMessage


# Set API Keys
# (Replace with your own keys or use environment variables)
os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]
os.environ["TAVILY_API_KEY"] = st.secrets["TAVILY_API_KEY"]
from graph import app
st.write("Groq Key Exists:", "GROQ_API_KEY" in st.secrets)
st.write("Tavily Key Exists:", "TAVILY_API_KEY" in st.secrets)
# -------------------------------
# LangGraph app should already be compiled
# app = builder.compile()
# -------------------------------

st.set_page_config(
    page_title="Research Assistant",
    page_icon="📚",
    layout="wide"
)

st.title("📚 AI Research Assistant")
st.write("Powered by LangGraph + GROQ + Tavily")

domain = st.text_input(
    "Research Domain",
    placeholder="Artificial Intelligence in Healthcare"
)

problem = st.text_area(
    "Research Problem",
    placeholder="Early detection of lung cancer using Deep Learning",
    height=150
)

if st.button("🚀 Generate Research"):

    if domain == "" or problem == "":
        st.warning("Please enter both Domain and Research Problem.")
        st.stop()

    initial_state = {
        "domain": domain,
        "basic_problem": problem,
        "messages": [
            HumanMessage(
                content=f"Analyze this problem: {problem}"
            )
        ],
        "research_gaps": [],
        "paper_draft": {},
        "next_step": ""
    }

    with st.spinner("Searching latest papers..."):

        result = app.invoke(initial_state)

    st.success("Research Completed")

    st.divider()

    st.subheader("📖 Research Summary")

    if len(result["messages"]) > 0:
        st.write(result["messages"][0].content)

    st.divider()

    st.subheader("🔍 Research Gaps")

    if len(result["research_gaps"]) > 0:
        for gap in result["research_gaps"]:
            st.write("•", gap)

    st.divider()

    st.subheader("📝 Generated Paper")

    st.write(result["paper_draft"]["full_report"])

    st.download_button(
        "⬇ Download Paper",
        result["paper_draft"]["full_report"],
        file_name="research_paper.txt"
    )
