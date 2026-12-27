"""Page 7 - AI Supply Chain Assistant."""
from __future__ import annotations

import streamlit as st

from backend.services import loader
from frontend.theme import ACCENT, MUTED, note, section

EXAMPLES = [
    "Which suppliers are highest risk?",
    "Which shipments are likely to be late?",
    "What is the stockout risk next month?",
    "Why did SUP-020 risk increase?",
    "What is the best alternative supplier for product 365?",
    "What should procurement do next?",
]


def render() -> None:
    st.title("AI Supply Chain Assistant")
    st.caption("Answers are grounded in the database and the trained models. Numbers are computed first, "
               "then explained.")

    a = loader.assistant()
    state = st.session_state.setdefault("chat", [])

    c1, c2 = st.columns([3, 1])
    with c2:
        st.markdown(f"**Provider:** `{a.llm.provider}`")
        st.markdown(f"**LLM available:** `{a.llm.available}`")
        if not a.llm.available:
            st.caption("No LLM key configured - answers use the deterministic grounded template.")
    with c1:
        question = st.text_input("Ask about suppliers, shipments, inventory or decisions",
                                 placeholder="e.g. Which suppliers are highest risk?")
        cols = st.columns(3)
        for i, ex in enumerate(EXAMPLES[:3]):
            if cols[i].button(ex, width="stretch"):
                question = ex
        cols2 = st.columns(3)
        for i, ex in enumerate(EXAMPLES[3:]):
            if cols2[i].button(ex, width="stretch"):
                question = ex

    if question:
        with st.spinner("Retrieving records and computing facts..."):
            result = a.answer(question)
        state.append(result)

    for item in reversed(state):
        st.markdown("---")
        st.markdown(f"**Q:** {item['question']}")
        st.markdown(item["answer"])
        meta = (f"intent `{item['intent']}` | grounding `{item['grounding']}` | "
                f"llm_used `{item['llm_used']}`")
        st.caption(meta)
        with st.expander("Supporting records and computed facts"):
            st.markdown("**References**")
            for ref in item["references"]:
                st.markdown(f"- `{ref['id']}` ({ref['ref']['table']} / {ref['ref']['key']}) "
                            f"score {ref['score']}")
            st.markdown("**Facts used**")
            st.json(item["facts"])
            st.markdown("**Caveats**")
            for cav in item["caveats"]:
                st.markdown(f"- {cav}")
    note("The assistant never generates a number: facts are computed from SQL and model artifacts first, and "
         "an LLM answer is rejected automatically if it contains a number that is not in those facts.")
