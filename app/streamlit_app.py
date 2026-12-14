"""Kenyan financial personas (FinAccess 2024).

Run: streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402

st.set_page_config(page_title="Kenyan financial personas", layout="centered")

QUESTIONS = {
    "Mobile money": "Do you use mobile money (e.g. M-Pesa)?",
    "Bank account": "Do you have a bank account?",
    "Mobile bank": "Do you use a mobile bank such as M-Shwari or KCB M-Pesa?",
    "SACCO": "Are you a SACCO member?",
    "Chama": "Do you belong to a chama?",
    "Fuliza": "Have you used Fuliza in the last year?",
    "Hustler Fund": "Have you borrowed from the Hustler Fund?",
    "Digital app loan": "Have you borrowed from a loan app (e.g. Tala, Branch)?",
    "Private insurance": "Do you have private insurance (not NHIF/SHA)?",
    "NHIF / SHA": "Are you a member of NHIF / SHA?",
    "NSSF": "Do you contribute to NSSF?",
    "Private pension": "Do you have a private pension?",
    "Investments": "Do you hold investments such as shares, bonds or a money market fund?",
    "Informal loan (shop, friends, moneylender)": "Have you borrowed from a shop, friends, family or a moneylender?",
    "Plans how to spend money": "Do you plan how to spend your money?",
    "Keeps money aside for emergencies": "Do you keep money aside for emergencies?",
    "Saves for old age": "Are you saving for old age?",
    "Could find emergency funds in 30 days": "Could you find money for an emergency within 30 days without much difficulty?",
    "No debt stress": "Have you been free of stress about debt in the last 3 months?",
    "Has defaulted on a loan": "Have you ever been late or failed to repay a loan?",
    "Saves for day-to-day needs": "Do you save for day-to-day needs?",
    "Saves for emergencies": "Do you save specifically for emergencies?",
    "Saves for education": "Do you save for education?",
    "Saves for business": "Do you save for a business?",
    "Saves for farming": "Do you save for farming?",
    "Smartphone": "Do you have a smartphone?",
    "Internet weekly or more": "Do you use the internet at least once a week?",
    "Confident with apps": "Can you use apps on a phone with ease?",
}


@st.cache_resource
def load():
    return joblib.load(config.MODEL_DIR / "personas.joblib")


b = load()
tree, feats, play, prof, overall, who, sizes = b["quiz"], b["features"], b["playbook"], b["profiles"], b["overall"], b["who"], b["sizes"]


def persona_card(name):
    p = play[name]
    st.subheader(name)
    st.caption(f"{sizes[name] / 1e6:.1f} million Kenyan adults ({sizes[name] / sizes.sum():.0%})")
    st.write(p["who"])
    st.markdown(f"**What they need:** {p['needs']}  \n**What to offer:** {p['offer']}  \n"
                f"**How to reach them:** {p['channel']}  \n**Watch out for:** {p['watch']}")
    diff = (prof[name] - overall).sort_values()
    t = pd.DataFrame({"This persona": prof[name], "All adults": overall})
    t = t.loc[list(diff.index[::-1][:5]) + list(diff.index[:3])]
    st.caption("Most and least typical behaviours")
    st.dataframe(t.style.format("{:.0%}"), use_container_width=True)


st.title("Which Kenyan money persona is this customer?")
st.write("Five personas from 19,750 adults in the FinAccess 2024 survey, built only from what people do with money.")
tab1, tab2, tab3 = st.tabs(["Quick quiz", "The five personas", "Full check"])

with tab1:
    t = tree.tree_
    if "node" not in st.session_state:
        st.session_state.node, st.session_state.answers = 0, []
    node = st.session_state.node
    if t.feature[node] >= 0:
        q = feats[t.feature[node]]
        st.markdown(f"**Question {len(st.session_state.answers) + 1}:** {QUESTIONS[q]}")
        c1, c2 = st.columns(2)
        if c1.button("Yes", use_container_width=True, type="primary"):
            st.session_state.answers.append((q, "Yes"))
            st.session_state.node = t.children_right[node]
            st.rerun()
        if c2.button("No", use_container_width=True):
            st.session_state.answers.append((q, "No"))
            st.session_state.node = t.children_left[node]
            st.rerun()
    else:
        dist = t.value[node][0] / t.value[node][0].sum()
        name = tree.classes_[int(np.argmax(dist))]
        persona_card(name)
        st.caption(f"Answers: " + "; ".join(f"{QUESTIONS[q]} {a}" for q, a in st.session_state.answers))
        st.caption(f"Similar customers in the survey were this persona {dist.max():.0%} of the time.")
    if st.session_state.answers and st.button("Start again"):
        st.session_state.node, st.session_state.answers = 0, []
        st.rerun()

with tab2:
    st.bar_chart(pd.DataFrame({"Adults (millions)": sizes / 1e6}), horizontal=True)
    pick = st.selectbox("Persona", list(play))
    persona_card(pick)
    st.caption("Who they are (not used to build the personas)")
    w = who.loc[[pick]].T.rename(columns={pick: "This persona"})
    st.dataframe(w.style.format(lambda v: f"{v:.0f}" if v > 1 else f"{v:.0%}"), use_container_width=True)

with tab3:
    st.write("Answer every question for the most accurate result.")
    cols = st.columns(2)
    x = np.array([[int(cols[i % 2].checkbox(QUESTIONS[f], key="full_" + f)) for i, f in enumerate(feats)]], dtype=float)
    post = pd.Series(b["mixture"].predict_proba(x)[0], index=b["names"]).sort_values(ascending=False)
    st.dataframe(post.rename("Probability").to_frame().style.format("{:.0%}"), use_container_width=True)
    persona_card(post.index[0])

st.caption("Data: FinAccess 2024 (CBK, KNBS, FSD Kenya). Personas from a latent class model; the quiz is a decision tree "
           "that matches it 91% of the time on survey areas it never saw.")
