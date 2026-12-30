import io
import os

import streamlit as st

import buffers
import microbiome as mb

st.set_page_config(page_title="IBD Microbiome Lab Assistant", layout="wide")
st.title("IBD Gut Microbiome Classifier and Lab Assistant")
st.caption("Research prototype. Not for diagnosis.")


def secret(name, default=None):
    try:
        return st.secrets[name]
    except (KeyError, FileNotFoundError):
        return os.getenv(name, default)


def results_text(r):
    if not r:
        return ""
    return (f"Patients: {r['patients']}, samples: {r['samples']}, best model: {r['best']}\n"
            f"Scores:\n{r['scores'].to_string()}\n"
            f"Confusion matrix (rows true):\n{r['confusion'].to_string()}\n"
            f"Top species (mean |SHAP|):\n{r['importance'].head(10).to_string()}")


@st.cache_resource(show_spinner="Loading assistant...")
def get_graph(key, model, summary):
    from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
    from langchain_groq import ChatGroq

    import assistant

    llm = ChatGroq(api_key=key, model=model, temperature=0)
    return assistant.build_graph(llm, assistant.build_index(FastEmbedEmbeddings()), summary)


saved = mb.load_results()
tab_results, tab_chat, tab_buffer = st.tabs(["Results", "Lab assistant", "Buffer calculator"])

with tab_results:
    if saved:
        st.write(f"{saved['samples']} samples from {saved['patients']} patients. "
                 f"Best model: {saved['best']}.")
        st.subheader("Patient-grouped cross-validation")
        st.dataframe(saved["scores"].round(3))
        st.subheader("Confusion matrix (rows are true labels)")
        st.dataframe(saved["confusion"])
        st.subheader("Species the model relies on most (SHAP)")
        st.bar_chart(saved["importance"].head(15))
        st.caption("Importance does not show direction or cause.")
        st.subheader("Sample quality checks")
        st.dataframe(saved["qc_summary"])
        report = io.BytesIO()
        import pandas as pd
        with pd.ExcelWriter(report, engine="openpyxl") as xl:
            for name in ["scores", "confusion", "importance", "qc_summary"]:
                saved[name].to_excel(xl, sheet_name=name)
        st.download_button("Download Excel report", report.getvalue(), "ibd_report.xlsx")
    else:
        st.info("No results yet. Run: python train.py PROFILES METADATA")

with tab_chat:
    key = secret("GROQ_API_KEY")
    if not key:
        st.info("Add GROQ_API_KEY to Streamlit secrets to use the assistant.")
    else:
        st.caption("Try: 'How should stool samples be stored?' or "
                   "'How much Tris base for 100 mL of 1 M?' Do not enter patient data.")
        question = st.text_input("Question", max_chars=500)
        if st.button("Ask") and question:
            try:
                graph = get_graph(key, secret("GROQ_MODEL", "openai/gpt-oss-120b"),
                                  results_text(saved))
                out = graph.invoke({"question": question})
                st.write(out["answer"])
                st.caption(f"Route used: {out['route']}")
                for source, text in out.get("sources", []):
                    with st.expander(source):
                        st.text(text)
            except Exception as error:
                st.error(f"The assistant failed: {type(error).__name__}: {error}")

with tab_buffer:
    st.subheader("Mass of solid needed")
    mw = st.number_input("Molecular weight (g/mol)", 1.0, value=121.14)
    molar = st.number_input("Target concentration (mol/L)", 0.0, value=1.0)
    ml = st.number_input("Final volume (mL)", 0.0, value=100.0)
    st.write(f"Weigh **{buffers.grams_needed(mw, molar, ml):.3f} g**, make up to {ml:g} mL.")
    st.subheader("Dilution (C1V1 = C2V2)")
    c1 = st.number_input("Stock concentration", 0.001, value=1.0)
    c2 = st.number_input("Final concentration (same unit)", 0.0, value=0.01)
    v2 = st.number_input("Final volume needed (mL)", 0.0, value=100.0)
    try:
        st.write(f"Take **{buffers.stock_volume(c1, c2, v2):.3f} mL** of stock, "
                 f"make up to {v2:g} mL.")
    except ValueError as error:
        st.error(str(error))
