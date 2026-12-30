"""LangGraph lab assistant: route a question to SOP search, results or buffer maths."""
import re
from pathlib import Path
from typing import Literal, Optional, TypedDict

from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

import buffers


class Route(BaseModel):
    route: Literal["sop", "results", "buffer"]


class BufferRequest(BaseModel):
    chemical: str
    concentration: Optional[float] = None
    unit: Optional[Literal["M", "mM", "uM"]] = None
    volume_ml: Optional[float] = None
    molecular_weight: Optional[float] = None


class State(TypedDict, total=False):
    question: str
    route: str
    answer: str
    sources: list


def build_index(embeddings, folder="docs"):
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=80)
    texts, metas = [], []
    for path in sorted(Path(folder).glob("*.md")):
        for chunk in splitter.split_text(path.read_text(encoding="utf-8")):
            texts.append(chunk)
            metas.append({"source": path.name})
    return FAISS.from_texts(texts, embeddings, metadatas=metas)


def build_graph(llm, index, results_text):
    def router(state):
        choice = llm.with_structured_output(Route).invoke(
            "Choose a route. sop: lab procedures, samples, storage, the project. "
            "results: model scores or species. buffer: how much chemical to weigh.\n"
            f"Question: {state['question']}")
        return {"route": choice.route}

    def sop(state):
        docs = index.similarity_search(state["question"], k=4)
        context = "\n---\n".join(d.page_content for d in docs)
        reply = llm.invoke(
            "Answer only from the context. If it is not there, say you do not know. "
            "The SOP is an unvalidated draft; say so if you quote a procedure.\n"
            f"Context:\n{context}\n\nQuestion: {state['question']}")
        return {"answer": reply.content,
                "sources": [(d.metadata["source"], d.page_content) for d in docs]}

    def results(state):
        if not results_text:
            return {"answer": "There are no saved model results yet. Run train.py first."}
        reply = llm.invoke(
            "Explain these results in plain English using only the numbers given. "
            "Compare with the baseline. This is not diagnostic, and SHAP importance "
            "shows neither cause nor direction.\n"
            f"{results_text}\n\nQuestion: {state['question']}")
        return {"answer": reply.content}

    def buffer(state):
        req = llm.with_structured_output(BufferRequest).invoke(
            "Extract the values exactly as written. Do not convert or guess. "
            f"Leave missing values empty.\nRequest: {state['question']}")
        name = req.chemical.strip().lower()
        stated = [float(n) for n in re.findall(r"\d+(?:\.\d+)?", state["question"])]
        # Only accept a molecular weight the user actually typed.
        mw = req.molecular_weight if req.molecular_weight in stated else None
        mw = mw or buffers.MOLECULAR_WEIGHTS.get(name)
        if None in (req.concentration, req.unit, req.volume_ml) or mw is None:
            return {"answer": "Please give the exact chemical form, concentration (M, mM "
                              "or uM), volume in mL, and molecular weight from the bottle."}
        grams = buffers.grams_needed(
            mw, req.concentration * buffers.TO_MOLAR[req.unit], req.volume_ml)
        return {"answer": f"Weigh {grams:.4g} g of {req.chemical} (molecular weight {mw}) "
                          f"and make up to {req.volume_ml:g} mL for {req.concentration:g} "
                          f"{req.unit}. Check the bottle label and adjust pH if required."}

    graph = StateGraph(State)
    for name, node in [("router", router), ("sop", sop),
                       ("results", results), ("buffer", buffer)]:
        graph.add_node(name, node)
    graph.add_edge(START, "router")
    graph.add_conditional_edges("router", lambda s: s["route"], ["sop", "results", "buffer"])
    for name in ["sop", "results", "buffer"]:
        graph.add_edge(name, END)
    return graph.compile()
