"""
NOTEORIOUS Streamlit app.

Tabs:
    Process  - upload a page, review every sentence, save to the library
    Graph    - knowledge graph of the current page or saved notes
    Study    - summary, flashcards and (adaptive) quiz from accepted sentences
    Review   - spaced-repetition flashcard review and progress
    Ask      - questions answered from your notes, with citations
    Library  - saved notes, review status, exports
"""

import os
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st  # noqa: E402

from app.config import settings  # noqa: E402
from app.extraction import Triple  # noqa: E402
from app.graph_visualizer import draw_knowledge_graph  # noqa: E402
from app.knowledge import KnowledgeGraphBuilder  # noqa: E402

st.set_page_config(page_title="NOTEORIOUS", page_icon="📝", layout="wide")

ACTION_STYLE = {
    "ACCEPT": ("success", "✓ ACCEPT · high reliability"),
    "VERIFY": ("warning", "⚠ VERIFY · check this statement"),
    "ASK": ("error", "✕ ASK · please confirm what you wrote"),
}
VERDICT_ICON = {"SUPPORTED": "✓", "UNVERIFIABLE": "?", "CONTRADICTED": "✕"}
STATUS_LABELS = {"accepted": "Accept", "pending": "Review later", "rejected": "Reject"}


# ---------------------------------------------------------------------------
# Cached heavy resources (loaded once per server process)
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading text detector (PaddleOCR)...")
def load_detector():
    from app.line_detector import TextLineDetector
    return TextLineDetector()


@st.cache_resource(show_spinner="Loading handwriting model (TrOCR)...")
def load_recognizer():
    from app.ocr import get_recognizer
    return get_recognizer()


@st.cache_resource(show_spinner="Loading sentence embeddings...")
def load_embedder():
    from app.semantic_consistency import get_embedder
    return get_embedder()


@st.cache_resource
def load_store():
    from app.store import NoteStore
    return NoteStore(settings.db_path, load_embedder())


@st.cache_resource(show_spinner=False)
def preload_models():
    """Load all models once, in an order known to work on macOS."""
    load_recognizer()      # TrOCR (PyTorch) first ...
    load_detector()        # ... then PaddleOCR ...
    load_embedder()        # ... then MiniLM
    return True


def current_llm():
    if not st.session_state.get("use_llm", True):
        return None
    from app.llm import get_llm
    return get_llm(
        st.session_state.get("llm_model") or None,
        provider=st.session_state.get("llm_provider", settings.llm_provider),
        api_key=st.session_state.get("llm_api_key") or None,
    )


@st.cache_data(ttl=60, show_spinner=False)
def _available_models(provider, api_key):
    from app.llm import make_client
    try:
        return make_client(provider, api_key=api_key or None).list_models()
    except Exception:
        return []


def build_pipeline(with_vision: bool):
    from app.pipeline import HandwritingPipeline

    settings.llm_ocr_correction = st.session_state.get("llm_correction", True)
    return HandwritingPipeline(
        detector=load_detector() if with_vision else _NoVision(),
        recognizer=load_recognizer() if with_vision else _NoVision(),
        embedder=load_embedder(),
        llm=current_llm(),
        preprocess=st.session_state.get("preprocess", False),
    )


class _NoVision:
    """Placeholder so typed-text analysis doesn't load the OCR models."""

    def detect(self, *_):
        return []

    def recognize(self, *_):
        raise RuntimeError("OCR not loaded")


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

def sidebar():
    import os

    from app.llm import PROVIDERS, get_llm

    st.sidebar.header("⚙️ Settings")
    st.sidebar.toggle("Use LLM", value=settings.use_llm, key="use_llm")

    if st.session_state.use_llm:
        names = list(PROVIDERS)
        default_provider = settings.llm_provider if settings.llm_provider in names else "ollama"
        provider = st.sidebar.selectbox(
            "LLM provider", names, index=names.index(default_provider),
            format_func=lambda n: PROVIDERS[n]["label"], key="llm_provider",
        )
        preset = PROVIDERS[provider]

        if provider != "ollama":
            env_key = settings.llm_api_key or (os.getenv(preset["key_env"], "") if preset["key_env"] else "")
            st.sidebar.text_input("API key", value=env_key, type="password", key="llm_api_key",
                                  help="Stays on this computer; sent only to the provider.")
            if preset.get("signup"):
                st.sidebar.caption(f"Free key: {preset['signup']}")
            st.sidebar.caption("⚠️ Note text is sent to this provider.")

        models = _available_models(provider, st.session_state.get("llm_api_key", ""))
        if models:
            wanted = settings.llm_model or preset["model"]
            index = models.index(wanted) if wanted in models else None
            st.sidebar.selectbox("Model", models, index=index, key="llm_model",
                                 placeholder="Provider default")
        llm = current_llm()
        if llm:
            st.sidebar.success(f"Connected: {llm.name}")
        elif provider == "ollama":
            st.sidebar.warning(
                f"Ollama not reachable at {settings.ollama_url} (or model not pulled). "
                "Running with rule-based fallbacks."
            )
        else:
            st.sidebar.warning("Not connected: check the API key. Running with rule-based fallbacks.")

        if st.sidebar.button("Reconnect"):
            _available_models.clear()
            get_llm(st.session_state.get("llm_model") or None, refresh=True,
                    provider=provider, api_key=st.session_state.get("llm_api_key") or None)
            st.rerun()

        st.sidebar.toggle("LLM OCR correction", value=settings.llm_ocr_correction,
                          key="llm_correction")

    st.sidebar.toggle("Preprocess page (ruling removal, contrast)",
                      value=settings.preprocess, key="preprocess")

    llm = current_llm()
    st.sidebar.caption(
        f"Relations: {'LLM' if llm else 'regex rules'} · "
        f"Fact check: {'LLM' if llm else 'Solar System rules'}"
    )


# ---------------------------------------------------------------------------
# Process tab
# ---------------------------------------------------------------------------

def render_sentence(i, line, physical, previous_section):
    if line.get("section") and line["section"] != previous_section:
        st.subheader(line["section"])
    st.divider()
    left, right = st.columns([3, 2])

    with left:
        st.markdown(f"**Sentence {line['line_number']}**")
        st.text_input("Text", value=line["text"], key=f"edit_{i}",
                      label_visibility="collapsed")
        if line["corrected"]:
            st.caption(f"✏️ LLM-corrected from OCR: “{line['raw_text']}”")
        blocked = [b for j in line["source_lines"]
                   for b in physical[j].get("blocked_changes", []) if b["from"] and b["to"]]
        if blocked:
            from app.ui_helpers import apply_suggestions

            suggestion = apply_suggestions(st.session_state.get(f"edit_{i}", line["text"]), blocked)
            c1, c2 = st.columns([4, 1])
            c1.caption("🛡️ Kept as written. Did you mean: " + "; ".join(
                f"“{b['from']}” → “{b['to']}”" for b in blocked) + "?")
            if suggestion != st.session_state.get(f"edit_{i}", line["text"]):
                c2.button("Use this", key=f"suggest_{i}",
                          on_click=lambda k=f"edit_{i}", v=suggestion: st.session_state.update({k: v}))

        verdict = line["domain_verdict"]
        st.markdown(
            f"Fact check ({line['domain_checker']}): "
            f"**{VERDICT_ICON[verdict]} {verdict.title()}**"
            + (f" — {line['domain_explanation']}" if line["domain_explanation"] else "")
        )
        if line.get("domain_correction"):
            st.info(f"Suggested: {line['domain_correction']}")

        for c in line["kg_conflicts"]:
            st.error(
                f"Conflicts with sentence {(c.get('existing_sentence') or 0) + 1}: "
                f"`{c['existing_source']}` —[{c['relation']}]→ `{c['existing_target']}`"
            )
        if line["kg_novel"]:
            st.caption("ℹ️ Introduces concepts not mentioned elsewhere on this page.")

        if line["triples"]:
            st.caption("Extracted: " + "; ".join(
                f"{t['subject']} —[{t['relation']}]→ {t['object']}" for t in line["triples"]
            ))

        crops = [(physical[j].get("page", 0), physical[j]["crop"])
                 for j in line["source_lines"] if physical[j]["crop"] is not None]
        if crops:
            with st.expander("Source handwriting"):
                for page, crop in crops:
                    st.image(crop, caption=f"page {page + 1}")

    with right:
        m1, m2 = st.columns(2)
        m1.metric("OCR confidence", f"{line['confidence']:.0%}")
        m2.metric("Context fit", f"{line['semantic_score']:.0%}")
        m3, m4 = st.columns(2)
        m3.metric("Graph consistency", f"{line['kg_score']:.0%}")
        m4.metric("Reliability", f"{line['reliability_score']:.0%}")

        kind, label = ACTION_STYLE[line["action"]]
        getattr(st, kind)(label)

        default = "accepted" if line["action"] == "ACCEPT" else "pending"
        st.radio(
            "Your review", list(STATUS_LABELS), index=list(STATUS_LABELS).index(default),
            format_func=STATUS_LABELS.get, key=f"status_{i}", horizontal=True,
        )


def save_result(result, title, image_path):
    pipeline = build_pipeline(with_vision=False)
    sentences = []
    for i, line in enumerate(result["lines"]):
        text = st.session_state.get(f"edit_{i}", line["text"]).strip()
        if not text:
            continue
        triples = line["triples"]
        if text != line["text"]:
            triples = [t.__dict__ for t in pipeline.extractor.extract(text)]
        sentences.append({
            "text": text,
            "raw_text": line["raw_text"],
            "status": st.session_state.get(f"status_{i}", "pending"),
            "action": line["action"],
            "reliability_score": line["reliability_score"],
            "triples": triples,
            "section": line.get("section"),
        })
    return load_store().add_note(title, sentences, image_path=image_path, llm=result["llm"])


def process_tab():
    st.markdown("Upload a photo of handwritten notes, or paste typed text to try the rest of the pipeline.")

    source = st.radio("Input", ["Image", "Typed text"], horizontal=True,
                      label_visibility="collapsed")

    if source == "Image":
        uploads = st.file_uploader(
            "Handwritten pages (images or PDF; several files = one note)",
            type=["png", "jpg", "jpeg", "pdf"], accept_multiple_files=True,
        )
        if uploads:
            from app.documents import load_pages

            pages = [page for f in uploads for page in load_pages(f)]
            st.caption(f"{len(pages)} page(s)")
            cols = st.columns(min(4, len(pages)))
            for i, page in enumerate(pages[:8]):
                cols[i % len(cols)].image(page, caption=f"page {i + 1}")

            if st.button("Process note", type="primary"):
                os.makedirs(settings.upload_dir, exist_ok=True)
                stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
                path = os.path.join(settings.upload_dir, f"{stamp}-{Path(uploads[0].name).stem}.png")
                pages[0].save(path)
                bar = st.progress(0.0, text="Reading handwriting...")
                import faulthandler
                import sys as _sys

                if settings.hang_report_seconds:
                    faulthandler.dump_traceback_later(settings.hang_report_seconds,
                                                      exit=False, file=_sys.stderr)
                try:
                    with st.spinner("Reading handwriting and checking facts..."):
                        result = build_pipeline(with_vision=True).process_pages(
                            pages, progress=lambda done, total: bar.progress(
                                done / total, text=f"Read page {done} of {total}"))
                finally:
                    faulthandler.cancel_dump_traceback_later()
                bar.empty()
                _set_result(result, path, Path(uploads[0].name).stem)
    else:
        text = st.text_area("Notes (one line per row)", height=160,
                            placeholder="The Sun is a star.\nEarth revolves around the Sun.")
        if st.button("Analyse text", type="primary") and text.strip():
            with st.spinner("Analysing..."):
                result = build_pipeline(with_vision=False).analyse_text(text)
            _set_result(result, None, "Typed notes")

    result = st.session_state.get("result")
    if not result:
        return

    lines = result["lines"]
    if not lines:
        st.warning("No text was recognised on this page.")
        return

    counts = {a: sum(l["action"] == a for l in lines) for a in ACTION_STYLE}
    st.success(
        f"{len(lines)} sentences from {len(result['physical_lines'])} detected lines — "
        f"{counts['ACCEPT']} accept · {counts['VERIFY']} verify · {counts['ASK']} ask"
        + (f" · LLM: {result['llm']}" if result["llm"] else " · rules only")
    )

    previous = None
    for i, line in enumerate(lines):
        render_sentence(i, line, result["physical_lines"], previous)
        previous = line.get("section")

    st.divider()
    with st.form("save"):
        title = st.text_input("Save to library as", value=st.session_state.get("result_title", "Note"))
        if st.form_submit_button("💾 Save reviewed note", type="primary"):
            note_id = save_result(result, title, st.session_state.get("result_image"))
            st.success(f"Saved as note #{note_id}. Accepted sentences are now used in Study and Ask.")


def _set_result(result, image_path, title):
    for key in list(st.session_state):
        if key.startswith(("edit_", "status_")):
            del st.session_state[key]
    st.session_state.result = result
    st.session_state.result_image = image_path
    st.session_state.result_title = title


# ---------------------------------------------------------------------------
# Graph tab
# ---------------------------------------------------------------------------

def graph_from_sentences(sentences):
    triples = [
        [Triple(t["subject"], t["relation"], t["object"]) for t in (s.get("triples") or [])]
        for s in sentences
    ]
    return KnowledgeGraphBuilder().build_from_triples(triples)


def graph_tab():
    options = ["Current page"] + [f"#{n['id']} {n['title']}" for n in load_store().list_notes()]
    choice = st.selectbox("Show graph for", options)

    if choice == "Current page":
        result = st.session_state.get("result")
        graph = result["graph"] if result else None
        flagged = [
            t["subject"] for l in (result["lines"] if result else [])
            if l["action"] != "ACCEPT" for t in l["triples"]
        ]
    else:
        note_id = int(choice.split()[0][1:])
        graph = graph_from_sentences(load_store().get_sentences([note_id]))
        flagged = []

    if graph is None or graph.number_of_nodes() == 0:
        st.info("No relationships extracted yet.")
        return

    st.caption(f"{graph.number_of_nodes()} concepts · {graph.number_of_edges()} relationships"
               + (" · orange = from sentences that need review" if flagged else ""))
    st.pyplot(draw_knowledge_graph(graph, highlight_nodes=flagged))


# ---------------------------------------------------------------------------
# Study tab
# ---------------------------------------------------------------------------

def pick_notes(key):
    notes = load_store().list_notes()
    if not notes:
        st.info("Save a reviewed note first (Process tab).")
        return None
    labels = {f"#{n['id']} {n['title']} ({n['n_accepted'] or 0} accepted)": n["id"] for n in notes}
    chosen = st.multiselect("Notes", list(labels), default=list(labels), key=key)
    return [labels[c] for c in chosen]


def show_sources(sentences, refs):
    if not refs:
        return
    with st.expander("Sources"):
        for r in refs:
            s = sentences[r - 1]
            st.markdown(f"**[{r}]** {s['text']}  \n<small>{s['note_title']}</small>",
                        unsafe_allow_html=True)


def study_tab():
    from app.export import cards_to_anki_tsv, quiz_to_markdown
    from app.quiz import grade, make_quiz
    from app.study import make_flashcards, summarize

    note_ids = pick_notes("study_notes")
    if note_ids is None:
        return
    sentences = load_store().get_sentences(note_ids)
    if not sentences:
        st.warning("These notes have no accepted sentences yet. Review them in the Library tab.")
        return

    st.caption(f"Using {len(sentences)} accepted sentences.")
    llm = current_llm()
    summary_col, cards_col, quiz_col = st.tabs(["Summary", "Flashcards", "Quiz"])

    with summary_col:
        if st.button("Generate summary"):
            with st.spinner("Summarising..."):
                st.session_state.summary = summarize(sentences, llm)
        out = st.session_state.get("summary")
        if out:
            st.markdown(out["text"])
            st.caption(f"Mode: {out['mode']}")
            show_sources(sentences, out["cited"])
            st.download_button("Download summary (.md)", out["text"], "summary.md")

    with cards_col:
        n = st.slider("Number of cards", 3, 20, 8)
        if st.button("Generate flashcards"):
            with st.spinner("Making flashcards..."):
                st.session_state.cards = make_flashcards(sentences, llm, n)
        out = st.session_state.get("cards")
        if out:
            st.caption(f"{len(out['cards'])} cards · mode: {out['mode']}")
            for i, card in enumerate(out["cards"], 1):
                with st.expander(f"{i}. {card['front']}"):
                    st.markdown(f"**{card['back']}**")
                    st.caption("From: " + "; ".join(sentences[r - 1]["text"] for r in card["sources"]))
            c1, c2 = st.columns(2)
            if c1.button("Add to review deck", type="primary"):
                added = load_store().add_cards([
                    {"front": c["front"], "back": c["back"],
                     "sentence_id": sentences[c["sources"][0] - 1]["id"]}
                    for c in out["cards"]
                ])
                c1.success(f"Added {added} new card(s). See the Review tab.")
            c2.download_button("Export for Anki (.tsv)", cards_to_anki_tsv(out["cards"]),
                               "noteorious_cards.tsv")

    with quiz_col:
        n = st.slider("Number of questions", 3, 15, 5)
        adaptive = st.toggle("Adaptive (focus on what I get wrong)", value=True)
        if st.button("New quiz"):
            with st.spinner("Writing questions..."):
                stats = load_store().sentence_stats(note_ids) if adaptive else None
                st.session_state.quiz = make_quiz(sentences, llm, n, stats=stats,
                                                  seed=int(datetime.now().timestamp()))
                st.session_state.quiz_graded = None
        quiz = st.session_state.get("quiz")
        if quiz:
            if not quiz["questions"]:
                st.info("Not enough facts in these notes to build a quiz yet.")
                return
            with st.form("quiz_form"):
                answers = []
                for i, q in enumerate(quiz["questions"]):
                    choice = st.radio(f"**{i + 1}. {q['question']}**", q["options"],
                                      index=None, key=f"q_{i}")
                    answers.append(q["options"].index(choice) if choice else None)
                submitted = st.form_submit_button("Submit")
            if submitted and not st.session_state.get("quiz_graded"):
                graded = grade(quiz["questions"], answers)
                st.session_state.quiz_graded = graded
                load_store().log_quiz_attempts([
                    (quiz["sentences"][q["sources"][0] - 1]["id"], ok)
                    for q, ok in zip(quiz["questions"], graded["per_question"])
                ])
            graded = st.session_state.get("quiz_graded")
            if graded:
                st.metric("Score", f"{graded['correct']} / {graded['total']}")
                for i, (q, ok) in enumerate(zip(quiz["questions"], graded["per_question"])):
                    if not ok:
                        st.error(f"Q{i + 1}: correct answer is **{q['options'][q['answer_index']]}** — "
                                 + (q["explanation"] or quiz["sentences"][q["sources"][0] - 1]["text"]))
                st.download_button("Download quiz (.md)", quiz_to_markdown(quiz["questions"]), "quiz.md")


# ---------------------------------------------------------------------------
# Review tab (spaced repetition)
# ---------------------------------------------------------------------------

def review_tab():
    from app.srs import GRADES

    note_ids = pick_notes("review_notes")
    if note_ids is None:
        return
    store = load_store()

    p = store.progress(note_ids)
    c = st.columns(4)
    c[0].metric("Cards due today", p["due"])
    c[1].metric("Cards learned (3+ weeks)", f"{p['mature']} / {p['cards']}")
    c[2].metric("Quiz accuracy", "–" if p["quiz_accuracy"] is None else f"{p['quiz_accuracy']:.0%}")
    c[3].metric("Facts practised", f"{p['sentences_practised']} / {p['sentences']}")

    due = store.get_cards(note_ids, due_only=True, limit=1)
    if not due:
        st.success("Nothing due. Generate flashcards in Study and add them to the deck, "
                   "or come back tomorrow.")
        return

    card = due[0]
    st.divider()
    st.markdown(f"### {card['front']}")
    st.caption(card["note_title"])

    if st.session_state.get("revealed") != card["id"]:
        if st.button("Show answer", type="primary"):
            st.session_state.revealed = card["id"]
            st.rerun()
        return

    st.markdown(f"**{card['back']}**")
    st.caption(f"From your notes: {card['sentence']}")
    cols = st.columns(len(GRADES))
    for col, (label, grade_value) in zip(cols, GRADES.items()):
        if col.button(label, key=f"grade_{label}"):
            out = store.review_card(card["id"], grade_value)
            st.session_state.revealed = None
            st.toast(f"Next review in {out['interval']} day(s)")
            st.rerun()


# ---------------------------------------------------------------------------
# Ask tab
# ---------------------------------------------------------------------------

def ask_tab():
    from app.rag import answer_question

    note_ids = pick_notes("ask_notes")
    if note_ids is None:
        return

    history = st.session_state.setdefault("chat", [])
    for turn in history:
        with st.chat_message(turn["role"]):
            st.markdown(turn["content"])
            if turn.get("sources"):
                _render_answer_sources(turn)

    question = st.chat_input("Ask something about your notes")
    if question:
        history.append({"role": "user", "content": question})
        with st.spinner("Searching your notes..."):
            out = answer_question(question, load_store(), current_llm(), note_ids=note_ids)
        history.append({"role": "assistant", "content": out["answer"], **out})
        st.rerun()


def _render_answer_sources(turn):
    if not turn["grounded"]:
        st.warning("This answer has no valid citation to your notes, so treat it with care.")
    with st.expander(f"Sources ({turn['mode']})"):
        for s in turn["sources"]:
            mark = "**" if s["ref"] in turn["cited"] else ""
            st.markdown(f"{mark}[{s['ref']}]{mark} {s['text']} "
                        f"<small>— {s['note_title']} · match {s['score']:.2f}</small>",
                        unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Library tab
# ---------------------------------------------------------------------------

def library_tab():
    store = load_store()
    notes = store.list_notes()
    if not notes:
        st.info("No saved notes yet.")
        return

    for note in notes:
        header = (f"#{note['id']} {note['title']} — {note['n_accepted'] or 0} accepted, "
                  f"{note['n_pending'] or 0} to review · {note['created_at'][:16]}")
        with st.expander(header):
            if note["image_path"] and os.path.exists(note["image_path"]):
                st.image(note["image_path"], width=400)
            for s in store.get_sentences([note["id"]], statuses=None):
                c1, c2 = st.columns([4, 1])
                c1.write(s["text"])
                status = c2.selectbox(
                    "Status", list(STATUS_LABELS), index=list(STATUS_LABELS).index(s["status"]),
                    format_func=STATUS_LABELS.get, key=f"lib_{s['id']}",
                    label_visibility="collapsed",
                )
                if status != s["status"]:
                    store.update_sentence(s["id"], status=status)
                    st.rerun()
            from app.export import note_to_markdown
            st.download_button(
                "Export as Markdown",
                note_to_markdown(note["title"], store.get_sentences([note["id"]], statuses=None)),
                f"{note['title']}.md", key=f"md_{note['id']}",
            )
            if st.button("Delete note", key=f"del_{note['id']}"):
                store.delete_note(note["id"])
                st.rerun()


# ---------------------------------------------------------------------------

def main():
    st.title("📝 NOTEORIOUS")
    st.caption("Handwritten notes → reviewed knowledge → summaries, flashcards, "
               "adaptive quizzes, spaced revision and answers.")
    if settings.preload_models:
        with st.spinner("Loading models (first start only, about a minute)..."):
            preload_models()
    sidebar()

    tabs = st.tabs(["Process", "Graph", "Study", "Review", "Ask", "Library"])
    with tabs[0]:
        process_tab()
    with tabs[1]:
        graph_tab()
    with tabs[2]:
        study_tab()
    with tabs[3]:
        review_tab()
    with tabs[4]:
        ask_tab()
    with tabs[5]:
        library_tab()


main()
