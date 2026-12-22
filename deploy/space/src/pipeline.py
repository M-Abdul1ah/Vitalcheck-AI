"""
Core VitalCheck AI message-handling pipeline.

Pure Python (no Streamlit import), so the exact same pipeline can be run from
the web UI (views/home.py), pytest unit tests, and evaluation scripts.
"""
import os
import time
from typing import Any, Callable

from src.followup import suggest_followups
from src.gap_analysis import find_missing_information
from src.input_guard import has_skin_signal, is_probably_off_topic, is_too_vague, normalize
from src.intake import build_intake_prompt
from src.intent import classify_intent
from src.kb import build_answer, lookup_titles, to_sources
from src.output_check import apply_output_check
from src.safety_check import check_emergency
from src.triage import triage_confidence
from src.trace import make_trace, ms_since, skipped
from src.trace import step as trace_step

DEFAULT_MIN_MATCH_SCORE = float(os.getenv("MIN_MATCH_SCORE", "0.30"))


def _with_intake_extras(
    msg: dict[str, Any],
    prompt: str,
    answers: dict[str, Any] | None,
    lang: str,
) -> dict[str, Any]:
    """Attach the gap panel and information-only confidence to a clinical answer."""
    if "triage" in msg:
        return msg
    gaps = find_missing_information(prompt, answers, lang)
    msg["gaps"] = gaps
    msg["triage"] = triage_confidence(msg, lang)
    return msg


# Words that usually point back to the previous message instead of naming a new symptom.
FOLLOWUP_WORDS = {
    "it", "its", "this", "that", "these", "those", "they", "them", "their",
    "same", "also", "too", "again", "still", "now", "then", "there", "about",
    "worse", "better", "more", "less", "spreading", "started", "stopped",
    "yeh", "ye", "woh", "wo", "isi", "us", "ab", "phir",
    "kya", "kaise", "kahan", "wahan", "yahan", "kam", "zyada", "pehle", "baad",
}


def needs_context(text: str) -> bool:
    """True when a message reads like a follow-up rather than a full description."""
    words = normalize(text).split()
    if not words:
        return False
    if is_too_vague(text):
        return True
    if words[0] in {"and", "aur", "also", "plus"}:
        return True
    return len(words) <= 8 and bool(set(words) & FOLLOWUP_WORDS)


MESSAGES = {
    "en": {
        "kb_offline": "The knowledge base is not available, so no answer can be given.",
        "greeting": (
            "Hello! I am Vital Check AI. Tell me about your skin problem: "
            "where it is, how long you have had it, and whether it itches or hurts."
        ),
        "thanks": "You are welcome. If anything changes or gets worse, please see a doctor.",
        "bye": "Take care. If your skin problem gets worse, please see a doctor.",
        "need_details": (
            "Please tell us a little more so the right information can be found: "
            "where on the body is the problem, how long have you had it, "
            "is it itchy or painful, and is it spreading? You can also add a photo."
        ),
        "off_topic": (
            "I can only help with general skin, hair, and nail health guidance. "
            "Please describe any skin symptoms you have, or see a doctor if you have another medical question."
        ),
        "vision_mel": (
            "Warning: the photo analysis found a possible melanoma warning sign "
            "({p}% chance). Please see a doctor soon."
        ),
        "photo_no_match": (
            "The photo was analysed, but I could not match it to a skin condition in the "
            "knowledge base. Please add a short description: where it is, how long you have "
            "had it, and whether it itches or hurts. If you are worried, please see a doctor."
        ),
    },
    "ur": {
        "kb_offline": "علمی ذخیرہ دستیاب نہیں، اس لیے جواب نہیں دیا جا سکتا۔",
        "greeting": (
            "السلام علیکم! میں Vital Check AI ہوں۔ اپنی جلد کا مسئلہ بتائیں: "
            "کہاں ہے، کتنے عرصے سے ہے اور خارش یا درد ہے یا نہیں۔"
        ),
        "thanks": "خوش آمدید۔ اگر کچھ بدلے یا بگڑے تو ڈاکٹر سے ملیں۔",
        "bye": "خیال رکھیں۔ اگر جلد کا مسئلہ بڑھے تو ڈاکٹر سے ملیں۔",
        "need_details": (
            "براہ کرم کچھ مزید بتائیں تاکہ درست معلومات تلاش کی جا سکیں: "
            "مسئلہ جسم کے کس حصے میں ہے، کتنے دن سے ہے، کیا خارش یا درد ہے، "
            "اور کیا یہ پھیل رہا ہے؟ آپ تصویر بھی شامل کر سکتے ہیں۔"
        ),
        "off_topic": (
            "میں صرف جلد، بالوں اور ناخنوں کی صحت سے متعلق عمومی رہنمائی دے سکتا ہوں۔ "
            "براہ کرم اپنی جلد کی علامات بیان کریں، یا کسی دوسرے طبی سوال کے لیے ڈاکٹر سے رجوع کریں۔"
        ),
        "vision_mel": (
            "انتباہ: تصویر کے تجزیے میں میلانوما کی ممکنہ علامت ملی ({p}% امکان)۔ "
            "براہ کرم جلد ڈاکٹر سے ملیں۔"
        ),
        "photo_no_match": (
            "تصویر کا جائزہ لیا گیا، لیکن میں اسے علمی ذخیرے میں کسی جلدی بیماری سے نہیں "
            "ملا سکا۔ براہ کرم مختصر تفصیل شامل کریں: مسئلہ کہاں ہے، کتنے عرصے سے ہے، "
            "اور خارش یا درد ہے یا نہیں۔ فکر ہو تو ڈاکٹر سے ملیں۔"
        ),
    },
}


def run_pipeline(
    prompt: str,
    photo: bytes | None = None,
    lang: str = "en",
    *,
    answers: dict[str, Any] | None = None,
    history: list[str] | None = None,
    text_model_obj: Any = None,
    vision_model_obj: Any = None,
    vision_unavailable_reason: str = "",
    retrieve_fn: Callable[[str], list[str]] | None = None,
    retrieve_scored_fn: Callable[[str], list[tuple[str, float]]] | None = None,
    min_match_score: float = DEFAULT_MIN_MATCH_SCORE,
) -> dict[str, Any]:
    """Run all safety, model, KB retrieval, follow-up, and output-check stages."""
    lang = "ur" if lang == "ur" else "en"
    t = MESSAGES[lang]
    prompt = (prompt or "").strip()
    photo_only = bool(photo) and not prompt
    if not prompt and not photo:
        raise ValueError("Prompt cannot be empty unless a photo is attached.")

    urdu_input = any("\u0600" <= c <= "\u06FF" for c in prompt)
    detected_lang = "Urdu" if urdu_input else "English"

    # Earlier user messages are used only when this message reads like a follow-up.
    history = [h.strip() for h in (history or []) if isinstance(h, str) and h.strip()]
    context_text = ""
    if history and not photo_only and needs_context(prompt):
        prior = [
            h for h in history
            if not needs_context(h)
            and classify_intent(h) == "other"
            and not is_probably_off_topic(h)
            and not is_too_vague(h)
            and not check_emergency(h)
        ]
        context_text = " ".join(prior[-1:]).strip()[-300:]

    if prompt:
        user_out = f'"{prompt[:60]}" - language: {detected_lang}, {len(prompt)} characters'
        user_log = f"Message received ({detected_lang}, {len(prompt)} characters)."
    else:
        user_out = "Photo only - no text"
        user_log = "Photo received with no text. Language not detected from text."
    if context_text:
        user_out += f' + earlier context: "{context_text[:60]}"'
        user_log += " Earlier message used for context."
    steps: list[dict[str, Any]] = [
        trace_step(
            "user",
            "done",
            sub="photo only" if photo_only else "text + photo" if photo else "sent",
            inn="Chat box",
            out=user_out,
            log=user_log,
        )
    ]
    steps[-1]["edge"] = "user-safety"

    # 1) Emergency gate (rules, runs first)
    t0 = time.perf_counter()
    urgent = check_emergency(prompt)
    ms = ms_since(t0)
    if urgent:
        steps.append(
            trace_step(
                "safety",
                "alert",
                ms=ms,
                inn="Message text",
                out="Red flag matched. Decision: stop and escalate.",
                log="Red flag found. Pipeline stopped.",
            )
        )
        steps[-1]["edge"] = "safety-resolution"
        steps.append(
            skipped(
                ["photo", "retriever", "ai", "output"],
                "Photo prep, retriever, answer and output check are not needed.",
            )
        )
        steps.append(
            trace_step(
                "resolution",
                "alert",
                sub="Escalated",
                inn="Result from the safety gate",
                out="ESCALATED_EMERGENCY - Rescue 1122 warning shown",
                log="Emergency warning shown with Rescue 1122.",
            )
        )
        trace = make_trace(prompt, steps, "danger", urgent)
        return {
            "status": "emergency",
            "message": {"role": "assistant", "kind": "alert", "content": urgent},
            "trace": trace,
            "report": None,
        }

    steps.append(
        trace_step(
            "safety",
            "done",
            ms=ms,
            inn="Message text",
            out="No red flags found. Decision: continue.",
            log="No red flags found. Message passed on.",
        )
    )
    steps[-1]["edge"] = "safety-photo"

    # 1a) Small talk (greetings / thanks / bye)
    intent = classify_intent(prompt) if not photo else "other"
    if intent != "other":
        steps[-1]["log"] = f"No red flags. Message is small talk ({intent}), so no search is needed."
        steps[-1]["edge"] = "safety-resolution"
        steps.append(skipped(["photo", "retriever", "ai", "output"], "Not needed for small talk."))
        steps.append(
            trace_step(
                "resolution",
                "done",
                sub="Small talk",
                inn="Result from the intent check",
                out=f"SMALL_TALK_{intent.upper()}",
                log="Friendly reply shown.",
            )
        )
        trace = make_trace(prompt, steps, "success", "Resolution: small talk, no medical search.")
        return {
            "status": f"small_talk_{intent}",
            "message": {"role": "assistant", "kind": "answer", "content": t[intent], "sources": []},
            "trace": trace,
            "report": None,
        }

    # 1b) Input guard for too-vague messages (a follow-up can use earlier context)
    if is_too_vague(prompt) and not photo and not context_text:
        steps[-1]["edge"] = "safety-resolution"
        steps.append(skipped(["photo", "retriever", "ai", "output"], "The message is too vague to search."))
        steps.append(
            trace_step(
                "resolution",
                "warn",
                sub="Need details",
                inn="Message text",
                out="NEEDS_DETAILS - asked the user for more information",
                log="Message too vague: asked for more details. Knowledge base not searched.",
            )
        )
        trace = make_trace(prompt, steps, "warning", t["need_details"])
        vague_msg: dict[str, Any] = {
            "role": "assistant",
            "kind": "info",
            "content": t["need_details"],
            "followups": suggest_followups(confident=False, lang=lang),
        }
        return {
            "status": "too_vague",
            "message": _with_intake_extras(vague_msg, prompt, answers, lang),
            "trace": trace,
            "report": None,
        }

    # 1c) Off-topic guard for clear non-skin requests (maths, code, weather, etc.)
    if is_probably_off_topic(prompt) and not photo:
        steps[-1]["edge"] = "safety-resolution"
        steps.append(skipped(["photo", "retriever", "ai", "output"], "The message is not about skin, hair or nails."))
        steps.append(
            trace_step(
                "resolution",
                "warn",
                sub="Off topic",
                inn="Message text",
                out="OFF_TOPIC - no skin, hair or nail content found",
                log="Clear non-skin request; knowledge base not searched.",
            )
        )
        trace = make_trace(prompt, steps, "warning", t["off_topic"])
        return {
            "status": "off_topic",
            "message": {
                "role": "assistant",
                "kind": "info",
                "content": t["off_topic"],
                "sources": [],
            },
            "trace": trace,
            "report": None,
        }

    # 2) Photo analysis (DermaVC-Net)
    vision: dict[str, Any] | None = None
    vision_error = vision_unavailable_reason
    if photo:
        t0 = time.perf_counter()
        if vision_model_obj is not None:
            try:
                vision = vision_model_obj.predict(photo)
            except Exception as e:
                vision_error = str(e)
        if vision:
            top = vision["top"][0]
            verdict = (
                "confident"
                if vision["confident"]
                else f"unclear (top below {round(vision['min_confidence'] * 100)}%)"
            )
            out = (
                f"Top match: {top['code']} {round(top['probability'] * 100)}%, {verdict}. "
                f"Melanoma probability {round(vision['mel_probability'] * 100)}%"
                f"{' (warning shown)' if vision['melanoma_flag'] else ''}."
            )
            steps.append(
                trace_step(
                    "photo",
                    "done" if vision["confident"] else "warn",
                    ms=ms_since(t0),
                    inn=f"Photo, {len(photo)} bytes after cleanup",
                    out=out,
                    log=f"{vision['model']}: {out}",
                )
            )
        else:
            steps.append(
                trace_step(
                    "photo",
                    "warn",
                    sub="unavailable",
                    ms=ms_since(t0),
                    inn=f"Photo, {len(photo)} bytes after cleanup",
                    out="Photo model not available. Text only.",
                    log=f"Photo model not used: {vision_error[:200]}",
                )
            )
    else:
        steps.append(
            trace_step(
                "photo",
                "skip",
                sub="no photo",
                inn="No photo attached",
                out="Step skipped.",
                log="No photo attached, so this step is skipped.",
            )
        )
    steps[-1]["edge"] = "photo-retriever"

    # Photo-only messages have no text, so search using the photo model's top label.
    search_text = prompt
    if photo_only:
        top_vision = vision["top"][0] if vision and vision.get("top") else {}
        search_text = top_vision.get("label_en") or top_vision.get("code") or ""
    if context_text:
        search_text = f"{context_text} {prompt}".strip()
    structured = build_intake_prompt(answers, lang)
    if structured:
        search_text = f"{structured} {search_text}".strip()

    # A low-confidence clinical guess on text with no skin signal is noise,
    # not a diagnosis.  It must not select a knowledge-base entry by title.
    skin_signal = has_skin_signal(search_text)

    # 3) Symptom classification (DermaVC-Text) + Knowledge base lookup / vector fallback
    t0 = time.perf_counter()
    text_pred: dict[str, Any] | None = None
    explanation: dict[str, Any] | None = None
    if text_model_obj is not None and prompt:
        try:
            text_pred = text_model_obj.predict(search_text)
        except Exception:
            text_pred = None
        if text_pred and text_pred.get("is_clinical") and hasattr(text_model_obj, "explain"):
            try:
                explanation = text_model_obj.explain(search_text, text_pred["top_label"])
            except Exception:
                explanation = None

    # Handle confident non-clinical routing from DermaVC-Text when no photo was attached
    if text_pred and not text_pred["is_clinical"] and text_pred.get("confident") and not photo:
        nc_label = text_pred["top_label"]
        if nc_label in {"greeting", "too_vague", "off_topic"}:
            ms_nc = ms_since(t0)
            msg_key = "greeting" if nc_label == "greeting" else "need_details" if nc_label == "too_vague" else "off_topic"
            sub_lbl = "Small talk" if nc_label == "greeting" else "Need details" if nc_label == "too_vague" else "Off topic"
            tone_nc = "success" if nc_label == "greeting" else "warning"
            steps.append(
                trace_step(
                    "retriever",
                    "skip" if nc_label == "greeting" else "warn",
                    sub=nc_label,
                    ms=ms_nc,
                    inn=f"Text: {prompt[:60]}",
                    out=f"DermaVC-Text classified query as {nc_label} ({round(text_pred['probability']*100)}%).",
                    log=f"Non-clinical query ({nc_label}); knowledge base search skipped.",
                )
            )
            steps[-1]["edge"] = "retriever-ai"
            steps.append(skipped(["ai", "output"], f"Not needed for {nc_label} message."))
            steps.append(
                trace_step(
                    "resolution",
                    "done" if nc_label == "greeting" else "warn",
                    sub=sub_lbl,
                    inn="DermaVC-Text",
                    out=f"ROUTED_{nc_label.upper()}",
                    log=f"Handled as {nc_label}.",
                )
            )
            followups = suggest_followups(confident=False, lang=lang) if nc_label == "too_vague" else []
            msg_nc: dict[str, Any] = {
                "role": "assistant",
                "kind": "answer" if nc_label == "greeting" else "info",
                "content": t[msg_key],
                "sources": [],
            }
            if context_text:
                msg_nc["context_used"] = search_text
            if followups:
                msg_nc["followups"] = followups
            return {
                "status": nc_label,
                "message": msg_nc,
                "trace": make_trace(prompt, steps, tone_nc, t[msg_key]),
                "report": None,
            }

    sources: list[dict[str, str]] = []
    matches: list[list[Any]] | None = None
    if text_pred and text_pred["is_clinical"] and (skin_signal or text_pred.get("confident")):
        titles = [item.get("kb_title") for item in text_pred["top"] if item.get("kb_title")]
        sources = lookup_titles(titles)
        if sources:
            prob_by_title = {
                (item.get("kb_title") or "").lower(): item["probability"]
                for item in text_pred["top"]
                if item.get("kb_title")
            }
            matches = [[s["title"], prob_by_title.get(s["title"].lower(), 0.0)] for s in sources]

    # Fallback to vector search if DermaVC-Text had no clinical KB matches.
    # Only search when the text carries a skin signal (or a photo is the input),
    # so an arbitrary sentence cannot be pulled into a weak skin match.
    if (
        not sources
        and retrieve_scored_fn is not None
        and search_text
        and (photo_only or skin_signal or (text_pred and text_pred.get("confident") and text_pred["is_clinical"]))
    ):
        try:
            scored = retrieve_scored_fn(search_text)
            if scored and max(score for _, score in scored) >= min_match_score:
                sources = to_sources([doc for doc, _ in scored])
                matches = [[s["title"], score] for s, (_, score) in zip(sources, scored)]
            else:
                sources = []
        except Exception:
            sources, matches = [], None
    elif not sources and retrieve_scored_fn is None and retrieve_fn is None and not photo_only and not (text_pred and text_pred["is_clinical"]):
        steps.append(
            trace_step(
                "retriever",
                "warn",
                sub="offline",
                inn=f"Search text: {prompt[:50]}",
                out="Knowledge base unavailable.",
                log="Knowledge base not available.",
            )
        )
        steps.append(skipped(["ai", "output"], "Answer and output check need the knowledge base."))
        steps.append(
            trace_step(
                "resolution",
                "warn",
                sub="Unavailable",
                inn="Results from all agents",
                out="KB_UNAVAILABLE",
                log="No answer given: knowledge base offline.",
            )
        )
        trace = make_trace(prompt, steps, "warning", t["kb_offline"])
        return {
            "status": "kb_offline",
            "message": {"role": "assistant", "kind": "error", "content": t["kb_offline"]},
            "trace": trace,
            "report": None,
        }

    ms = ms_since(t0)
    best = ", ".join(s["title"] for s in sources[:3]) if sources else "none"
    used_text_model = bool(text_pred and text_pred["is_clinical"] and sources and matches)
    model_tag = f"DermaVC-Text ({text_pred['top_name']})" if used_text_model else "Vector search"
    step_kwargs: dict[str, Any] = (
        {"matches": matches}
        if (matches and sources)
        else {"out": f"No relevant match (best score below {min_match_score}). Asking the user to describe the problem."}
    )
    steps.append(
        trace_step(
            "retriever",
            "done" if sources else "warn",
            ms=ms,
            inn=f"Search text: {(search_text or 'photo only')[:60]}",
            log=f"{len(sources)} matches found via {model_tag}. Best: {best}.",
            **step_kwargs,
        )
    )
    steps[-1]["edge"] = "retriever-ai"

    # A mole-type photo result adds the ABCDE mole advice from the knowledge base
    if vision and vision.get("mole_advice"):
        have = {s["title"] for s in sources}
        extra_sources = lookup_titles(["Melanoma warning signs (ABCDE)"])
        if not extra_sources and retrieve_fn is not None:
            try:
                extra_chunks = [c for c in retrieve_fn("Melanoma warning signs ABCDE mole") if c.startswith("Melanoma")]
                extra_sources = to_sources(extra_chunks)
            except Exception:
                extra_sources = []
        sources += [s for s in extra_sources if s["title"] not in have]

    # 4) Grounded answer built from the matches + clarifying follow-up questions
    t0 = time.perf_counter()
    answer = t["photo_no_match"] if photo_only and not sources else build_answer(sources, lang=lang)
    top_label = text_pred["top_label"] if (text_pred and text_pred["is_clinical"]) else None
    is_confident = bool(text_pred.get("confident")) if text_pred else bool(sources)
    followups = suggest_followups(
        top_label=top_label,
        confident=is_confident and bool(sources),
        mole_advice=bool(vision and vision.get("mole_advice")),
        lang=lang,
    )
    steps.append(
        trace_step(
            "ai",
            "done",
            ms=ms_since(t0),
            inn=f"{len(sources)} matches",
            out=f"Answer built from {len(sources)} knowledge base matches.",
            log="Answer built from the knowledge base matches with follow-up questions.",
        )
    )
    steps[-1]["edge"] = "ai-output"

    # 5) Output check: rule-based safety filter
    t0 = time.perf_counter()
    final_text, report = apply_output_check(answer)
    oc_ms = ms_since(t0)
    if report["action"] == "blocked":
        out = (
            f"Medicine names: {len(report['medicine'])}. "
            f"Diagnosis phrases: {len(report['diagnosis'])}. Answer blocked."
        )
        log = "Answer blocked: contained medicine or diagnosis wording."
        state, sub, tone, status = "warn", "Blocked", "warning", "blocked"
        end = "Resolution: the answer was held back by the output check; a doctor visit is advised."
        followups = []
    else:
        out = f"Medicine names: 0. Diagnosis phrases: 0. Doctor advice: {'present' if report['doctor'] else 'added'}."
        log = "No medicine names or diagnosis wording found."
        state = "done" if sources else "warn"
        sub = "Answered" if sources else "No match"
        tone = "success" if sources else "warning"
        status = "answered" if sources else "no_match"
        end = (
            "Resolution: answered from the knowledge base, with a doctor visit advised."
            if sources
            else "Resolution: no close match; asked the user for more details."
        )

    steps.append(trace_step("output", state, ms=oc_ms, inn=f"Answer, {report['words']} words", out=out, log=log))
    steps[-1]["edge"] = "output-resolution"
    steps.append(
        trace_step(
            "resolution",
            state,
            sub=sub,
            inn="Results from all agents",
            out=f"ANSWERED_FROM_KB - {sub.upper()}",
            log=log,
        )
    )

    if vision and vision.get("melanoma_flag"):
        final_text = t["vision_mel"].format(p=round(vision["mel_probability"] * 100)) + "\n\n" + final_text

    msg: dict[str, Any] = {
        "role": "assistant",
        "kind": "answer",
        "content": final_text,
        "sources": sources,
        "followups": followups,
        "photo_note": bool(photo) and not vision,
        "vision": vision,
    }
    if text_pred and text_pred["is_clinical"]:
        msg["text_pred"] = text_pred
        if explanation and explanation.get("terms"):
            msg["explanation"] = explanation
    if context_text:
        msg["context_used"] = search_text

    _with_intake_extras(msg, prompt, answers, lang)

    trace = make_trace(prompt, steps, tone, end)
    return {"status": status, "message": msg, "trace": trace, "report": report}
