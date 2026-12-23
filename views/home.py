"""Home page: the chat (text + photo), with the Workflow tab. Routed from app.py."""
import html
import os

import streamlit as st

from src.limits import MAX_INPUT_CHARS as MAX_CHARS, check_input_length, check_rate_limit, normalize_prompt
from src.pipeline import DEFAULT_MIN_MATCH_SCORE, run_pipeline
from src.intake import FIELDS, build_intake_prompt, intake_completeness, parse_intake_prompt
from src.report_gen import build_report
from src.vision_agent import ImageError, prepare_image
from src import skin_model
from src import text_model
from src.workflow_ui import render_trace
from src import ui
from src.presentation import evidence_strength, explanation_terms, model_badge, model_compare, urgency_level, workflow_steps
from src.bandit import HINT_INDEX, bandit_choose, bandit_reward, new_bandit_state


# ----------------------------------------------------------------------------
# Text (English / Urdu)
# ----------------------------------------------------------------------------
TEXT = {
    "en": {
        "title": "What is your skin telling you?",
        "sub": "Describe your symptoms in English or Urdu. You get information on the closest matching skin conditions and when to see a doctor.",
        "notice": "General information only, not a diagnosis. In an emergency call Rescue 1122.",
        "placeholder": "Describe your skin symptoms",
        "examples": [
            "Itchy red scaly patches on my elbows",
            "A round ring-shaped rash that keeps spreading",
            "Painful pimples and blackheads on my face",
            "What is the capital of France?",
            "I have severe chest pain and cannot breathe",
        ],
        "sources": "Knowledge base matches",
        "how_title": "How it works",
        "steps": ["Emergency check", "DermaVC-Net photo analysis (if you add a photo)", "DermaVC-Text symptom analysis", "Knowledge base guidance"],
        "status": "System status",
        "safety": "Emergency check",
        "text_status": "DermaVC-Text (28 classes)",
        "kb": "Knowledge base",
        "on": "ready",
        "off": "offline",
        "clear": "Clear chat",
        "download": "Download report (PDF)",
        "chat_tab": "Chat",
        "workflow_tab": "Workflow",
        "photo_label": "Add a photo (optional)",
        "photo_help": "JPG, PNG or WEBP, up to 5 MB. You can send it on its own or add a short message. Avoid faces and ID documents.",
        "photo_privacy": "Photo ready. You can send it on its own or with a message. The photo is never stored.",
        "photo_error": "The photo could not be processed.",
        "photo_too_large": "This photo is bigger than 5 MB. Choose a smaller one.",
        "photo_bad_type": "Only JPG, PNG or WEBP photos are supported.",
        "photo_unreadable": "This file could not be read as a photo.",
        "photo_too_small": "This photo is too small. Use one that is at least 100 pixels wide.",
        "photo_pending": "Photo analysis is not available on this server, so this answer uses your text only.",
        "vision_title": "Photo analysis (our own model, DermaVC-Net)",
        "vision_possible": "Possible matches, not a diagnosis:",
        "vision_note": "This model was trained on close-up photos of 7 types of skin lesions, mostly moles. It cannot recognise rashes, eczema or acne, and ordinary phone photos are harder for it.",
        "vision_unclear": "The photo is unclear for this model, so no match is shown as reliable. If you are worried, please see a doctor.",
        "vision_mel": "Warning: the photo analysis found a possible melanoma warning sign ({p}% chance). Please see a doctor soon.",
        "vision_heatmap": "Where the model looked (Grad-CAM)",
        "text_model_title": "Symptom analysis (our own model, DermaVC-Text)",
        "text_model_possible": "Possible matching skin conditions (not a diagnosis):",
        "text_model_note": "This model analyzes clinical descriptions in English, Roman Urdu, and Urdu across 24 common skin conditions.",
        "text_model_unclear": "The description is not detailed enough for high confidence. If symptoms persist, please consult a physician.",
        "privacy": "Do not enter your name, phone number or address.",
        "too_long": f"Message is too long. Keep it under {MAX_CHARS} characters.",
        "limit": "Session limit reached. Refresh the page to start a new chat.",
        "kb_offline": "The knowledge base is not available, so no answer can be given.",
        "answer_intro": "Closest matches in our knowledge base for your symptoms. This is general information, not a diagnosis.",
        "no_match": "I could not match that to a skin problem. Please describe it: where it is, how long you have had it, and whether it itches or hurts. If you are worried, please see a doctor.",
        "greeting": "Hello! I am Vital Check AI. Tell me about your skin problem: where it is, how long you have had it, and whether it itches or hurts.",
        "thanks": "You are welcome. If anything changes or gets worse, please see a doctor.",
        "bye": "Take care. If your skin problem gets worse, please see a doctor.",
        "need_details": "Please tell us a little more so the right information can be found: where on the body is the problem, how long have you had it, is it itchy or painful, and is it spreading? You can also add a photo.",
        "report_error": "The report could not be created.",
        "chunks": "chunks",
        "followup_title": "Helpful questions to consider (or share with your doctor):",
        "source_ref": "Source:",
        "context_used": "Earlier message + this message:",
        "intake_title": "Guided symptom checklist",
        "intake_help": "Fill in whatever you know, then send. You can still write free text as well.",
        "intake_submit": "Send checklist",
        "gap_title": "Details that would sharpen this answer",
        "gap_note": "Answering these can improve the match. They are optional.",
        "triage_title": "Confidence in this answer",
        "triage_note": "Calculated from model confidence, sources, and how complete your description is.",
    },
    "ur": {
        "title": "آپ کی جلد کیا کہہ رہی ہے؟",
        "sub": "اپنی علامات اردو یا انگریزی میں لکھیں۔ ملتی جلتی جلدی بیماریوں کی معلومات اور ڈاکٹر سے ملنے کا مشورہ پائیں۔",
        "notice": "یہ صرف عمومی معلومات ہیں، تشخیص نہیں۔ ایمرجنسی میں Rescue 1122 پر کال کریں۔",
        "placeholder": "اپنی جلد کی علامات لکھیں",
        "examples": [
            "میری کہنیوں پر خارش اور سرخ خشک دھبے ہیں",
            "جلد پر گول دائرے جیسا خارش والا نشان پھیل رہا ہے",
            "چہرے پر تکلیف دہ دانے اور بلیک ہیڈز ہیں",
            "فرانس کا دارالحکومت کیا ہے؟",
            "میرے سینے میں شدید درد ہے اور سانس نہیں آ رہی",
        ],
        "sources": "علمی ذخیرے سے ملتی جلتی معلومات",
        "how_title": "یہ کیسے کام کرتا ہے",
        "steps": ["ہنگامی علامات کی جانچ", "DermaVC-Net تصویر کا جائزہ (اگر تصویر شامل کریں)", "DermaVC-Text علامات کا جائزہ", "علمی ذخیرے سے رہنمائی"],
        "status": "سسٹم کی حالت",
        "safety": "ہنگامی جانچ",
        "text_status": "DermaVC-Text (28 کلاسز)",
        "kb": "علمی ذخیرہ",
        "on": "فعال",
        "off": "بند",
        "clear": "چیٹ صاف کریں",
        "download": "رپورٹ ڈاؤن لوڈ کریں (PDF)",
        "chat_tab": "چیٹ",
        "workflow_tab": "ورک فلو",
        "photo_label": "تصویر شامل کریں (اختیاری)",
        "photo_help": "JPG، PNG یا WEBP، زیادہ سے زیادہ 5 MB۔ آپ اسے اکیلے بھیج سکتے ہیں یا مختصر پیغام کے ساتھ۔ چہرے اور شناختی کاغذات سے پرہیز کریں۔",
        "photo_privacy": "تصویر تیار ہے۔ آپ اسے اکیلے یا پیغام کے ساتھ بھیج سکتے ہیں۔ تصویر کبھی محفوظ نہیں کی جاتی۔",
        "photo_error": "تصویر پر عمل نہیں ہو سکا۔",
        "photo_too_large": "یہ تصویر 5 MB سے بڑی ہے۔ چھوٹی تصویر چنیں۔",
        "photo_bad_type": "صرف JPG، PNG یا WEBP تصاویر قبول ہیں۔",
        "photo_unreadable": "یہ فائل تصویر کے طور پر نہیں پڑھی جا سکی۔",
        "photo_too_small": "یہ تصویر بہت چھوٹی ہے۔ کم از کم 100 پکسل چوڑی تصویر استعمال کریں۔",
        "photo_pending": "اس سرور پر تصویر کا تجزیہ دستیاب نہیں، اس لیے یہ جواب صرف آپ کی تحریر پر مبنی ہے۔",
        "vision_title": "تصویر کا تجزیہ (ہمارا اپنا ماڈل، DermaVC-Net)",
        "vision_possible": "ممکنہ مماثلتیں، تشخیص نہیں:",
        "vision_note": "یہ ماڈل جلد کے 7 قسم کے نشانوں کی قریب سے لی گئی تصاویر پر سیکھا گیا ہے، زیادہ تر تل۔ یہ خارش، ایکزیما یا کیل مہاسوں کو نہیں پہچان سکتا، اور عام موبائل تصاویر اس کے لیے مشکل ہیں۔",
        "vision_unclear": "اس ماڈل کے لیے تصویر واضح نہیں، اس لیے کوئی نتیجہ قابلِ بھروسا نہیں۔ فکر ہو تو ڈاکٹر سے ملیں۔",
        "vision_mel": "انتباہ: تصویر کے تجزیے میں میلانوما کی ممکنہ علامت ملی ({p}% امکان)۔ براہ کرم جلد ڈاکٹر سے ملیں۔",
        "vision_heatmap": "ماڈل نے کہاں دیکھا (Grad-CAM)",
        "text_model_title": "علامات کا جائزہ (ہمارا ماڈل، DermaVC-Text)",
        "text_model_possible": "ممکنہ جلدی امراض (یہ حتمی تشخیص نہیں ہے):",
        "text_model_note": "یہ ماڈل انگریزی، رومن اردو اور اردو میں لکھی گئی علامات کی بنیاد پر 24 جلدی امراض کی درجہ بندی کرتا ہے۔",
        "text_model_unclear": "علامات کی تفصیل کم ہونے کی وجہ سے حتمی مماثلت واضح نہیں۔ ضرورت پڑنے پر ڈاکٹر سے رجوع کریں۔",
        "privacy": "اپنا نام، فون نمبر یا پتہ درج نہ کریں۔",
        "too_long": f"پیغام بہت لمبا ہے۔ اسے {MAX_CHARS} حروف سے کم رکھیں۔",
        "limit": "اس سیشن کی حد پوری ہو گئی۔ نئی چیٹ کے لیے صفحہ ری فریش کریں۔",
        "kb_offline": "علمی ذخیرہ دستیاب نہیں، اس لیے جواب نہیں دیا جا سکتا۔",
        "answer_intro": "آپ کی علامات سے ملتی جلتی معلومات ہمارے علمی ذخیرے سے۔ یہ عمومی معلومات ہیں، تشخیص نہیں۔",
        "no_match": "میں اسے جلد کے کسی مسئلے سے نہیں ملا سکا۔ براہ کرم بتائیں کہ مسئلہ کہاں ہے، کتنے عرصے سے ہے اور خارش یا درد ہے یا نہیں۔ فکر ہو تو ڈاکٹر سے ملیں۔",
        "greeting": "السلام علیکم! میں Vital Check AI ہوں۔ اپنی جلد کا مسئلہ بتائیں: کہاں ہے، کتنے عرصے سے ہے اور خارش یا درد ہے یا نہیں۔",
        "thanks": "خوش آمدید۔ اگر کچھ بدلے یا بگڑے تو ڈاکٹر سے ملیں۔",
        "bye": "خیال رکھیں۔ اگر جلد کا مسئلہ بڑھے تو ڈاکٹر سے ملیں۔",
        "need_details": "براہ کرم کچھ مزید بتائیں تاکہ درست معلومات تلاش کی جا سکیں: مسئلہ جسم کے کس حصے میں ہے، کتنے دن سے ہے، کیا خارش یا درد ہے، اور کیا یہ پھیل رہا ہے؟ آپ تصویر بھی شامل کر سکتے ہیں۔",
        "report_error": "رپورٹ نہیں بن سکی۔",
        "chunks": "حصے",
        "followup_title": "مزید غور کرنے یا ڈاکٹر کو بتانے کے لیے مفید سوالات:",
        "source_ref": "ماخذ:",
        "context_used": "پہلا پیغام + یہ پیغام:",
        "intake_title": "علامات کی رہنما فہرست",
        "intake_help": "جو معلوم ہو وہ بھریں اور بھیجیں۔ آپ آزاد متن بھی لکھ سکتے ہیں۔",
        "intake_submit": "فہرست بھیجیں",
        "gap_title": "یہ معلومات جواب کو بہتر بنا سکتی ہیں",
        "gap_note": "ان کے جواب دینے سے مماثلت بہتر ہو سکتی ہے۔ یہ لازمی نہیں۔",
        "triage_title": "اس جواب پر اعتماد",
        "triage_note": "یہ ماڈل کے اعتماد، ماخذ اور تفصیل کی مکمل ہونے سے ناپا گیا ہے۔",
    },
}

EXTRA = {
    "en": {
        "hint": "Use the + button in the chat box to add a skin photo.",
        "chips": ["Urdu and English", "Emergency check", "Photos never stored"],
        "photo_only_user": "Photo (no description)",
        "alert_title": "This may be an emergency",
        "call": "Call Rescue 1122",
        "top_label": "Closest match",
        "others_label": "Other possibilities",
        "conf": "confidence",
        "explain_title": "Why this answer? (explainability)",
        "explain_note": "These words influenced the model most. This is not a diagnosis.",
        "why_terms": "Why this answer? {terms}",
        "why_strength": "Top-word strength",
        "evidence": "Evidence: {level}",
        "level_strong": "strong",
        "level_moderate": "moderate",
        "level_weak": "weak",
        "model_used": "Model: {name}",
        "model_compare_title": "Compare our models",
        "production_why": "Why Model A is used",
        "model_compare_note": "Same locked human test set; display only.",
        "hint_title": "Suggested question to ask next",
        "hint_helpful": "This hint helped",
        "hint_saved": "Thanks — your feedback helps later answers.",
        "pipeline": "Pipeline",
        "urgency": "Urgency: {level}",
        "level_emergency": "Emergency",
        "level_doctor_soon": "See doctor soon",
        "level_self_care": "General guidance",
        "level_info": "Information",
        "step_gate": "Safety gate",
        "step_model": "Model",
        "step_sources": "Sources",
        "step_output": "Output",
        "vision_abstain": "Result withheld: {reason}.",
        "vision_quality": "Image check: blur {blur}, skin-like pixels {skin}%.",
        "features": [
            {"icon": "⌨️", "title": "Describe it", "body": "Write your symptoms in English, Urdu or Roman Urdu."},
            {"icon": "📷", "title": "Add a photo", "body": "Our own model suggests possible matches. Photos are never stored."},
            {"icon": "🩺", "title": "Know when to see a doctor", "body": "Sourced guidance, never a diagnosis."},
        ],
    },
    "ur": {
        "hint": "تصویر شامل کرنے کے لیے چیٹ باکس کا + بٹن استعمال کریں۔",
        "chips": ["اردو اور انگریزی", "ہنگامی جانچ", "تصاویر محفوظ نہیں کی جاتیں"],
        "photo_only_user": "تصویر (بغیر تفصیل)",
        "alert_title": "یہ ہنگامی صورتحال ہو سکتی ہے",
        "call": "Rescue 1122 پر کال کریں",
        "top_label": "سب سے قریبی مماثلت",
        "others_label": "دیگر امکانات",
        "conf": "اعتماد",
        "explain_title": "یہ جواب کیوں آیا؟ (وضاحت)",
        "explain_note": "ان الفاظ نے ماڈل کے نتیجے کو سب سے زیادہ متاثر کیا۔ یہ تشخیص نہیں ہے۔",
        "why_terms": "یہ جواب کیوں آیا؟ {terms}",
        "why_strength": "سب سے اہم لفظ کی طاقت",
        "evidence": "شواہد: {level}",
        "level_strong": "مضبوط",
        "level_moderate": "درمیانہ",
        "level_weak": "کمزور",
        "model_used": "ماڈل: {name}",
        "model_compare_title": "ہمارے ماڈلز کا موازنہ",
        "production_why": "ماڈل A کیوں استعمال ہوتا ہے",
        "model_compare_note": "یہی بند انسانی ٹیسٹ سیٹ؛ صرف نمائش کے لیے۔",
        "hint_title": "اگلا تجویز کردہ سوال",
        "hint_helpful": "یہ سوال مفید تھا",
        "hint_saved": "شکریہ — آپ کی رائے بعد کے جوابات کو بہتر بناتی ہے۔",
        "pipeline": "پائپ لائن",
        "urgency": "فورییت: {level}",
        "level_emergency": "ہنگامی",
        "level_doctor_soon": "جلد ڈاکٹر سے ملیں",
        "level_self_care": "عمومی رہنمائی",
        "level_info": "معلومات",
        "step_gate": "حفاظتی جانچ",
        "step_model": "ماڈل",
        "step_sources": "ماخذ",
        "step_output": "جواب",
        "vision_abstain": "نتیجہ روکا گیا: {reason}۔",
        "vision_quality": "تصویر کی جانچ: دھندلاپن {blur}، جلد جیسے پکسل {skin}%۔",
        "features": [
            {"icon": "⌨️", "title": "بیان کریں", "body": "اپنی علامات انگریزی، اردو یا رومن اردو میں لکھیں۔"},
            {"icon": "📷", "title": "تصویر شامل کریں", "body": "ہمارا اپنا ماڈل ممکنہ مماثلتیں بتاتا ہے۔ تصاویر کبھی محفوظ نہیں ہوتیں۔"},
            {"icon": "🩺", "title": "جانیں کب ڈاکٹر سے ملیں", "body": "حوالہ جاتی رہنمائی، تشخیص نہیں۔"},
        ],
    },
}

lang_label = st.session_state.get("lang_label", "English")
lang = "ur" if lang_label == "اردو" else "en"
t = {**TEXT[lang], **EXTRA[lang]}

# ----------------------------------------------------------------------------
# Backend (loaded once per server, not on every click)
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Getting things ready...")
def load_backend():
    backend = {"retrieve": None, "retrieve_scored": None, "kb_chunks": 0, "kb_error": None}
    try:
        from src.embed_store import build, get_collection, warm_up
        warm_up()   # import of sentence-transformers takes ~50s; do it off the request path
        if get_collection().count() == 0:   # first start on a fresh server: chroma_db is not in Git
            build()
        backend["kb_chunks"] = get_collection().count()
        from src.retriever import retrieve, retrieve_with_scores
        backend["retrieve"] = retrieve
        backend["retrieve_scored"] = retrieve_with_scores
    except Exception as e:
        backend["kb_error"] = str(e)
    return backend


backend = load_backend()


@st.cache_resource(show_spinner="Loading the photo model...")
def load_vision():
    """DermaVC-Net, loaded once and only when the first photo arrives. Returns (model or None, reason)."""
    if not skin_model.is_available():
        return None, skin_model.why_unavailable()
    try:
        return skin_model.SkinModel(), ""
    except skin_model.SkinModelError as e:
        return None, str(e)


@st.cache_resource(show_spinner="Loading the symptom classifier...")
def load_text_classifier():
    """DermaVC-Text, loaded once. Returns (model or None, reason)."""
    if not text_model.is_available():
        return None, text_model.why_unavailable()
    try:
        return text_model.TextModel(), ""
    except text_model.TextModelError as e:
        return None, str(e)

# ----------------------------------------------------------------------------
# Session state
# ----------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "req_times" not in st.session_state:
    st.session_state.req_times = []   # recent request times for the rate limit
if "photo_key" not in st.session_state:
    st.session_state.photo_key = 0   # changing this key empties the photo box after a photo is sent
if "last_trace" not in st.session_state:
    st.session_state.last_trace = None   # most recent message's step-by-step record, for the Workflow tab


def set_pending(text):
    st.session_state.pending = text


def clear_chat():
    st.session_state.messages = []


def bandit_state():
    """Session-scoped bandit counts; no clinical behavior depends on this state."""
    if "bandit_state" not in st.session_state:
        st.session_state.bandit_state = new_bandit_state()
    return st.session_state.bandit_state


# ----------------------------------------------------------------------------
# Rendering helpers
# ----------------------------------------------------------------------------
def render_user(text, photo=None):
    if photo:
        _, right = st.columns([2, 1])
        right.image(photo)
    st.markdown(
        f'<div class="user-row"><div class="user-bubble" dir="auto">{html.escape(text)}</div></div>',
        unsafe_allow_html=True,
    )


def render_sources(sources, expanded=False):
    if not sources:
        return
    with st.expander(t["sources"], expanded=expanded):
        for s in sources:
            st.markdown(f"**{s['title']}**")
            st.caption(s["text"][:300] + ("..." if len(s["text"]) > 300 else ""))
            if s.get("source_name") and s.get("source_url"):
                st.markdown(f"{t['source_ref']} [{s['source_name']}]({s['source_url']})")


def render_vision(v):
    """Photo analysis card: top-3 possible matches, an honest note and the Grad-CAM heatmap."""
    st.markdown(f"**{t['vision_title']}**")
    if not v.get("confident"):
        st.caption(t["vision_unclear"])
        if v.get("abstain_reason"):
            st.caption(t["vision_abstain"].format(reason=v["abstain_reason"].replace("_", " ")))
    quality = v.get("quality") or {}
    if quality:
        st.caption(
            t["vision_quality"].format(
                blur=quality.get("blur", "?"),
                skin=round(float(quality.get("skin_fraction", 0)) * 100),
            )
        )
    if v.get("confident"):
        st.caption(t["vision_possible"])
        key = "label_ur" if lang == "ur" else "label_en"
        for item in v["top"]:
            st.progress(item["probability"], text=f"{item[key]}: {round(item['probability'] * 100)}%")
    if v.get("heatmap_png"):
        with st.expander(t["vision_heatmap"]):
            st.image(v["heatmap_png"])
    st.caption(t["vision_note"])


def confidence_level(p):
    return "hi" if p >= 0.75 else "mid" if p >= 0.5 else "lo"


def scroll_to_latest():
    """Scroll the chat to the newest message after a reply.

    Streamlit keeps the page at the top, so the newest answer can be off-screen. The chat lives in the
    app's own scroll container (stAppScrollToBottomContainer), not the window. The changing comment below
    makes the component reload on every send, so the script runs each time.
    """
    # The anchor must come after the newest answer, so it is rendered here, not before handle().
    st.markdown(
        '<div id="vc-chat-end" style="scroll-margin-bottom: 7rem"></div>', unsafe_allow_html=True
    )
    st.session_state.scroll_n = st.session_state.get("scroll_n", 0) + 1
    st.iframe(
        f"""
        <script>
        (function () {{
          const w = window.parent;
          const doc = w.document;
          const run = () => {{
            try {{
              const end = doc.getElementById("vc-chat-end");
              if (end) {{ end.scrollIntoView({{block: "end", behavior: "instant"}}); }}
            }} catch (e) {{}}
          }};
          // Streamlit scrolls to the bottom again while it finishes the rerun (footer included).
          // Keep the newest answer in view until the page settles, then stop watching.
          if (w.__vcScrollObs) {{ w.__vcScrollObs.disconnect(); w.__vcScrollObs = null; }}
          let timer = null;
          const main = doc.querySelector('[data-testid="stAppScrollToBottomContainer"]') || doc.body;
          const obs = new w.MutationObserver(() => {{
            clearTimeout(timer);
            timer = setTimeout(run, 200);
          }});
          obs.observe(main, {{childList: true, subtree: true}});
          w.__vcScrollObs = obs;
          run();
          [100, 250, 500, 900].forEach((ms) => setTimeout(run, ms));
          setTimeout(() => {{
            obs.disconnect();
            if (w.__vcScrollObs === obs) {{ w.__vcScrollObs = null; }}
            run();
          }}, 5000);
        }})();
        </script>
        <!-- scroll {st.session_state.scroll_n} -->
        """,
        height=1,
    )


def render_text_pred(tp, explanation=None):
    """Symptom analysis card: closest match, other possibilities and word-level explanation."""
    def show_explanation():
        raw_terms = (explanation or {}).get("terms") or []
        if not raw_terms:
            return
        terms = explanation_terms(explanation)
        summary = ", ".join(f"**{html.escape(term)}** ({score:.2f})" for term, score in terms)
        st.markdown(t["why_terms"].format(terms=summary))
        top = min(1.0, max(0.0, terms[0][1]))
        st.progress(top, text=f"{t['why_strength']}: {round(top * 100)}%")
        with st.expander(t["explain_title"]):
            st.markdown(
                ", ".join(
                    f"**{html.escape(str(item['term']))}** ({round(float(item['score']), 2)})"
                    for item in raw_terms
                )
            )
            st.caption(f"{(explanation or {}).get('method', '')}. {t['explain_note']}")

    if not tp.get("confident"):
        st.markdown(f"**{t['text_model_title']}**")
        st.caption(t["text_model_unclear"])
        st.caption(t["text_model_note"])
        show_explanation()
        return
    name_key = "name_ur" if lang == "ur" else "name"
    top, others = tp["top"][0], tp["top"][1:]
    pct = round(top["probability"] * 100)
    st.markdown(
        f'<div class="topmatch"><div class="lbl">{html.escape(t["top_label"])}</div>'
        f'<div class="name">{html.escape(top[name_key])}</div>'
        f'<span class="badge {confidence_level(top["probability"])}">{pct}% {html.escape(t["conf"])}</span>'
        f'<div class="bar"><span style="width:{pct}%"></span></div></div>', unsafe_allow_html=True)
    if others:
        rows = "".join(
            f'<div class="row"><span class="t">{html.escape(o[name_key])}</span>'
            f'<span class="b"><span style="width:{round(o["probability"] * 100)}%"></span></span>'
            f'<span class="p">{round(o["probability"] * 100)}%</span></div>' for o in others)
        st.markdown(f'<div class="others"><div class="lbl" style="font-size:.74rem;color:var(--muted)">'
                    f'{html.escape(t["others_label"])}</div>{rows}</div>', unsafe_allow_html=True)
    st.caption(f"{t['text_model_title']}. {t['text_model_possible']}")
    show_explanation()


def render_answer_strip(m):
    """Badge row summarizing evidence strength and model used for the answer."""
    level = evidence_strength(m)
    urgency = urgency_level(m)
    urgency_bg = "#FBECED" if urgency == "emergency" else "#FCF2DE" if urgency == "doctor_soon" else "#E5F2F2"
    urgency_label = html.escape(t["urgency"].format(level=html.escape(t[f"level_{urgency}"])))
    evidence_label = html.escape(t["evidence"].format(level=html.escape(t[f"level_{level}"])))
    model_label = html.escape(t["model_used"].format(name=model_badge(m)))
    st.markdown(
        '<div style="margin:.35rem 0;display:flex;gap:.4rem;flex-wrap:wrap">'
        f'<span style="background:{urgency_bg};color:#0E2230;border-radius:999px;padding:.12rem .5rem;font-size:.72rem;font-weight:600">{urgency_label}</span>'
        f'<span style="background:#E5F2F2;color:#0E2230;border-radius:999px;padding:.12rem .5rem;font-size:.72rem;font-weight:600">{evidence_label}</span>'
        f'<span style="background:#FCF2DE;color:#0E2230;border-radius:999px;padding:.12rem .5rem;font-size:.72rem;font-weight:600">{model_label}</span>'
        '</div>',
        unsafe_allow_html=True,
    )
    chips = "".join(
        f'<span style="background:#F4F7F8;color:#0E2230;border-radius:6px;padding:.12rem .4rem;font-size:.7rem">'
        f'{html.escape(t[f"step_{step['key']}"])}: <b>{html.escape(step["status"])}</b></span>'
        for step in workflow_steps(m)
    )
    st.markdown(
        '<div style="margin:.25rem 0;display:flex;gap:.3rem;flex-wrap:wrap;align-items:center">'
        f'<span style="font-size:.7rem;color:var(--muted);font-weight:600">{html.escape(t["pipeline"])}</span>'
        f'{chips}</div>',
        unsafe_allow_html=True,
    )
    with st.expander(t["model_compare_title"]):
        st.caption(t["production_why"])
        for row in model_compare(m):
            st.markdown(
                f"**{row['name']}** — {row['metric']} · {row['params']} · {row['status']}  \n{row['reason']}"
            )
        st.caption(t["model_compare_note"])


def render_triage(m):
    """Show the information-only confidence score attached by the pipeline."""
    triage = m.get("triage")
    if not triage:
        return
    pct = round(float(triage["score"]) * 100)
    with st.expander(f"{t['triage_title']}: {pct}% ({triage['label_text']})"):
        st.progress(float(triage["score"]))
        st.caption(t["triage_note"])
        st.caption(triage["disclaimer"])


def render_gaps(m):
    """Show optional follow-up questions for details the user did not provide."""
    gaps = m.get("gaps") or []
    if not gaps:
        return
    with st.expander(t["gap_title"]):
        st.caption(t["gap_note"])
        for gap in gaps:
            st.markdown(f"- {html.escape(str(gap.get('question','')))}")


def render_message(m):
    if m["role"] == "user":
        render_user(m["content"], m.get("photo"))
    elif m.get("kind") == "alert":
        st.markdown(
            f'<div class="alert"><div class="ttl">🚨 {html.escape(t["alert_title"])}</div>{html.escape(m["content"])}'
            f'<br><a class="call" href="tel:1122">{html.escape(t["call"])}</a></div>', unsafe_allow_html=True)
    else:
        with st.chat_message("assistant", avatar="🩺"):
            if m.get("text_pred"):
                render_text_pred(m["text_pred"], m.get("explanation"))
            # Render as plain text to prevent XSS (user/pipeline content must never execute as HTML).
            st.markdown(str(m.get("content") or "").replace("<", "&lt;").replace(">", "&gt;"))
            render_answer_strip(m)
            render_triage(m)
            render_gaps(m)
            if m.get("context_used"):
                st.caption(f"{t['context_used']} “{m['context_used']}”")
            if m.get("vision"):
                render_vision(m["vision"])
            elif m.get("photo_note"):
                st.caption(t["photo_pending"])
            if m.get("followups"):
                st.markdown(f"**{t['followup_title']}**")
                choice = st.session_state.get("bandit_choice")
                hint_index = HINT_INDEX.get(choice, -1)
                for i, q in enumerate(m["followups"]):
                    if m is st.session_state.messages[-1] and i == hint_index:
                        st.caption(t["hint_title"])
                        st.markdown(f"- **{html.escape(str(q))}**")
                        if st.session_state.get("bandit_rewarded"):
                            st.caption(t["hint_saved"])
                        elif st.button(
                            t["hint_helpful"],
                            key=f"hint_{i}_{st.session_state.get('hint_n', 0)}",
                        ):
                            bandit_reward(bandit_state(), choice, 1.0)
                            st.session_state.bandit_rewarded = True
                            st.rerun()
                    else:
                        st.markdown(f"- {html.escape(str(q))}")
            render_sources(m.get("sources"))


MIN_MATCH_SCORE = float(os.getenv("MIN_MATCH_SCORE", str(DEFAULT_MIN_MATCH_SCORE)))


def handle(prompt, photo=None):
    prompt = normalize_prompt(prompt)
    answers = parse_intake_prompt(prompt)
    if not prompt and photo is None:
        return
    if prompt:
        ok, _ = check_input_length(prompt)
        if not ok:
            st.warning(t["too_long"])
            return
    ok, _, st.session_state.req_times = check_rate_limit(st.session_state.req_times)
    if not ok:
        st.warning(t["limit"])
        return

    user_text = prompt or t["photo_only_user"]
    history = [
        m["content"] for m in st.session_state.messages
        if m["role"] == "user" and m.get("content") and m["content"] != t["photo_only_user"]
    ][-4:]
    st.session_state.messages.append({"role": "user", "content": user_text, "photo": photo})
    render_user(user_text, photo)

    vmodel, vision_error = (load_vision() if photo else (None, ""))
    tmodel, _ = load_text_classifier()

    res = run_pipeline(
        prompt,
        photo=photo,
        lang=lang,
        answers=answers,
        history=history,
        text_model_obj=tmodel,
        vision_model_obj=vmodel,
        vision_unavailable_reason=vision_error,
        retrieve_fn=backend["retrieve"],
        retrieve_scored_fn=backend["retrieve_scored"],
        min_match_score=MIN_MATCH_SCORE,
    )
    st.session_state.last_trace = res["trace"]
    st.session_state.messages.append(res["message"])
    st.session_state.hint_n = st.session_state.get("hint_n", 0) + 1
    st.session_state.bandit_choice = bandit_choose(bandit_state())
    st.session_state.bandit_rewarded = False
    render_message(res["message"])


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
def pill(label, ok):
    cls, word = ("ok", t["on"]) if ok else ("off", t["off"])
    return f'<div class="pill-row"><span>{label}</span><span class="pill {cls}">{word}</span></div>'


with st.sidebar:
    st.markdown(f"**{t['how_title']}**")
    for i, label in enumerate(t["steps"], 1):
        st.markdown(f'<div class="step"><span class="step-n">{i}</span><span>{label}</span></div>', unsafe_allow_html=True)
    st.divider()
    st.markdown(f"**{t['status']}**")
    kb_ok = backend["retrieve"] is not None
    text_ok = text_model.is_available()
    st.markdown(
        pill(t["safety"], True)
        + pill(t["text_status"], text_ok)
        + pill(f"{t['kb']} ({backend['kb_chunks']} {t['chunks']})", kb_ok),
        unsafe_allow_html=True,
    )
    st.divider()
    report_slot = st.empty()   # filled at the end of the script, after the newest answer exists
    st.button(t["clear"], on_click=clear_chat)
    st.markdown(f'<p class="side-note">{t["privacy"]}</p>', unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# Main page
# ----------------------------------------------------------------------------
pending = st.session_state.pop("pending", None)
typed = st.chat_input(
    t["placeholder"], accept_file=True, file_type=["jpg", "jpeg", "png", "webp"]
)
text_in, file_in = "", None
if typed:
    text_in = (typed["text"] or "").strip()
    file_in = typed["files"][0] if typed["files"] else None
prompt = text_in or pending

chat_tab, workflow_tab = st.tabs([t["chat_tab"], t["workflow_tab"]])

with chat_tab:
    st.markdown(f'<div class="notice">{t["notice"]}</div>', unsafe_allow_html=True)

    with st.expander(t["intake_title"], expanded=False):
        st.caption(t["intake_help"])
        answers = {}
        option_key = "options_ur" if lang == "ur" else "options_en"
        for field in FIELDS:
            label = field["ur"] if lang == "ur" else field["en"]
            answers[field["key"]] = st.selectbox(
                label,
                [""] + field[option_key],
                key=f"intake_{field['key']}",
            )
        completeness = intake_completeness(answers, lang)
        st.caption(f"{completeness['answered']}/{completeness['total']}")
        st.button(
            t["intake_submit"],
            key="intake_submit",
            disabled=completeness["answered"] == 0,
            on_click=set_pending,
            args=(build_intake_prompt(answers, lang),),
        )

    if not st.session_state.messages and not prompt:
        st.markdown(f'<div class="hero-title">{t["title"]}</div>', unsafe_allow_html=True)
        st.markdown(f'<p class="hero-sub">{t["sub"]}</p>', unsafe_allow_html=True)
        chips = "".join(f'<span class="chip">{c}</span>' for c in t["chips"])
        st.markdown(f'<div class="chips">{chips}</div>', unsafe_allow_html=True)
        ui.grid(t["features"])
        st.markdown(f'<p class="hint">{t["hint"]}</p>', unsafe_allow_html=True)
        for i, example in enumerate(t["examples"]):
            st.button(example, key=f"ex{i}", on_click=set_pending, args=(example,))

    for m in st.session_state.messages:
        render_message(m)

    if prompt or file_in is not None:
        photo_bytes = None
        if file_in is not None:
            try:
                photo_bytes = prepare_image(file_in.getvalue())
            except ImageError as e:
                st.warning(t[f"photo_{e.code}"])
            except Exception as e:
                st.warning(f"{t['photo_error']} ({type(e).__name__})")
        if prompt or photo_bytes:
            handle(prompt, photo_bytes)
            scroll_to_latest()

with workflow_tab:
    render_trace(st.session_state.last_trace, lang)

# PDF report button (built last so it includes the message that was just answered)
if any(m["role"] == "assistant" for m in st.session_state.messages):
    try:
        with report_slot:
            st.download_button(
                t["download"],
                data=build_report(st.session_state.messages, lang),
                file_name="vitalcheck_report.pdf",
                mime="application/pdf",
            )
    except Exception as e:
        report_slot.caption(f"{t['report_error']} ({type(e).__name__})")
