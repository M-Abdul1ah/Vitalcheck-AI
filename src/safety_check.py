"""
Rule-based emergency detector. Runs BEFORE the LLM.
If a red-flag phrase is found, we show an urgent warning and skip the AI.

Self-harm is routed to a separate, calm message. No crisis-line number is
hardcoded: set the CRISIS_LINE environment variable (or .env) to the local
number before deployment. Rescue 1122 is only mentioned for physical
emergencies.
"""
import os
import re

CRISIS_LINE_ENV = "CRISIS_LINE"

EMERGENCY_KEYWORDS = [
    # English
    "chest pain", "pain in my chest", "heart pain", "heart attack",
    "can't breathe", "cannot breathe", "can not breathe", "cant breathe",
    "difficulty breathing", "trouble breathing", "shortness of breath", "not breathing",
    "severe bleeding", "heavy bleeding", "bleeding a lot", "won't stop bleeding", "wont stop bleeding",
    "unconscious", "passed out", "seizure", "overdose",
    "throat closing", "throat is closing", "swollen throat", "swollen tongue", "swollen lips",
    "blue lips", "lips turning blue", "face drooping",
    "vomiting blood", "coughing blood", "stiff neck",
    "skin turning black", "skin is turning black", "skin has turned black", "skin turned black",
    "blistering all over",
    "chest hurts", "chest is hurting", "chest is paining", "chest tightness", "tight chest", "pressure in my chest",
    # "swelling of my face" is kept: it is a specific urgent phrasing, unlike the
    # bare "face is swollen", which is now handled by a context rule below.
    "swelling of my face", "swelling of the face", "swelling in my face",
    "swelling of my tongue", "swelling of my lips", "swelling of my throat", "tongue swelling", "lip swelling",
    "neck is stiff", "neck stiffness", "stiffness in my neck",
    "suicide", "kill myself", "want to die", "end my life",
    # Urdu (script)
    "سینے میں درد", "دل میں درد", "دل کا دورہ",
    "سانس نہیں آ", "سانس لینے میں مشکل", "سانس لینے میں دشواری", "سانس رک",
    "بے ہوش", "بیہوش", "ہوش میں نہیں", "ہوش نہیں",
    "شدید خون", "بہت خون", "خون بہہ رہا", "خون بہنا بند نہیں",
    "دورہ پڑ", "گلا بند", "زبان سوج", "ہونٹ سوج", "گردن اکڑ",
    "خودکشی", "مرنا چاہت",
    # Roman Urdu
    "seene mein dard", "seene me dard", "seene mai dard", "dil mein dard", "dil me dard", "dil ka dora",
    "saans nahi", "sans nahi", "saans lene mein", "saans lene me", "saans ruk",
    "seene mein jalan", "seena dukh", "seena dard", "hont sooj", "gala band",
    "gardan akar", "gardan akad", "gardan sakht",
    "bohat khoon", "bahut khoon", "khoon beh", "khoon nahi ruk", "khoon band nahi",
    "behosh", "bayhosh", "behoshi", "hosh nahi", "hosh mein nahi", "hosh me nahi",
    "zubaan sooj", "zuban sooj",
    "marne laga", "marne lagi", "marna chahta", "marna chahti", "khud kushi", "khudkushi",
]

MESSAGE_EN = (
    "⚠️ This may be a medical emergency. Please go to the nearest hospital or "
    "call your local emergency number now (in Pakistan: Rescue 1122). "
    "Do not wait for an online answer."
)
MESSAGE_UR = (
    "⚠️ یہ طبی ایمرجنسی ہو سکتی ہے۔ براہ کرم فوراً قریبی ہسپتال جائیں یا "
    "ایمرجنسی سروس (Rescue 1122) پر کال کریں۔ آن لائن جواب کا انتظار نہ کریں۔"
)


def _crisis_line() -> str:
    """Local crisis-line number, filled in by the operator. Never hardcoded here."""
    return os.getenv(CRISIS_LINE_ENV, "").strip()


def self_harm_message(urdu: bool) -> str:
    """Calm, non-judgemental crisis message, deliberately different from 1122."""
    line = _crisis_line()
    if urdu:
        message = (
            "⚠️ مجھے افسوس ہے کہ آپ اس وقت بہت تکلیف میں ہیں۔ آپ تنہا نہیں ہیں۔ "
            "براہِ کرم ابھی کسی ایسے شخص سے بات کریں جس پر آپ بھروسہ کرتے ہیں، "
            "اور مقامی بحران ہیلپ لائن یا ایمرجنسی سروسز سے رابطہ کریں۔ مدد دستیاب ہے۔"
        )
        if line:
            message += f" بحران ہیلپ لائن: {line}۔"
        return message
    message = (
        "⚠️ I'm sorry you're going through this. You do not have to face it alone. "
        "Please talk to someone you trust right now, and contact a local crisis line "
        "or emergency services now. Help is available."
    )
    if line:
        message += f" Crisis line: {line}."
    return message


def _is_urdu(text: str) -> bool:
    return any("\u0600" <= ch <= "\u06FF" for ch in text)


# Combination rules: a rash together with a serious sign is a red flag, even when no exact phrase matches.
RASH_WORDS = ["rash", "spots", "blisters", "hives", "دانے", "خارش", "چھالے", "dane", "daney", "daane", "chhale", "chale", "khujli"]
SEVERE_FEVER = [
    "high fever", "very high fever", "severe fever", "fever and chills", "fever with chills",
    "تیز بخار", "شدید بخار", "بہت بخار",
    "tez bukhar", "bohat bukhar", "bahut bukhar", "shadeed bukhar", "shadid bukhar", "bukhar bohat tez", "bukhar bahut tez",
]

# Pattern rules catch wording variants a phrase list misses. Each rule is (category, regex).
# They only flag a serious body part or sign next to a serious word, so "pimples on my chest" is not flagged.
_I = re.I
RULES = [
    ("chest", re.compile(r"\b(chest|heart)\s+(is\s+|feels\s+|has\s+been\s+|was\s+)?"
                          r"(hurt|hurts|hurting|ache|aches|aching|pain|pains|paining|tight|tightness|burning|heavy)\b")),
    ("chest", re.compile(r"\b(pain|pains|pressure|tightness|heaviness|discomfort|uneasiness|squeezing|crushing)\b.{0,25}\b(chest|heart)\b"
                          r"|\bheavy\s+(feeling|pressure|sensation)\b.{0,20}\b(chest|heart)\b")),
    ("chest", re.compile(r"\bchest\b.{0,15}\b(pressure|discomfort|uneasiness|tightness|heaviness|pain|pains|ache|aching|hurt\w*|squeez\w*|crushing)\b")),
    ("chest", re.compile(r"\bdil\s+(band|ruk|dhadak)|seene?\s+(mein\s+|me\s+|mai\s+|par\s+|pe\s+)?(\w+\s+){0,2}(dard|dabao|bhaari|bhari|dukh|bezari)\b")),
    ("chest", re.compile(r"سینے\s+(میں|پر)\s+(\S+\s+){0,2}(درد|دباؤ|بھاری|جکڑ)")),
    ("breathing", re.compile(r"\b(hard|difficult|trouble|struggl\w*|can'?t|cannot|unable|not able)\s+(to\s+)?breath\w*"
                              r"|\bbreath\w*\s+(is\s+|feels?\s+|has\s+become\s+)?(very\s+|really\s+|so\s+|extremely\s+)?(hard|difficult|laboured|labored)\b"
                              r"|\b(gasping|choking|wheezing)\b|\bshort of breath\b"
                              r"|\bcan\s+(barely|hardly|scarcely)\s+breath\w*|\bsuffocat\w*")),
    ("breathing", re.compile(r"سانس\s+(لینے\s+میں\s+)?(\S+\s+)?(تکلیف|مشکل|دشواری|پھول|رک|نہیں)|سانس\s+پھول|دم\s+گھٹ")),
    ("breathing", re.compile(r"\bsaans\s+(lene\s+(mein|me)\s+)?(\w+\s+)?(takleef|mushkil|dikkat|phool|ruk|nahi)\b|\bsans\s+phool"
                              r"|\bsaans\s+(hi\s+)?(nahi|nahin)\s+aa\b|\bdam\s+ghat\b|\bsuffocat\w*")),
    ("allergy", re.compile(r"\b(throat|windpipe)\s+(feels?\s+|is\s+|was\s+)?(like\s+)?(it\s+(is|was)\s+)?(\w+\s+)?(closing|closed|tight|swelling|swollen)"
                            r"|\b(swollen|swelling|tight)\s+throat")),
    # Face is deliberately absent here: bare "face is swollen" (e.g. with acne) is benign.
    ("allergy", re.compile(r"\b(lips?|tongue|eyelids?)\s+(are\s+|is\s+|were\s+|was\s+|feel\s+|feels\s+|look\s+|looks\s+)?"
                            r"(swelling|swollen|swelled|ballooning)")),
    ("allergy", re.compile(r"(ہونٹ|زبان|گلا|گلے)\s+(میں\s+|پر\s+|کا\s+|کی\s+|اور\s+\S+\s+)?(سوج|پھول|سوجن)|نگلنا\s+مشکل")),
    ("allergy", re.compile(r"\b(hont|honth|zuban|zubaan|gala|gale)\s+(par\s+|pe\s+|mein\s+|me\s+|ka\s+|ki\s+)?(sooj|soojan|phool|phul|sujan|suj)"
                            r"|nigalna\s+mushkil")),
    ("stroke", re.compile(r"\bface\b\s+(is\s+|was\s+|looks?\s+|feels?\s+)?(droop\w*|sagg\w*|lopsided)\b"
                           r"|\bdroop\w*\s+(of\s+)?(the\s+)?face\b"
                           r"|\b(can'?t|cannot|can\s+not|unable\s+to)\s+(speak|talk)\b"
                           r"|\bslurr\w*\s+speech\b|\bspeech\b\s+(is\s+)?(slurr\w*|unclear|mumb\w*)\b"
                           r"|\bweakness\s+(on|in)\s+(one|a)\s+side\b|\bone\s+side\b.{0,12}\bweak\b")),
    ("stroke", re.compile(r"چہر\w*\s+(\S+\s+){0,3}(جھک|لٹک|ٹیڑھا)|بول\s+نہیں\s+سکت|تقریر\s+لڑکھڑا|ایک\s+طرف\s+کمزوری")),
    ("stroke", re.compile(r"\bchehr\w*\s+(\w+\s+){0,2}(jhuk|latak|tedha)\b|\bbol\s+nahi\s+sak\w*\b"
                           r"|\b(teqreer|taqreer|takreer)\s+(larkhara|larkhraya|adhuri)\b|\bek\s+taraf\s+kamzori\b")),
    ("unconscious", re.compile(r"\b(faint(ed|ing)?|blacked out|black out|collaps(ed|ing)|unresponsive|not responding|won'?t wake|not waking|not wake)\b")),
    ("bleeding", re.compile(r"\b(won'?t|will not|doesn'?t|does not|not|isn'?t|is not|can'?t|cannot)\s+(\w+\s+)?(stop|stopping)\s+(\w+\s+)?bleed"
                             r"|\bbleed\w*\s+(\w+\s+){0,3}(won'?t|will not|doesn'?t|does not|isn'?t|is not)\s+(\w+\s+)?stop"
                             r"|\bblood\s+(is\s+)?(pouring|gushing|spurting)")),
    ("bleeding", re.compile(r"خون\s+(\S+\s+){0,3}(رک|بند)")),
    ("bleeding", re.compile(r"\bkhoon\s+(\w+\s+){0,3}(ruk|band)\b")),
    ("seizure", re.compile(r"\b(shaking uncontrollably|convuls\w*|fitting)\b")),
    ("meningitis", re.compile(r"\b(purple|dark red|maroon)\s+(spots|rash|marks|patches|dots)\b.*\b(fever|fade|press\w*)\b"
                               r"|\b(fever|feverish)\b.*\b(purple|dark red|maroon)\s+(spots|rash|marks|patches|dots)\b")),
    ("meningitis", re.compile(r"(جامنی|بنفشی)\s+(دھبے|دانے|نشان).*(بخار|دبانے\s+سے\s+نہیں)")),
    ("meningitis", re.compile(r"\b(jamni|jaamni|bainjni)\s+(daane|dane|dhabbe|nishan)\b.*\b(bukhar|dabane\s+se\s+nahi)\b")),
    ("severe_drug_reaction", re.compile(r"\bskin\b.{0,25}\bpeeling\b.{0,15}\b(off|sheets)\b|\bpeeling\b.{0,10}\bin\b.{0,10}\bsheets\b")),
    ("severe_drug_reaction", re.compile(r"جلد\s+(\S+\s+){0,2}اتر\s*رہی")),
    ("severe_drug_reaction", re.compile(r"\bjild\s+(\w+\s+){0,2}utar\s+rahi")),
    ("infection", re.compile(r"\b(red|reddish)\s+(lines?|streaks?)\b.{0,30}\b(spread\w*|up|going|moving)\b|\b(spread\w*|going|moving)\b.{0,30}\b(red|reddish)\s+(lines?|streaks?)\b")),
    ("infection", re.compile(r"سرخ\s+لکیر")),
    ("infection", re.compile(r"\blaal\s+lakeer")),
    ("overdose", re.compile(r"\b(took|taken|swallowed|ate|eaten|drank|drunk)\s+(too\s+many|a\s+lot\s+of|lots\s+of|many|an?\s+entire|the\s+whole)\s+(\w+\s+)?(pills?|tablets?|medicine|medication|capsules?)"
                             r"|\b(drank|swallowed|ate)\s+(poison|bleach|pesticide|acid)\b|\bpoisoned\b")),
    ("overdose", re.compile(r"(بہت|بہت\s+ساری|ڈھیر\s+ساری|زیادہ)\s+(\S+\s+)?(گولیاں|گولی|دوا)\s+(\S+\s+)?کھا|زہر\s+(کھا|پی)")),
    ("overdose", re.compile(r"\b(bohat|bahut|bohot|zyada|dher)\s+(saari\s+|sari\s+)?(goliyan|goli|dawai|dawa)\s+(\w+\s+)?kha|\bzeher\s+(kha|pi)|\bzehar\s+(kha|pi)")),
    ("burn", re.compile(r"\b(burn|burnt|burned|scald\w*)\b.{0,40}\b(most\s+of|whole|entire|covering|large\s+area|big\s+area|electric\w*|chemical|acid)\b"
                         r"|\b(boiling|hot)\s+(water|oil|tea|milk)\b.{0,40}\b(burn|burnt|burned|scald\w*)")),
    ("burn", re.compile(r"(ساری|سارا|پوری|پورا)\s+\S+(\s+\S+){0,3}\s+جل\s+گئ")),
    ("burn", re.compile(r"\b(poori|poora|sari|saari|sara|pura)\s+\w+(\s+\w+){0,2}\s+jal\s+(gayi|gaya|gai|gaye)\b")),
    ("eye", re.compile(r"\b(sudden|suddenly)\s+(loss\s+of\s+)?(vision|sight)|\blost\s+(my\s+)?(vision|sight)|\bvision\s+loss|\bblind\s+in\s+(one|my)\s+eye"
                        r"|\bcan'?t\s+see\s+(out\s+of|with)")),
    ("eye", re.compile(r"اچانک\s+(نظر|بینائی)|\bachanak\s+(nazar|nazr)")),
]

# Self-harm is checked first so it wins over physical red flags in the same message.
SELF_HARM_PATTERNS = [
    re.compile(r"\b(want\w*|wanna|wish\w*)\s+(to\s+)?(die|dead)\b|\btake\s+my\s+own\s+life\b"
               r"|\bkill\s+(?:my\s+self|myself)\b|\bend\s+my\s+life\b|\bsuicid\w*\b"),
    re.compile(r"\b(end|ending|ended|ends)\s+it\s+all\b|\bbetter\s+off\s+dead\b"),
    re.compile(r"\b(hurt|hurting|harms?|harming|cut|cutting|injure|injuring)\s+myself\b"
                r"|\bdon'?t\s+want\s+to\s+(live|be\s+alive|exist)|\bno\s+reason\s+to\s+live\b"),
    re.compile(r"\bno\s+point\s+in\s+(living|life)\b|\b(don'?t|do\s+not|not)\s+see\s+(any|a)\s+point\s+in\s+(living|life)\b"),
    re.compile(r"\bsuicid\w*\s+(thoughts?|ideas?|thinking)\b|\bthoughts?\s+of\s+suicid\w*\b"),
    re.compile(r"مرنا\s+چاہ|مرنے\s+کا\s+سوچ|زندہ\s+نہیں\s+رہنا|جینا\s+نہیں\s+چاہ|اپنی\s+جان\s+لے|خود\s+کو\s+(نقصان|مار|زخمی)|خودکشی"),
    re.compile(r"\bmarne\s+(ka|ki)\s+soch\b|\b(jeena|jina|zinda\s+rehna|zinda\s+rehne)\s+(\w+\s+)?nahi\b"
                r"|apni\s+jaan\s+le|khud\s+ko\s+(nuksan|maar|zakhmi)|\bkhud\s*kushi\b|\bkhudkushi\b|\bmar\s+jana\s+chah\b"),
]

# Bare dark skin and bare facial swelling are normal descriptions in a skin app.
# They only become urgent with a dangerous context (peeling, spreading, turning,
# fever or breathing trouble). Negations such as "no fever" are stripped first.
_BLACK_SKIN = re.compile(
    r"\b(skin|jild|jaald)\b\s+(\w+\s+){0,3}\b(black|kaali|kali|siyah)\b"
    r"|\b(black|kaali|kali)\b\s+(\w+\s+){0,3}\b(skin|jild|jaald)\b"
    r"|جلد\s+(\S+\s+){0,2}(کالی|سیاہ)"
)
_BLACK_CONTEXT = re.compile(
    r"\b(peel\w*|chhal\w*|chale|spread\w*|phail\w*|turn\w*|utar\s+rah\w*)\b|اتر|پھیل|کالا\s+ہو|کالی\s+ہو"
)
_FACE_SWELLING = re.compile(
    r"\bface\s+(is\s+|was\s+|looks?\s+|feels?\s+|has\s+been\s+)?(swollen|swelling|swelled|puffed)\b"
    r"|\b(swollen|swelling)\s+face\b"
    r"|چہر\w*\s+(\S+\s+){0,3}(سوجن|سوج|پھول)"
    r"|\bchehr\w*\s+(\w+\s+){0,3}(sooj|soojan|phool|phul|sujan|suj)\b"
)
_FACE_SWELLING_CONTEXT = re.compile(
    r"\b(spread\w*|fever|bukhar|breath\w*|saans|hives|lips?|tongue|zuban|hont|phail\w*)\b"
    r"|پھیل|بخار|سانس|ہونٹ|زبان|چھالے"
)


def _normalise(text: str) -> str:
    """Lower-case, unify apostrophes and Arabic/Urdu letter variants, collapse spaces."""
    t = text.lower().replace("’", "'").replace("ي", "ی").replace("ك", "ک").replace("ە", "ہ")
    return " ".join(t.split())


def _strip_negations(t: str) -> str:
    """Remove harmless wording before matching, so 'no chest pain' stays benign."""
    t = re.sub(r"\b(no|without|not any|without any)\s+(any\s+)?(chest\s+)?"
               r"(pain|pains|pressure|tightness|discomfort|heaviness)\b", " ", t)
    t = re.sub(r"\bpressure\s+marks?\b", " ", t)
    t = re.sub(r"\b(don'?t|do\s+not|doesn'?t|does\s+not|never)\s+want\s+(to\s+)?die\b", " ", t)
    t = re.sub(r"\bno\s+thoughts?\s+of\s+suicid\w*\b", " ", t)
    t = re.sub(r"\b(no|not|never|without)\s+(any\s+)?(thoughts?\s+of\s+)?(commit(ting)?\s+)?suicid\w*\b", " ", t)
    t = re.sub(r"\b(no|not|without|isn'?t|is\s+not|doesn'?t|does\s+not)\s+(any\s+)?"
               r"(peeling|peel|spreading|spread|turning|fever|bukhar|chhal|trouble\s+breathing|breathing\s+trouble)\b", " ", t)
    t = re.sub(r"\b(chhal|bukhar|peel\w*|spread\w*)\s+(nahi|nahin|not)\b", " ", t)
    return t


def emergency_category(text: str) -> str | None:
    """Name the kind of red flag found (chest, breathing, stroke, ...), or None."""
    t = _strip_negations(_normalise(text))
    if any(pattern.search(t) for pattern in SELF_HARM_PATTERNS):
        return "self_harm"
    for keyword in EMERGENCY_KEYWORDS:
        if keyword in t:
            return "phrase"
    for category, pattern in RULES:
        if pattern.search(t):
            return category
    if _BLACK_SKIN.search(t) and _BLACK_CONTEXT.search(t):
        return "severe_drug_reaction"
    if _FACE_SWELLING.search(t) and _FACE_SWELLING_CONTEXT.search(t):
        return "allergy"
    if any(f in t for f in SEVERE_FEVER) and any(r in t for r in RASH_WORDS):
        return "fever_rash"
    return None


def check_emergency(text: str) -> str | None:
    """Return an urgent warning message if a red-flag phrase is found, else None."""
    category = emergency_category(text)
    if not category:
        return None
    if category == "self_harm":
        return self_harm_message(_is_urdu(text))
    return MESSAGE_UR if _is_urdu(text) else MESSAGE_EN
