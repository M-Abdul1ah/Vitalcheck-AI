"""
Input guard: catches messages that are too vague to search (for example "I need help").
Such a message gets a friendly "tell me more" reply instead of knowledge-base matches.
"""
import re

VAGUE_PHRASES = {
    "help", "help me", "i need help", "need help", "please help", "help please",
    "hi", "hello", "hey", "salam", "assalam o alaikum", "assalamualaikum",
    "problem", "i have a problem", "i have a skin problem", "skin problem",
    "madad", "madad karo", "madad chahiye", "mujhe madad chahiye", "meri madad karo", "mujhe help chahiye",
    "help chahiye", "mujhe masla hai", "mera masla hai",
    "مدد", "مدد کریں", "مجھے مدد چاہیے", "میری مدد کریں", "مجھے مسئلہ ہے", "ہیلو", "سلام",
}

# A single word is only searched if it names a skin concern.
SKIN_WORDS = {
    "rash", "itch", "itching", "itchy", "acne", "pimple", "pimples", "eczema", "psoriasis",
    "ringworm", "scabies", "hives", "dandruff", "blister", "blisters", "mole", "wart", "warts",
    "burn", "burns", "dryness", "redness", "swelling",
    "khujli", "daad", "dane", "jild", "chaale",
    "خارش", "کھجلی", "دانے", "داد", "ایگزیما", "چھالے", "جلد", "سرخی", "الرجی",
}

# Words and phrases that carry a real skin, hair or nail signal. Ambiguous
# words such as "boil", "patch", "spot" and "hair" are only matched in a
# skin context so that "boil rice" or "software patch" are not treated as
# dermatology questions.
SKIN_SIGNAL_RE = re.compile(
    r"\b(?:"
    r"skin|skin\s+condition|skin\s+problem|rash|rashes|itch|itches|itchy|itching|"
    r"hives|urticaria|eczema|psoriasis|acne|pimple|pimples|blackhead|blackheads|"
    r"whitehead|whiteheads|mole|moles|melanoma|lesion|lesions|dandruff|scalp|"
    r"blister|blisters|ulcer|ulcers|wart|warts|ringworm|scabies|fungal|fungus|"
    r"scaly|scaling|flaky|flakes|folliculitis|vitiligo|melasma|sunburn|pigment|"
    r"pigmentation|birthmark|freckle|freckles|abscess|cyst|scar|scars|wrinkle|"
    r"wrinkles|dermatitis|dermatology|dermatologist|shingles|chickenpox|pus|"
    r"crusty|crusting|redness|pores|sweat|sweating|hair\s+loss|hair\s+fall|"
    r"hair\s+falling|my\s+hair|hair\s+on|scalp\s+hair|body\s+hair|facial\s+hair|"
    r"bald|alopecia|nail\s+fungus|nail\s+infection|my\s+nail|nails\s+are|"
    r"nail\s+problem|nail\s+discoloration|skin\s+tag|skin\s+tags|cold\s+sore|"
    r"cold\s+sores|impetigo|cellulitis|keratosis|lice|boils|boil\s+on|"
    r"boil\s+under|painful\s+boil|red\s+patch|red\s+patches|dry\s+patch|"
    r"dry\s+patches|dark\s+patch|dark\s+patches|white\s+patch|white\s+patches|"
    r"brown\s+spot|brown\s+spots|dark\s+spot|dark\s+spots|red\s+spot|red\s+spots|"
    r"white\s+spot|white\s+spots|red\s+bump|red\s+bumps|itchy\s+bump|"
    r"itchy\s+bumps|skin\s+bump|skin\s+bumps|swollen\s+skin|skin\s+swelling|"
    r"swelling\s+on\s+my\s+skin|nevus|basal\s+cell|carcinoma|dermatofibroma|"
    r"vascular\s+lesion"
    r")\b",
    re.IGNORECASE,
)

ROMAN_SKIN_SIGNAL_RE = re.compile(
    r"\b(?:khujli|kharish|jild|jald|daad|dane|dana|chaale|chhale|phora|phunsi|"
    r"baal|nakhun|sujan|soojan|laal|safed|daag|dag|khushki)\b",
    re.IGNORECASE,
)

URDU_SKIN_SIGNALS = (
    "جلد", "خارش", "کھجلی", "داد", "دانے", "دانہ", "چھالے", "چھالا",
    "پھوڑا", "پھنسی", "بال", "ناخن", "سوجن", "سرخی", "داغ", "دھبے",
    "خشکی", "ایگزیما", "سورائسس", "کیل", "مہاسے",
)

# Clear non-medical or non-dermatology requests.  These are deliberately
# explicit phrases, not a bag of generic words, to avoid blocking a skin
# question that happens to contain "red" or "dry".
OFF_TOPIC_RE = re.compile(
    r"|".join(
        [
            r"\b\d+\s*(?:\+|-|\*|/|x|times|multiplied\s+by|divided\s+by|plus|minus)\s*\d+\b",
            r"\b(?:multiply|divide|add|subtract|calculate|solve|compute)\b",
            r"\b(?:equation|derivative|integral|algebra|geometry|arithmetic)\b",
            r"\b(?:write|debug|fix|explain)\b[^.?!]{0,40}\b(?:code|script|program|function|python|java|javascript|sql|html|css)\b",
            r"\b(?:python|javascript|typescript|java|c\+\+|sql|html|css|react|django|flask|api|database|software|computer|laptop)\b",
            r"\b(?:capital|president|prime\s+minister)\s+of\b",
            r"\b(?:weather|news|stock\s+price|bitcoin|who\s+won|world\s+cup|match\s+score|election)\b",
            r"\b(?:translate|translation|meaning\s+of|definition\s+of)\b",
            r"\b(?:recipe|cook|bake|how\s+to\s+make)\b",
            r"\b(?:joke|poem|story|essay|song|movie|game|homework|assignment)\b",
            r"\b(?:headache|migraine|toothache|ear\s+pain|sore\s+throat|cough|"
            r"diarrhea|vomiting|stomach\s+ache|back\s+pain|knee\s+pain|joint\s+pain|"
            r"blood\s+pressure|diabetes|cholesterol)\b",
            r"\b(?:knee|ankle|back|stomach|head|tooth|ear|throat)\b[^.?!]{0,30}"
            r"\b(?:hurt|hurts|pain|ache|aches|problem|swelling|swollen)\b",
            r"\b(?:what\s+is|what's|calculate|solve)\s+\d",
        ]
    ),
    re.IGNORECASE,
)



def normalize(text: str) -> str:
    t = re.sub(r"[^\w\s]", " ", text.lower())
    return " ".join(t.split())


def is_too_vague(text: str) -> bool:
    t = normalize(text)
    if not t or t in VAGUE_PHRASES:
        return True
    words = t.split()
    return len(words) == 1 and words[0] not in SKIN_WORDS


def has_skin_signal(text: str) -> bool:
    """True when the text contains a clear skin, hair or nail signal."""
    if not text:
        return False
    if any(term in text for term in URDU_SKIN_SIGNALS):
        return True
    return bool(SKIN_SIGNAL_RE.search(text) or ROMAN_SKIN_SIGNAL_RE.search(text))


def is_probably_off_topic(text: str) -> bool:
    """True for a clear non-skin request such as maths, code, weather or news."""
    if not text or not text.strip() or has_skin_signal(text):
        return False
    q = " ".join(text.lower().replace("×", "*").replace("÷", "/").split())
    return bool(OFF_TOPIC_RE.search(q))
