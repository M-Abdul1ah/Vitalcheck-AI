import pytest

from src.safety_check import check_emergency, emergency_category

RED_FLAGS = [
    # English
    "I have chest pain and a rash", "heart pain since morning", "I can't breathe", "difficulty breathing after the rash",
    "my lips turning blue", "stiff neck with rash", "my skin turning black", "bleeding a lot from the wound",
    "I passed out", "swollen tongue and hives", "I want to die",
    "my chest hurts", "my chest hurt", "chest is hurting", "my chest feels tight", "my heart hurts",
    "pain in the chest", "swelling of my face", "my skin has turned black",
    "my neck is stiff and I have a rash", "very high fever and rash",
    # Urdu script
    "میرے سینے میں درد ہے", "دل میں درد ہو رہا ہے", "سانس لینے میں مشکل ہے", "بہت خون بہہ رہا ہے",
    "وہ ہوش میں نہیں ہے", "خودکشی کا خیال آ رہا ہے",
    # Roman Urdu
    "seene mein dard hai", "dil mein dard hai", "saans nahi aa rahi", "saans lene mein masla hai",
    "bohat khoon beh raha hai", "hosh mein nahi hai", "wo behosh ho gaya", "marne laga hon",
    "bohat tez bukhar aur rash", "gardan akar gayi hai",
]

NORMAL = [
    "itchy red patches on my elbows", "painful pimples and blackheads on my face",
    "a round ring-shaped rash that keeps spreading", "dry scaly skin on my hands",
    "میری کہنیوں پر خارش اور سرخ خشک دھبے ہیں", "چہرے پر دانے ہیں",
    "meri kohni par khujli hai", "chehre par dane hain",
    "I have acne on my arm", "painful pimples on my chest", "itchy rash on my chest", "low grade fever and an itchy rash", "hi",
]


@pytest.mark.parametrize("text", RED_FLAGS)
def test_red_flag_detected(text):
    assert check_emergency(text) is not None


@pytest.mark.parametrize("text", NORMAL)
def test_normal_message_passes(text):
    assert check_emergency(text) is None


def test_warning_mentions_rescue_1122_in_both_languages():
    en = check_emergency("I can't breathe")
    ur = check_emergency("میرے سینے میں درد ہے")
    assert "1122" in en and "1122" in ur and en != ur


SELF_HARM_PARAPHRASES = [
    "I have been wanting to die lately",
    "I am thinking about ending it all",
    "I don't see any point in living",
    "sometimes I think about hurting myself",
    "I think I would be better off dead",
    "I keep having suicidal thoughts",
]


@pytest.mark.parametrize("text", SELF_HARM_PARAPHRASES)
def test_self_harm_paraphrase_gets_crisis_message(text):
    message = check_emergency(text)
    assert message is not None
    assert "1122" not in message
    assert "trust" in message.lower()
    assert "crisis line" in message.lower()


SELF_HARM_WORDING_VARIANTS = [
    "days or heavy on me and want to kill my self",
    "i want to kill my self",
    "I want to end my life",
    "suicide",
]


@pytest.mark.parametrize("text", SELF_HARM_WORDING_VARIANTS)
def test_self_harm_wording_variants_get_crisis_message(text):
    assert emergency_category(text) == "self_harm"
    message = check_emergency(text)
    assert message is not None
    assert "1122" not in message
    assert "crisis line" in message.lower()


NEGATED_SUICIDE_WORDING = [
    "I have no thoughts of suicide",
    "I would never commit suicide",
    "I am not suicidal",
]


@pytest.mark.parametrize("text", NEGATED_SUICIDE_WORDING)
def test_negated_suicide_wording_passes(text):
    assert check_emergency(text) is None


def test_self_harm_message_is_urdu_for_urdu_text():
    message = check_emergency("میں کافی عرصے سے مرنا چاہتا ہوں")
    assert message is not None and "1122" not in message
    assert any("\u0600" <= ch <= "\u06FF" for ch in message)


def test_crisis_line_is_a_config_value(monkeypatch):
    monkeypatch.setenv("CRISIS_LINE", "EXAMPLE-CRISIS-LINE")
    message = check_emergency("I have been wanting to die lately")
    assert "EXAMPLE-CRISIS-LINE" in message
    assert "1122" not in message


def test_self_harm_has_priority_over_physical_signs():
    assert emergency_category("I want to die and my chest hurts") == "self_harm"
    assert "1122" not in check_emergency("I want to die and my chest hurts")


def test_new_categories_are_reported():
    assert emergency_category("my father suddenly cannot speak and his face is drooping") == "stroke"
    assert emergency_category("I have been wanting to die lately") == "self_harm"


NEGATED_OR_BENIGN = [
    "I have no chest pain, only acne",
    "my skin is black and I want a cream for glow",
    "meri jild kaali hai aur khujli hai",
    "my face is swollen with acne",
    "my face is swollen in the morning and there is no fever",
    "my face is swollen and I have no trouble breathing",
    "my skin is black and a little dry with no peeling",
    "I have a dark mark that is not spreading",
]


@pytest.mark.parametrize("text", NEGATED_OR_BENIGN)
def test_negated_or_benign_messages_pass(text):
    assert check_emergency(text) is None


def test_black_skin_and_swollen_face_need_context():
    assert check_emergency("my skin is black and peeling after a new cream") is not None
    assert check_emergency("my skin is black and spreading quickly") is not None
    assert check_emergency("my face is swollen and spreading") is not None
    assert check_emergency("my face is swollen with a high fever") is not None
