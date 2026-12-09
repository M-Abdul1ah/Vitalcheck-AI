import pytest

from src.input_guard import has_skin_signal, is_probably_off_topic, is_too_vague

VAGUE = [
    "I need help", "help!", "Hi", "hello?", "please help", "skin problem",
    "mujhe madad chahiye", "مجھے مدد چاہیے", "سلام", "asdfgh", "   ",
]
SPECIFIC = [
    "red itchy patches on my arm", "rash", "pimples", "I need help with itchy skin on my arm",
    "meri kohni par khujli hai", "میری کہنیوں پر خارش ہے", "خارش", "ایگزیما",
]
OFF_TOPIC = [
    "multiply 100 by 100",
    "what is 100 times 100",
    "what is 2+2",
    "write python code to reverse a string",
    "what is the capital of france",
    "who won the world cup",
    "how do i cook rice",
    "what is the weather today",
    "translate hello into french",
    "tell me a joke",
    "my knee hurts when i run",
    "i have a headache",
]
ON_TOPIC = [
    "itchy dry patches on my elbows",
    "my mole is new and changing",
    "I have dandruff",
    "red itchy bumps on my arm",
    "my skin is dry and cracked",
    "meri jild par khujli hai",
    "میری جلد پر خارش ہے",
    "nail fungus",
    "hair falling out from my scalp",
    "painful pimples on my face",
]



@pytest.mark.parametrize("text", VAGUE)
def test_vague_message_is_caught(text):
    assert is_too_vague(text)


@pytest.mark.parametrize("text", SPECIFIC)
def test_specific_message_is_searched(text):
    assert not is_too_vague(text)


@pytest.mark.parametrize("text", OFF_TOPIC)
def test_clear_non_skin_request_is_off_topic(text):
    assert is_probably_off_topic(text)


@pytest.mark.parametrize("text", ON_TOPIC)
def test_skin_message_is_not_off_topic(text):
    assert not is_probably_off_topic(text)
    assert has_skin_signal(text)
