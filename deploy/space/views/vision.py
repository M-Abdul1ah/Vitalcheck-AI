"""Our Vision page."""
import streamlit as st

from src import ui

lang = ui.current_lang()

TXT = {
    "en": {
        "eyebrow": "Our vision",
        "title": "Your skin. Your language. Clearer next steps.",
        "sub": "Skin concerns can be confusing. We are building practical AI to make general skin-health information easier to understand in Urdu and English — with safety, honesty and people at the centre.",
        "quote": "Good technology does more than give an answer. It helps people understand what to do next — and when to ask a professional.",
        "problem_t": "The problem",
        "problem": "Many people in Pakistan search skin problems online and get confusing or unsafe answers, often only in English. A rash is not always serious, but some skin signs are, and people need to know the difference.",
        "mission_t": "Our mission",
        "mission": "Give simple, safe, general guidance in Urdu and English, using our own trained models, and always send serious or unclear cases to a doctor.",
        "principles_t": "What we stand for",
        "principles": [
            {"icon": "🛡️", "title": "Safety first", "body": "An emergency check runs before anything else, and a second check runs on every answer. No diagnosis, no medicine names, no doses."},
            {"icon": "🗣️", "title": "Urdu and English", "body": "People should be able to describe a problem in the language they think in, including Roman Urdu."},
            {"icon": "🔬", "title": "Honest numbers", "body": "We publish our results and our limits, including where the model is weak. Confidence is calibrated, and low confidence means 'see a doctor'."},
            {"icon": "🎓", "title": "Learning in public", "body": "This is a student project. We build our own models, measure them properly and document what we learn."},
        ],
        "credit_t": "Who is behind it",
        "credit": "The idea, system architecture and workflow were designed by Muhammad Abdullah Nawaz. He brought in teammates to complete it at the University of Lahore.",
        "next_t": "Where we are going",
        "next": [
            {"num": 1, "title": "More conditions", "body": "Train on common skin problems like acne and eczema, not only moles."},
            {"num": 2, "title": "Real-world photos", "body": "Test on ordinary phone photos and different skin tones, and report the gap."},
            {"num": 3, "title": "Clearer explanations", "body": "A language model that explains the result in simple Urdu and English, using only checked knowledge."},
        ],
    },
    "ur": {
        "eyebrow": "ہمارا وژن",
        "title": "آپ کی جلد۔ آپ کی زبان۔ بہتر رہنمائی۔",
        "sub": "جلد کے مسائل کے بارے میں درست معلومات سمجھنا مشکل ہو سکتا ہے۔ ہم ایسی عملی اے آئی بنا رہے ہیں جو جلد کی صحت سے متعلق عمومی معلومات اردو اور انگریزی میں آسان بنائے — حفاظت اور سچائی کے ساتھ۔",
        "quote": "اچھی ٹیکنالوجی صرف جواب نہیں دیتی؛ یہ اگلا قدم سمجھنے اور ضرورت پڑنے پر ماہر سے رجوع کرنے میں مدد دیتی ہے۔",
        "problem_t": "مسئلہ",
        "problem": "پاکستان میں بہت سے لوگ جلد کے مسائل آن لائن تلاش کرتے ہیں اور اکثر صرف انگریزی میں الجھے یا غیر محفوظ جواب ملتے ہیں۔ ہر خارش سنگین نہیں ہوتی، مگر کچھ علامات سنگین ہوتی ہیں، اور فرق جاننا ضروری ہے۔",
        "mission_t": "ہمارا مقصد",
        "mission": "اپنے تربیت یافتہ ماڈلز کے ذریعے اردو اور انگریزی میں سادہ، محفوظ اور عمومی رہنمائی دینا، اور سنگین یا غیر واضح کیسز کو ہمیشہ ڈاکٹر کے پاس بھیجنا۔",
        "principles_t": "ہمارے اصول",
        "principles": [
            {"icon": "🛡️", "title": "پہلے حفاظت", "body": "سب سے پہلے ہنگامی جانچ ہوتی ہے اور ہر جواب پر دوسری جانچ۔ نہ تشخیص، نہ دوا کا نام، نہ خوراک۔"},
            {"icon": "🗣️", "title": "اردو اور انگریزی", "body": "لوگ اپنی زبان میں مسئلہ بیان کر سکیں، رومن اردو سمیت۔"},
            {"icon": "🔬", "title": "سچے اعداد", "body": "ہم اپنے نتائج اور حدود دونوں دکھاتے ہیں۔ اعتماد کی شرح کیلیبریٹڈ ہے، اور کم اعتماد کا مطلب ہے 'ڈاکٹر سے ملیں'۔"},
            {"icon": "🎓", "title": "کھلے عام سیکھنا", "body": "یہ طلبہ کا پروجیکٹ ہے۔ ہم اپنے ماڈل بناتے ہیں، انہیں ٹھیک سے ناپتے ہیں اور جو سیکھتے ہیں لکھتے ہیں۔"},
        ],
        "credit_t": "اس کے پیچھے کون ہے",
        "credit": "آئیڈیا، سسٹم آرکیٹیکچر اور ورک فلو محمد عبداللہ نواز نے ڈیزائن کیا۔ انہوں نے اسے مکمل کرنے کے لیے ساتھیوں کو شامل کیا، یونیورسٹی آف لاہور۔",
        "next_t": "آگے کا سفر",
        "next": [
            {"num": 1, "title": "مزید بیماریاں", "body": "صرف تل نہیں، کیل مہاسوں اور ایگزیما جیسے عام مسائل پر بھی تربیت۔"},
            {"num": 2, "title": "حقیقی تصاویر", "body": "عام موبائل تصاویر اور مختلف رنگتوں پر جانچ، اور فرق کی رپورٹ۔"},
            {"num": 3, "title": "واضح وضاحت", "body": "ایک لینگویج ماڈل جو صرف جانچے ہوئے علم سے نتیجہ سادہ اردو اور انگریزی میں سمجھائے۔"},
        ],
    },
}
t = TXT[lang]
direction = "rtl" if lang == "ur" else "ltr"

st.markdown("""
<style>
.vc-vision-title { max-width:20ch; font-size:clamp(2rem,3.6vw,2.8rem); }
.vc-vision-sub { max-width:62ch; }
.vc-vision-quote { display:flex; align-items:center; gap:.9rem; margin:1.4rem 0; }
.vc-vision-spark { color:var(--teal); font-size:1.2rem; }
.vc-vision-credit { margin:1rem 0 1.8rem; }
.vc-vision-step h4 { font-family:var(--display); font-size:1.12rem; font-weight:600;
  color:var(--pine); margin:.5rem 0 .3rem; }
.vc-vision-step p { font-size:.92rem; line-height:1.65; color:var(--ink); margin:0; }
[dir="rtl"].vc-vision-hero,[dir="rtl"].vc-vision-quote,[dir="rtl"].vc-vision-credit { direction:rtl; text-align:right; }
[dir="rtl"].vc-vision-quote { flex-direction:row-reverse; }
@media(max-width:700px) { .vc-vision-title { max-width:none; } }
</style>
""", unsafe_allow_html=True)

st.markdown(
    f'<section class="vc-vision-hero" dir="{direction}">'
    f'<div class="vc-vision-kicker">{ui.esc(t["eyebrow"])}</div>'
    f'<h1 class="vc-vision-title">{ui.esc(t["title"])}</h1>'
    f'<p class="vc-vision-sub">{ui.esc(t["sub"])}</p></section>',
    unsafe_allow_html=True,
)
st.markdown(
    f'<div class="vc-vision-quote" dir="{direction}"><span class="vc-vision-spark">✦</span>'
    f'<span>{ui.esc(t["quote"])}</span></div>',
    unsafe_allow_html=True,
)
ui.grid([{"icon": "❗", "title": t["problem_t"], "body": t["problem"]},
         {"icon": "🎯", "title": t["mission_t"], "body": t["mission"]}])
ui.section(t["principles_t"])
ui.grid(t["principles"])
ui.section(t["credit_t"])
st.markdown(
    f'<div class="vc-vision-credit" dir="{direction}">{ui.esc(t["credit"])}</div>',
    unsafe_allow_html=True,
)
ui.section(t["next_t"])
roadmap = "".join(
    f'<article class="vc-vision-step" dir="{direction}">'
    f'<span class="vc-vision-number">{ui.esc(item["num"])}</span>'
    f'<h4>{ui.esc(item["title"])}</h4><p>{ui.esc(item["body"])}</p></article>'
    for item in t["next"]
)
st.markdown(f'<div class="vc-vision-roadmap">{roadmap}</div>', unsafe_allow_html=True)
