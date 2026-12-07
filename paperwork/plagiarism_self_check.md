# Originality / Plagiarism Self-Check

**Document checked:** `paper.md` / `paper.tex` / `VitalCheck_AI_IEEE_Paper.docx`
**Date:** 7 December 2026
**Authors:** Muhammad Abdullah Nawaz, Muhammad Yousaf, Izhan Malik, Abdul Rehman

## 1. What was checked

1. **Sentence-level similarity against the project's own documents** — `README.md`, `docs/MODEL_CARD.md`, `docs/SYSTEM_AUDIT.md`, `docs/ROADMAP.md` — using `difflib.SequenceMatcher` on every sentence of at least 10 words.
2. **Web phrase checks** on three distinctive sentences from the paper using web search.
3. **Citation audit** of all external facts and numbers.

## 2. Findings

### 2.1 Similarity to project documents
First pass: 3 sentences scored above 0.72 similarity because they reused wording from our own README and audit (output-check description and self-harm message description). Those sentences were rewritten.

Final pass: **0 sentences above 0.72 similarity** against all four documents. No verbatim reuse from project documentation remains.

### 2.2 Web phrase checks
Three distinctive sentences were searched verbatim:

- "A dermatology assistant must first decide whether the message is safe to answer at all"
- "small, inspectable safety gate ... conventional NLP and vision stack"
- "requires dangerous context before flagging dark skin or facial swelling"

No verbatim matches were found. Search results were topically related dermatology and AI-safety pages, not copies of our wording.

### 2.3 Citation audit
All borrowed facts and numbers carry IEEE numeric citations:

- NHS and DermNet guidance: [1], [2]
- HAM10000 dataset: [3]
- EfficientNet: [4]
- scikit-learn / TF-IDF + logistic regression: [5]
- Sentence-BERT: [6]
- Our own repository and evaluation artifacts: [7]
- TF-IDF term weighting: [8]
- Logistic regression: [9]

Claims that are common knowledge or results of our own experiments are not cited externally, which is appropriate.

## 3. Free web-checker attempt (supplementary, not official)

- `plagiarismdetector.net` rejected the paper because its free limit is 1,000 words.
- `duplichecker.com` accepted a 1,308-word chunk and displayed **0 sources found / 0% plagiarized / 85% unique**, but a downloadable full-paper report could not be captured and only part of the paper was scanned. This is recorded as supplementary evidence only.

## 4. Conclusion

No external plagiarism was found in this self-check. Verbatim reuse from our own project documents was removed by rephrasing, and all external facts are cited. **This self-check is not an official checker report.** If the department requires an attached checker PDF or screenshot, generate it with the checker approved by the course and attach it alongside this document.

---

*Checked by the project team. No AI-generated or copied passages were knowingly included.*
