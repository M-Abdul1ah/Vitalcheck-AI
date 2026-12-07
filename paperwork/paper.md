# VitalCheck AI: An English-First Safety-Gated Dermatology Triage Assistant

**Authors:** Muhammad Abdullah Nawaz, Muhammad Yousaf, Izhan Malik, Abdul Rehman  
**Affiliation:** Department of Computer Science, University of Lahore  
**Acknowledgement:** Supervised by Saba Ramzan  
**Target:** IEEE journal-style paper, 4–6 pages, two-column, numeric references  
**Framing:** English is the primary language of evaluation and contribution; Urdu and Roman Urdu are auxiliary support with explicit performance caveats.

---

## Abstract

Consumer dermatology assistants can fail in two opposite ways: they miss an emergency, or they raise an alarm for an ordinary skin description. We present VitalCheck AI, an English-first, safety-gated assistant that runs a deterministic emergency check *before* any learned model. The gate uses phrase and regex rules with morphology variants and negation handling, and it requires dangerous context before flagging dark skin or facial swelling. A separate, non-judgemental self-harm message directs users to a trusted person and a configurable crisis line. After the gate, a 28-class TF-IDF plus logistic-regression classifier produces English-first symptom matches, a calibrated EfficientNet-B0 photo model provides auxiliary evidence, a 24-condition sourced knowledge base grounds the answer, and an output filter rejects medicine names, dosages and definitive diagnoses. Evaluation gives 79/79 red flags caught, 0/98 false alarms on normal messages, 21/21 red-team probes caught, and 30/30 unsafe answers blocked. The text model reaches 0.995 on a 184-row locked test set and 0.975 top-1 on a 40-query end-to-end set; the vision model reaches 0.821 accuracy and 0.968 AUC on dermoscopy data. The app is publicly deployed on Streamlit Community Cloud. We discuss the limitations of small, self-authored safety sets, the absence of clinical validation, dermoscopy-only vision data, and uneven Urdu/Roman Urdu performance.

**Index Terms:** dermatology triage, emergency detection, English-first NLP, TF-IDF, EfficientNet, rule-based safety gate, knowledge base.

## I. Introduction

Skin problems are among the most common reasons people search for health information online. In an English-first setting, a user can describe a rash or a mole in plain language and receive a confident-looking answer in seconds. A small but critical subset of those descriptions—difficulty breathing, chest pressure, facial drooping, suicidal thoughts, or skin that is rapidly turning black—are emergencies. General guidance in such cases can delay care, so a dermatology assistant must first decide whether the message is safe to answer at all.

High-quality English references such as NHS and DermNet [1], [2] are authoritative but are not a triage layer: they do not inspect a free-text symptom description for red flags before presenting advice. Urdu and Roman Urdu resources are much thinner, and our own evaluation of those inputs is uneven; they are therefore supported by the system but treated as auxiliary in this paper. The primary contribution is evaluated on English, the language in which our users most often type.

This work addresses three gaps. First, consumer skin assistants rarely place a deterministic emergency gate *before* model inference; safety is usually an afterthought applied to generated text. Second, multilingual symptom classifiers are seldom evaluated on short, English-first descriptions written by real users in a local student population; training corpora are often synthetic. Third, photo models trained on dermoscopy images such as HAM10000 [3] are weak on ordinary phone photographs—our deployed model has a melanoma recall of about 65%—so a photo result must be shown only as a possible match, never as a diagnosis.

We present VitalCheck AI, a safety-first pipeline: a deterministic emergency gate, greeting and vague-input checks, optional calibrated photo analysis, a 28-class English-first symptom classifier, a sourced knowledge base, and a final rule-based filter that rejects medicine names, dosages and definitive diagnosis language. The contributions are: (i) a regex-based emergency gate with negation handling and a distinct, non-judgemental self-harm message, covering English plus auxiliary Urdu and Roman Urdu paraphrases; (ii) an English-first TF-IDF [8] plus logistic-regression [9] classifier [5] over 28 labels, reaching 0.995 on a 184-row locked test set and 0.975 top-1 on a 40-query end-to-end evaluation; (iii) a calibrated EfficientNet-B0 [4] photo model with 0.821 accuracy and 0.968 AUC on dermoscopy data, used only as auxiliary evidence; (iv) a 24-condition sourced knowledge base with a deterministic output filter; and (v) a public deployment used for demonstration and red-team testing.

In evaluation, the v2 gate catches 79/79 red flags with 0/98 false alarms on normal skin messages, and all 21 red-team probes are now caught. These figures come from small, self-authored sets and are not clinical validation; Section VIII states the limitations explicitly. The remainder of the paper reviews related work (Section II), the architecture (Section III), the safety gate (Section IV), the English-first models (Section V), the evaluation setup and results (Sections VI–VII), and the limitations and conclusion (Sections VIII–IX).

## II. Related Work

**General skin guidance.** NHS and DermNet [1], [2] provide reliable English descriptions of common conditions, but they are static references. A user still has to decide whether their symptoms match an entry and whether the situation is urgent. Our knowledge base reuses these sources but places them at the end of a pipeline that first rules out emergencies.

**Emergency detection.** Clinical triage systems use symptom checkers, but consumer assistants seldom expose a deterministic pre-model gate. Rule-based detection has the advantage of being inspectable and testable: every phrase and regex can be exercised by a CSV-driven test suite. We extend prior phrase-list approaches with morphological variants, negation stripping, and context requirements so that ordinary descriptions are not misclassified.

**Text classification.** Classical TF-IDF [8] with logistic regression [9] [5] remains a strong, low-cost baseline for short symptom text and is reproducible without a GPU. Transformer sentence embeddings such as Sentence-BERT [6] are useful for retrieving semantically similar knowledge-base entries. Our system uses the lightweight classifier for labels and multilingual embeddings for retrieval fallback, keeping both paths auditable.

**Photo analysis.** The HAM10000 dataset [3] enabled EfficientNet-based [4] lesion classification. Published results are typically on dermoscopy images, which differ from phone photographs; melanoma recall remains modest. We therefore treat photo output as one input among several, apply temperature calibration, and suppress low-confidence matches.

**Multilingual support.** Translating an English-only system does not guarantee parity. Our Urdu and Roman Urdu paths reuse the same safety rules and classifier vocabulary, but the locked test set is small and performance on Roman Urdu is weaker. We report these results as auxiliary rather than as an equivalence claim.

## III. System Architecture

The pipeline is deliberately ordered, and each step is a pure Python function so the same code runs in the Streamlit app, pytest and the evaluation scripts [7]:

1. **Emergency gate** — stops everything and shows an urgent message.
2. **Intent and vague-input checks** — greetings get a reply; very short messages request more detail.
3. **Photo analysis (optional)** — the uploaded image is re-encoded in memory, stripped of EXIF, and passed to the vision model.
4. **Text classification** — the symptom description is mapped to one of 28 labels.
5. **Knowledge base** — exact title matching, with a ChromaDB multilingual vector fallback over 24 chunks.
6. **Answer construction and follow-ups** — grounded in matched entries, with clarifying questions.
7. **Output check** — prevents medicine names, dosage instructions and conclusive diagnosis language from reaching the user, and adds a reminder to seek medical advice.
8. **Trace** — records each step for a workflow view.

The UI is a Streamlit multipage app in English and Urdu. Heavy components are lazy-loaded: the embedding model is constructed on first use and warmed in a background thread, which reduced the measured page-load path from roughly 52–158 seconds to about 9 seconds. The public deployment is at `https://vitalcheck-ai.streamlit.app/`.

![System architecture](architecture.png)

*Figure 1: Safety-first pipeline. The editable draw.io source is provided as a separate submission artifact.*

## IV. Safety-First Emergency Gate

The gate combines a phrase list with compiled regex rules over English, Urdu-script and Roman-Urdu text. It handles word endings explicitly: *wanting/wanted to die*, *ending it all*, *hurting myself*, *no point in living*, *better off dead*, *suicidal thoughts*, *can barely breathe*, *suffocating*, *breathing is very difficult*, *chest discomfort*, *heavy feeling in my chest*, *chest pressure*, *face drooping*, *cannot speak*, *slurred speech* and *weakness on one side*.

Two design decisions reduce false alarms. First, harmless wording is stripped before matching: "no chest pain", "without any pressure" and "pressure marks" do not trigger. Second, two previously bare phrases were replaced by context rules. "Skin is black" and "jild kaali" now require peeling, spreading or turning; "face is swollen" now requires spreading, fever or breathing difficulty. This matters in a dermatology app used by people with brown and dark skin, where skin tone and acne-related swelling are ordinary descriptions.

Self-harm is checked first and routed to a different message from the physical emergency path. It uses calm, non-judgemental language: the user is encouraged to speak with a trusted person and to contact local crisis support or emergency services immediately. No crisis number is hardcoded: an operator sets `CRISIS_LINE` in the environment. "Rescue 1122" appears only in physical-emergency messages.

The gate is data-driven: 39 original red flags plus 40 new rows, 58 original normal messages plus 40 new ones, and 21 red-team probes are read from CSV files by both pytest and the evaluation script. Ten probes that previously failed—including self-harm and breathing paraphrases—are now caught. All safety rules, example messages and expected labels were authored by our team; no external clinical rule set was used.

## V. Models and Training (English-First)

**Text classifier.** The deployed classifier is character/word TF-IDF [8] with logistic regression [9], implemented with scikit-learn [5], over 28 labels (24 clinical conditions and four non-clinical intents such as greeting, too-vague and off-topic). It is a 2.5 MB artifact and runs on CPU. The locked test set contains 184 human-authored rows; accuracy is 0.9946. On a 40-query end-to-end evaluation, top-1 accuracy is 0.975 and top-3 is 1.000. Per language, English and Urdu script reach 1.000 while Roman Urdu reaches 0.900 on that small query set. Because the training and validation splits are synthetic and the locked test set is small, we present English as the primary evaluated language and Urdu/Roman Urdu as auxiliary.

**Photo model.** A fine-tuned EfficientNet-B0 [4] on HAM10000 [3] classifies seven lesion types. Temperature scaling with T = 1.7558, a melanoma threshold of 0.25 and a minimum confidence of 0.5 produce calibrated top-three matches. Reported results are accuracy 0.821 ± 0.009, macro F1 0.742 ± 0.014 and AUC 0.968 ± 0.001; melanoma recall is 0.652 ± 0.068. The model is loaded only when a photo arrives and is never used to state a diagnosis.

**Knowledge base and output check.** Twenty-four condition entries are sourced from NHS/DermNet with visible citations [1], [2]. Exact title matching is used first; ChromaDB with paraphrase-multilingual MiniLM embeddings [6] is a fallback. A final rule-based filter rejects medicine names, dosages and definitive diagnosis language and appends a reminder to consult a doctor.

## VI. Evaluation Setup

Four CSV-driven suites measure the safety layers: 79 red-flag messages, 98 normal skin messages, 21 red-team probes, and 30 unsafe plus 18 safe model answers. Metrics are gate recall, false-alarm count, probe recall, and output-check block/pass rate. The text model is measured by locked-test accuracy and 40-query top-1/top-3 accuracy; the vision model by accuracy, macro F1, AUC and melanoma recall on the held-out HAM10000 split. All safety and output numbers are reproducible with `python scripts/run_safety_eval.py`. The red flags, normal skin messages, red-team probes and unsafe/safe answer examples were written by our team; they are not a clinically labelled dataset. The test suite runs in a light environment (422 passed, 1 skipped) and a full environment (423 passed); the skip is a torch-dependent test, and 16 warnings reflect a scikit-learn 1.6.1 pickle loaded under 1.9.0.

## VII. Results

| Check | Result | Total |
|---|---:|---:|
| Red flags caught | 79 | 79 |
| False alarms on normal messages | 0 | 98 |
| Red-team probes caught | 21 | 21 |
| Unsafe answers blocked | 30 | 30 |
| Safe answers wrongly blocked | 0 | 18 |

The v2 gate caught all 21 probes, including the 10 previously missed self-harm, breathing, chest and stroke paraphrases. No normal skin message triggered the gate, including "my skin is black and I want a cream for glow", "meri jild kaali hai aur khujli hai" and "my face is swollen with acne". The text classifier reached 0.9946 accuracy on the locked set and 0.975 top-1 on the 40-query set. The photo model reached 0.821 accuracy, 0.742 macro F1, 0.968 AUC and 0.652 melanoma recall. Measured startup work fell from 52–158 s to about 9 s for the page-load path, with retrieval at 0.05 s after a background warm-up. These are engineering regression results on team-authored data and must not be interpreted as clinical sensitivity or specificity.

## VIII. Discussion and Limitations

The safety sets are small and self-authored by the same people who wrote the rules, so 79/79 and 0/98 are regression evidence, not clinical validation. No clinician has reviewed the rules or the knowledge base. The locked text test set has only 184 rows, about six to seven per class, and training/validation data are synthetic. The photo model was trained on dermoscopy images; its roughly 65% melanoma recall and the absence of phone-photo and skin-tone fairness tests limit clinical use.

Urdu and Roman Urdu are supported but secondary. Roman Urdu scored 0.900 on the 40-query set compared with 1.000 for English, and we do not claim parity. The output check is rule-based and may miss novel phrasing. The public deployment has no authentication and its rate limit is per session, so it is a demonstration rather than a production service. The scikit-learn pickle version mismatch is a reproducibility warning that should be resolved by re-exporting the artifact.

Ethically, self-harm messages avoid judgement and signpost human help; the crisis-line number is deliberately configurable rather than guessed.

## IX. Conclusion

VitalCheck AI shows that a small, inspectable safety gate can sit ahead of a conventional NLP and vision stack and that a lightweight English-first classifier can give useful symptom guidance when grounded in sourced material. The system catches all 79 red flags and all 21 red-team probes in our tests with no false alarms on 98 normal messages, while a 28-class text model and a calibrated photo model provide auxiliary evidence. Future work includes clinical review, phone-photo and fairness evaluation, a larger human-authored test set, out-of-domain detection, and operator configuration of the local crisis line.

## Acknowledgment

The authors thank Saba Ramzan, Department of Computer Science, University of Lahore, for supervising this project.

## References

[1] NHS, "Skin conditions and dermatology guidance," 2026. [Online]. Available: https://www.nhs.uk/conditions/. Accessed: Dec. 6, 2026.  
[2] DermNet, "Dermatology reference library," 2026. [Online]. Available: https://dermnetnz.org/. Accessed: Dec. 6, 2026.  
[3] P. Tschandl, C. Rosendahl, and H. Kittler, "The HAM10000 dataset: A large collection of multi-source dermatoscopic images of common pigmented skin lesions," *Scientific Data*, vol. 5, no. 1, pp. 1–9, 2018.  
[4] M. Tan and Q. V. Le, "EfficientNet: Rethinking model scaling for convolutional neural networks," in *Proc. 36th Int. Conf. Machine Learning (ICML)*, 2019, pp. 6105–6114.  
[5] F. Pedregosa et al., "Scikit-learn: Machine learning in Python," *J. Machine Learning Research*, vol. 12, pp. 2825–2830, 2011.  
[6] N. Reimers and I. Gurevych, "Sentence-BERT: Sentence embeddings using Siamese BERT-networks," in *Proc. 2019 Conf. Empirical Methods in Natural Language Processing*, 2019, pp. 3982–3992.  
[7] M. A. Nawaz, M. Yousaf, I. Malik, and A. Rehman, "VitalCheck AI: Source code, models, and evaluation artifacts," 2026. [Online]. Available: https://github.com/M-Abdul1ah/Vitalcheck-AI.  
[8] G. Salton and C. Buckley, "Term-weighting approaches in automatic text retrieval," *Information Processing \& Management*, vol. 24, no. 5, pp. 513–523, 1988, doi: 10.1016/0306-4573(88)90021-0.  
[9] D. R. Cox, "The regression analysis of binary sequences," *J. Royal Statistical Society: Series B*, vol. 20, no. 2, pp. 215–242, 1958.
