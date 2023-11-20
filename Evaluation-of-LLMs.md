# Q1. What is ROUGE, BLEU scores, and METEOR? Also, provide information on the range of these scores for a good model.
Ans: **ROUGE (Recall-Oriented Understudy for Gisting Evaluation):**
ROUGE is a set of metrics used for the automatic evaluation of machine-generated text, particularly in the context of text summarization. ROUGE measures the overlap between the system-generated summary and one or more reference summaries based on various criteria.

- **ROUGE-N (N-gram Overlap):**
  - ROUGE-N measures the overlap of n-grams (contiguous sequences of n items, usually words) between the system-generated and reference summaries.
  - Example: ROUGE-1 measures unigram overlap, ROUGE-2 measures bigram overlap, and so on.
  - The scores range from 0 to 1, where 1 indicates perfect overlap.

- **ROUGE-L (Longest Common Subsequence):**
  - ROUGE-L measures the overlap of the longest common subsequence (LCS) between the system-generated and reference summaries.
  - It is less sensitive to word order variations.
  - Scores range from 0 to 1, where 1 indicates perfect overlap.

- **ROUGE-W (Weighted Overlap):**
  - ROUGE-W is a variant of ROUGE that assigns weights to different n-grams based on their positions in the summary.
  - It aims to give more importance to n-grams appearing at the beginning and end of the summary.
  - Scores also range from 0 to 1.

**BLEU (Bilingual Evaluation Understudy):**
BLEU is a metric commonly used for evaluating the quality of machine-generated text, especially in machine translation tasks. BLEU measures the overlap of n-grams between the system-generated translation and one or more reference translations.

- **BLEU-N (N-gram Precision):**
  - BLEU-N measures precision based on the overlap of n-grams between the system-generated and reference texts.
  - The scores range from 0 to 1, where 1 indicates perfect precision.

- **BLEU-BP (Brevity Penalty):**
  - BLEU-BP penalizes overly short translations by considering the brevity of the system-generated text compared to the reference text.
  - It helps avoid favoring overly concise translations.

**METEOR (Metric for Evaluation of Translation with Explicit ORdering):**
METEOR is another metric used for evaluating machine translation. It considers precision, recall, and penalty terms for unigram matching, stemming, and word order.

- **METEOR-P (Precision):**
  - METEOR-P measures precision based on unigram matching.
  - Scores range from 0 to 1, where 1 indicates perfect precision.

- **METEOR-R (Recall):**
  - METEOR-R measures recall based on unigram matching.
  - Scores range from 0 to 1, where 1 indicates perfect recall.

- **METEOR-F (F1 Score):**
  - METEOR-F is the harmonic mean of precision and recall, representing overall effectiveness.
  - Scores range from 0 to 1, where 1 indicates a perfect F1 score.

**Score Interpretation:**
- For all these metrics, a higher score generally indicates better performance.
- The specific interpretation of a "good" score can depend on the task and dataset. It's often helpful to establish a baseline using human-generated reference summaries or translations to gauge model performance.
