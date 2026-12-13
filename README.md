# Lost in Translation? Lexical vs. Dense Retrieval for Italian Scientific Claims

NLP exam project, Università degli Studi di Milano (2026-27), Track 2: Fact-Checking and Retrieval.

Can keyword search still find English scientific evidence when the claim to check is written in
Italian? The 300 test claims of SciFact are used in four versions (English, machine-translated
Italian, post-edited Italian, Italian translated back to English) to compare BM25, a multilingual
dense retriever and their hybrid, and to measure how retrieval affects the verdict of an NLI verifier.

Reference papers: BEIR (Thakur et al., 2021) and SciFact (Wadden et al., 2020).

**Report:** [report.pdf](report.pdf)

## Structure

```
src/factcheck/              the code
  data.py                   SciFact, the four query conditions, gold verdict labels
  preprocessing.py          spaCy normalization (lemmas, no stop words, no punctuation)
  claim_types.py            numbers, acronyms, gene-like names, negations
  retrieval.py              BM25, dense (multilingual-e5-small), hybrid (RRF)
  translation.py            machine translation (opus-mt)
  evaluation.py             Recall@10, nDCG@10, bootstrap confidence intervals
  analysis.py               claim groups, word overlap, failures, figures
  verification.py           NLI verifier and verdict metrics
notebooks/experiments.ipynb runs all the experiments and shows the results
scripts/translate_claims.py builds the Italian claims (already done, output in data/)
data/                       the claims in the four versions, the post-editing sheet, the labelled failures
report.pdf                  the report
```

## How to run

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -m spacy download it_core_news_sm
jupyter notebook notebooks/experiments.ipynb
```
