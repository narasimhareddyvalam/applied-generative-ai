# Lab 10: RAG Retrieval Evaluation

A retrieval-augmented generation (RAG) assistant answers aircraft maintenance questions from a rule
book. It told a maintenance controller that a broken landing gear sensor could wait 10 days, and
missed that it cannot if the backup gear system is also broken. The team wanted to switch to a
bigger language model. This lab finds what actually went wrong.

**Report:** [report.pdf](report.pdf), my full write-up for this lab with the approach, results and output screenshots.

## Problem 1: Where does the RAG pipeline fail?

[`problem1-rag-retrieval/rag_retrieval_eval.py`](problem1-rag-retrieval/rag_retrieval_eval.py)

The rule book (`corpus.json`) is the fictional airline JetX's 36 deferral rules. Many come in
near-identical pairs with opposite meanings; for example, P01 says a broken landing gear sensor
may wait 10 days if the crew checks the gear another way, and P02 says it may not if the backup
system is also broken.

What I built on the course's starter code (the five TODOs):

1. **Retriever:** embeds every rule with `all-MiniLM-L6-v2` (normalized, so cosine similarity is a
   dot product).
2. **Search:** embeds the question the same way, scores all 36 rules and returns the top *k*.
3. **Prompt:** joins the retrieved rules with their IDs (`[P02] ...`) and asks the LLM
   (`openai/gpt-oss-120b` on Groq). I wrote five questions of my own, each with a trap: a wet
   runway, a night flight, 28,000 feet, December and an 8-hour flight.
4. **Similarity test:** 16 sentence pairs in four groups (same meaning, opposite meaning,
   different number, different condition) to test what the embedding model really measures.
5. **Comparison:** every question asked three ways: *k* = 1, *k* = 3, and *k* = 1 with a strict
   prompt.

## Findings

**The retriever failed, not the language model.** With *k* = 1, 5 of the 6 answers were right. The
landing gear question was wrong: search returned only P02 (score 0.751), and P01, which holds the
"10 days if the crew checks" part, came second (0.698) and was dropped. The model then answered
"Yes" from a rule that only says when the sensor *cannot* wait.

**The embedding model scores words, not meaning.** Sentences with the same meaning in different
words scored lowest (0.509-0.844), while pairs that differ only by "not", a number or a condition
scored above 0.86. All 12 different-meaning pairs scored higher than the weakest same-meaning pair,
so no similarity cut-off can separate them.

![Cosine similarity by sentence-pair type](problem1-rag-retrieval/similarity_by_pair_type.png)

**A bigger LLM would not fix it.** The model can only use the rules it is given; `gpt-oss-120b`
is already large and still answered "Yes" from P02 alone, twice.

**What helped:** *k* = 3 brought P01 in alongside P02, and the answer became complete. The strict
prompt made answers shorter and quoted the rule, but could not recover a rule that search had
missed. The air conditioning question was a near miss: the right rule beat the wrong one by
0.006.

**Better fixes:** always retrieve every rule for the same system together, check numbers and the
word "not" in code, add a re-ranker that reads the question and rule together, and answer
"check with a person" when the rules are unclear.

## Running

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
export GROQ_API_KEY=your_key   # optional: free at https://console.groq.com
cd problem1-rag-retrieval && ../.venv/bin/python rag_retrieval_eval.py
```

Without `GROQ_API_KEY`, the script uses a small local model (`flan-t5-base`) for the answers. The
packages are large; Google Colab works too (upload `corpus.json` next to the script).
