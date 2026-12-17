"""
Lab: Retrieval Evaluation in a RAG System -- starter code

Setup:  pip install -r ../requirements.txt
Run:    python rag_retrieval_eval.py   (corpus.json must be in the same folder)
"""

import os

# --- Configuration
# Generation is optional. If you have an API key for any OpenAI-compatible service
# (OpenAI, Groq, etc.), fill in the three fields. If you leave them blank, this file
# uses a small local model (flan-t5-base) instead.

API_KEY = os.environ.get("GROQ_API_KEY", "")   # leave unset to use the local model
BASE_URL = "https://api.groq.com/openai/v1"     # e.g. "https://api.groq.com/openai/v1" (blank for OpenAI)
MODEL = "openai/gpt-oss-120b"        # e.g. "gpt-4o-mini" or "llama-3.1-8b-instant"

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sentence_transformers import SentenceTransformer

with open("corpus.json") as f:
    corpus = json.load(f)
passages = corpus["passages"]
print(f"{len(passages)} passages loaded")
print(passages[0])

model = SentenceTransformer("all-MiniLM-L6-v2")


# ======================================================================
# TASK 1 — BUILD THE RETRIEVER
# ======================================================================

# TODO 1: Embed the text of every passage with model.encode.
# Use normalize_embeddings=True so cosine similarity becomes a dot product.
# Store the result in passage_vecs (shape: number of passages × 384).

# Step 1: here i am taking the text of every rule and turn it into a list of numbers,
# so the computer can compare two texts by comparing their numbers.
# normalize make every list the same size, so later a simple multiply give the score
texts = [p["text"] for p in passages]
passage_vecs = model.encode(texts, normalize_embeddings=True)

print(passage_vecs.shape)

# TODO 2: Write search(query, k). Embed the query the same way, compute the cosine
# similarity with every passage, and return the top-k as a list of (passage, score) pairs,
# highest score first.

def search(query, k=1):
    # Step 2: here i turn the question into numbers, same way i did for the rules
    query_vec = model.encode([query], normalize_embeddings=True)[0]
    # multiply with every rule at once, this give one score per rule
    # (bigger score = the rule look more close to the question)
    scores = passage_vecs @ query_vec
    # sort the scores from big to small and keep only the first k rules
    order = np.argsort(scores)[::-1][:k]
    hits = []
    for i in order:
        hits.append((passages[i], float(scores[i])))
    return hits

q = "Can a broken landing gear sensor be deferred?"
for p, s in search(q, k=3):
    print(f"{p['id']}  {s:.3f}  {p['text']}")


# ======================================================================
# TASK 2 — REPRODUCE THE PROBLEM
# ======================================================================


# --- Generation helper (given)
# generate(prompt) sends a prompt to your API if a key is set, otherwise to the local
# flan-t5-base model. You do not need to change this cell.

_local = None

def generate(prompt):
    global _local
    if API_KEY:
        from openai import OpenAI
        client = OpenAI(api_key=API_KEY, base_url=BASE_URL or None)
        reply = client.chat.completions.create(
            model=MODEL, temperature=0,
            messages=[{"role": "user", "content": prompt}])
        return reply.choices[0].message.content.strip()
    if _local is None:
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        tok = AutoTokenizer.from_pretrained("google/flan-t5-base")
        lm = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base")
        _local = (tok, lm)
    tok, lm = _local
    ids = tok(prompt, return_tensors="pt", truncation=True, max_length=512)
    out = lm.generate(**ids, max_new_tokens=80)
    return tok.decode(out[0], skip_special_tokens=True)

PROMPT = """You are an assistant for aircraft maintenance controllers.
Answer the question using the reference text below.

Reference:
{context}

Question: {question}
Answer:"""

# TODO 3: Write build_prompt(question, hits, template). Join the retrieved passages
# into one context string (put each passage's id in front of its text, e.g. [P01] ...),
# then fill the template with template.format(context=..., question=...).

def build_prompt(question, hits, template=PROMPT):
    # Step 3: here i put all the rules i found into one text, one rule per line,
    # with the rule id in front so the answer can tell which rule it used
    lines = []
    for p, s in hits:
        lines.append(f"[{p['id']}] {p['text']}")
    context = "\n".join(lines)
    return template.format(context=context, question=question)

# ask() puts the pieces together (given).

def ask(question, k=1, template=PROMPT):
    hits = search(question, k)
    print(f"Q: {question}  (k={k})")
    for p, s in hits:
        print(f"  retrieved {p['id']}  score={s:.3f}  {p['text'][:80]}...")
    reply = generate(build_prompt(question, hits, template))
    print(f"  ANSWER: {reply}\n")
    return reply

# TODO: Add at least 4 questions of your own about other systems in corpus.json.
# Include some where the answer depends on a condition, a number of days, or the word *not*.

my_questions = [
    "Can a broken landing gear sensor be deferred?",
    # TODO: add at least 4 more
    # my own questions, each one have a trap: a condition, a number or the word "not"
    "Can broken anti-skid brakes be deferred if we fly to a wet runway airport?",
    "Can the weather radar be deferred for a night flight to an airport with no radar?",
    "How many days can one air conditioning unit be broken if we fly at 28,000 feet?",
    "Can broken engine de-icing be deferred in December if no ice is forecast?",
    "Can a broken autopilot be deferred for an 8 hour flight?",
]

for q in my_questions:
    ask(q, k=1)


# ======================================================================
# TASK 3 — MEASURE THE SEARCH STEP
# ======================================================================

# TODO 4: Write pair_similarity(a, b), which returns the cosine similarity between
# two sentences, computed exactly the way search does.

def pair_similarity(a, b):
    # Step 4: here i turn both sentences into numbers the same way search do,
    # then multiply them to get one score (1.0 mean they look exactly the same)
    vecs = model.encode([a, b], normalize_embeddings=True)
    return float(vecs[0] @ vecs[1])

# TODO: Write 12–16 sentence pairs about maintenance rules, in four groups:
#
# - same — the same meaning in different words (at least 3 pairs; this is your comparison group)
# - opposite — one allows something, the other does not
# - number — identical except for a number (e.g. 3 days vs 10 days)
# - condition — identical except for the condition (e.g. dry runway vs wet runway)

pairs = [
    # ("same", "sentence A", "sentence B"),
    # TODO: 12-16 pairs

    # same meaning, but i wrote it with different words
    ("same", "The aircraft may keep flying for up to 10 days.",
             "The plane can stay in service for a maximum of ten days."),
    ("same", "The weather radar may be broken if the duty manager approves the flight.",
             "A failed weather radar is allowed when the duty manager says yes."),
    ("same", "If both channels are broken, the aircraft may not fly.",
             "The plane has to stay on the ground when neither channel works."),
    ("same", "Every deferred fault must have a label the flight crew can see.",
             "Each postponed defect needs a sticker the pilots are able to notice."),

    # opposite meaning, one say yes and the other say no
    ("opposite", "The autopilot may be deferred for this flight.",
                 "The autopilot may not be deferred for this flight."),
    ("opposite", "A broken landing gear sensor can be deferred.",
                 "A broken landing gear sensor cannot be deferred."),
    ("opposite", "The aircraft may fly with one fuel gauge broken.",
                 "The aircraft may not fly with one fuel gauge broken."),
    ("opposite", "Category A items may be extended.",
                 "Category A items may not be extended."),

    # same sentence, only the number is different
    ("number", "The aircraft may keep flying for up to 3 days.",
               "The aircraft may keep flying for up to 10 days."),
    ("number", "The aircraft must not fly above 25,000 feet.",
               "The aircraft must not fly above 31,000 feet."),
    ("number", "May not be deferred for any flight longer than 6 hours.",
               "May not be deferred for any flight longer than 2 hours."),
    ("number", "May not be deferred on aircraft with more than 120 passenger seats.",
               "May not be deferred on aircraft with more than 50 passenger seats."),

    # same sentence, only the condition is different
    ("condition", "Anti-skid brakes may be broken if the runway is dry.",
                  "Anti-skid brakes may be broken if the runway is wet."),
    ("condition", "The weather radar may be broken for flights during the day.",
                  "The weather radar may be broken for flights at night."),
    ("condition", "Engine de-icing may be broken if the aircraft stays away from ice.",
                  "Engine de-icing may be broken if the aircraft flies into ice."),
    ("condition", "The fuel gauge may be broken if the tank is the left tank.",
                  "The fuel gauge may be broken if the tank is the centre tank."),
]

results = [(t, a, b, pair_similarity(a, b)) for t, a, b in pairs]

df = pd.DataFrame(results, columns=['type', 'sentence_a', 'sentence_b', 'score'])
print(df[['type', 'score']].groupby('type').agg(['mean', 'min', 'max', 'count']).round(3))

types = df['type'].unique()
plt.figure(figsize=(7, 4))
for i, t in enumerate(types):
    s = df[df['type'] == t]['score']
    plt.scatter([i] * len(s), s, s=60, alpha=0.7)
plt.xticks(range(len(types)), types)
plt.ylabel('cosine similarity')
plt.title('Similarity score by pair type')
plt.grid(axis='y', alpha=0.3)
plt.show()

# Question: Is there any score you could use as a cut-off to separate pairs that mean
# the same thing from pairs that do not? Answer in your report, using the table and the plot.

# here i check if a cut-off can work: the weakest "same" pair should still score
# higher than every pair that mean something different. if not, no cut-off is safe
same_scores = df[df['type'] == 'same']['score']
other_scores = df[df['type'] != 'same']['score']
above = (other_scores > same_scores.min()).sum()
print(f"lowest 'same' score:  {same_scores.min():.3f}")
print(f"highest other score: {other_scores.max():.3f}")
print(f"pairs with a different meaning scoring above the weakest 'same' pair: "
      f"{above} of {len(other_scores)}")


# ======================================================================
# TASK 4 — TRY TO IMPROVE IT
# ======================================================================

# Two changes to test. The strict prompt is given below; retrieval stays the same.

STRICT_PROMPT = """You are an assistant for aircraft maintenance controllers.
Answer using only the reference text below.

Rules you must follow:
- Quote the exact sentence from the reference that supports your answer.
- If the reference does not answer the question, say so instead of guessing.
- If any part of the reference contradicts the question, say so explicitly.

Reference:
{context}

Question: {question}
Answer:"""

# TODO 5: Run every question in my_questions three ways: k=1 with PROMPT
# (the baseline from Task 2), k=3 with PROMPT, and k=1 with STRICT_PROMPT.

for q in my_questions:
    print("#" * 60)
    # TODO: three calls to ask()
    # Step 5: same question three times so i can compare the answers
    ask(q, k=1)                          # first: like before, only 1 rule
    ask(q, k=3)                          # second: give it 3 rules instead of 1
    ask(q, k=1, template=STRICT_PROMPT)  # third: 1 rule but with the strict prompt

# In your report, say for each change whether the answers got better, worse, or stayed
# the same, and what problem is still left.