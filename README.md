# Applied Generative AI

Machine learning and generative AI labs in Python: classic supervised and unsupervised learning,
a variational autoencoder that draws handwritten digits, an AI trip-planning web app, and an
evaluation of where a retrieval-augmented generation (RAG) system goes wrong.

| Lab | Problem | Topic | Tools |
|---|---|---|---|
| [Lab 3](lab03-classification-and-clustering) | [1. Iris classification](lab03-classification-and-clustering/problem1-iris-classification) | Supervised learning: four classifiers compared | scikit-learn |
| | [2. Customer segmentation](lab03-classification-and-clustering/problem2-customer-segmentation) | Unsupervised learning: k-means clustering | scikit-learn, pandas, matplotlib |
| [Lab 8](lab08-generative-models) | [1. Variational autoencoder](lab08-generative-models/problem1-vae-mnist) | A generative model that rebuilds MNIST digits | TensorFlow / Keras |
| | [2. AI trip planner](lab08-generative-models/problem2-ai-trip-planner) | An LLM web app ([its own repo](https://github.com/narasimhareddyvalam/Wayfarer)) | Flask, SQLite, Groq |
| [Lab 10](lab10-rag-retrieval-evaluation) | [1. RAG retrieval evaluation](lab10-rag-retrieval-evaluation/problem1-rag-retrieval) | Why a RAG assistant gave a half-right answer | sentence-transformers, Groq |

## Structure

```
applied-generative-ai/
├── lab03-classification-and-clustering/
│   ├── README.md
│   ├── report.pdf
│   ├── requirements.txt
│   ├── problem1-iris-classification/     iris_classification.py
│   └── problem2-customer-segmentation/   customer_segmentation.py, data.csv, output.png
├── lab08-generative-models/
│   ├── README.md
│   ├── report.pdf
│   ├── requirements.txt
│   ├── problem1-vae-mnist/               vae_mnist.py, reconstructions.png
│   └── problem2-ai-trip-planner/         README.md (links to the Wayfarer repo)
└── lab10-rag-retrieval-evaluation/
    ├── README.md
    ├── report.pdf
    ├── requirements.txt
    └── problem1-rag-retrieval/           rag_retrieval_eval.py, corpus.json, similarity_by_pair_type.png
```

## Running a lab

Each lab has its own `requirements.txt`. With Python 3.12:

```bash
cd lab03-classification-and-clustering
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
cd problem1-iris-classification
../.venv/bin/python iris_classification.py
```

Each lab's README gives its exact steps.

Written for CSYE 7380: Theory and Practical Applications of AI Generative Modeling, at
Northeastern University. Some labs start from the course's starter
code, and the README for each lab says which parts.
