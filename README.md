# Text2SQL (SQLite) — LLM-Powered Natural Language to SQL

This project implements a **Text-to-SQL** prototype that translates **natural language questions** into **executable SQLite `SELECT` queries** using a Large Language Model (LLM). It is designed for interactive use via a small app and for **benchmark-style evaluation** on **Spider**.

The system focuses on an end-to-end pipeline:
1. Build database context (schema information)
2. Generate SQL from a user question
3. Execute SQL (read-only)
4. Optionally repair SQL on execution errors
5. Log results for later analysis

---

## Requirements
- Python **3.10+** recommended
- An OpenAI API key (`OPENAI_API_KEY`)

---

## Setup

### 1) Create a virtual environment & install dependencies

python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows (PowerShell)
# .venv\Scripts\Activate.ps1

pip install -r requirements.txt
2) Create .env from .env.example
cp .env.example .env
3) Add your OpenAI API key

Open .env and set:

OPENAI_API_KEY=your_key_here
Run App

Start the Streamlit application:

streamlit run app/app.py
Run Evaluation (Spider)

Run the evaluation module (Spider-based evaluation workflow):

python -m core.evaluation.run_eval

This will typically:

Load Spider examples and the corresponding SQLite databases (depending on your configuration)

Generate SQL with the configured strategy/settings

Execute predicted SQL and gold SQL

Compute evaluation outputs (e.g., execution success and result match)

Write logs/artifacts to the configured output directory

Notes on Safety / SQL Execution

The system is intended to run read-only SQL against SQLite databases.

Only SELECT / WITH style queries should be executed (depending on the implementation safeguards).

Even if a query runs successfully, it may still be semantically incorrect (e.g., wrong joins, duplicates due to missing DISTINCT, incorrect filters). This is why result-based evaluation is included.

Data Source: Spider Benchmark

This project references the Spider Text-to-SQL benchmark.

Paper

Yu, Tao, et al. (2018). Spider: A Large-Scale Human-Labeled Dataset for Complex and Cross-Domain Semantic Parsing and Text-to-SQL Task. EMNLP 2018.

arXiv: https://arxiv.org/abs/1809.08887

Official Repository

Spider benchmark repository (data, baselines, evaluation references):

GitHub: https://github.com/taoyds/spider

Citation

If you use Spider in academic work, cite the Spider paper:

@inproceedings{Yu&al.18c,
  title     = {Spider: A Large-Scale Human-Labeled Dataset for Complex and Cross-Domain Semantic Parsing and Text-to-SQL Task},
  author    = {Tao Yu and Rui Zhang and Kai Yang and Michihiro Yasunaga and Dongxu Wang and Zifan Li and James Ma and Irene Li and Qingning Yao and Shanelle Roman and Zilin Zhang and Dragomir Radev},
  booktitle = {Proceedings of the 2018 Conference on Empirical Methods in Natural Language Processing},
  year      = {2018}
}
License

Spider dataset/repository licensing is defined in the official Spider repository: https://github.com/taoyds/spider

Add your project’s license information here (e.g., MIT/Apache-2.0/proprietary), depending on how you distribute this repository.

::contentReference[oaicite:0]{index=0}
