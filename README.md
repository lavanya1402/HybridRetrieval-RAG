# Enterprise Policy Intelligence System (Hybrid RAG)

**Live Application**  
https://rag-playgrounds.streamlit.app/

---

## Project Overview

This project implements a **production-grade Hybrid Retrieval-Augmented Generation (RAG) system** for answering **enterprise HR, policy, ethics, compliance, and healthcare guideline questions** with **strict grounding and verifiable citations**.

The system is designed for real-world enterprise usage where:

- Answers must come from the **correct document**
- Responses must be **auditable and traceable**
- Hallucinations are **not acceptable**
- Policy interpretation must be **evidence-backed**

---

## Public Policy Documents Used

- **Employee Handbook**  
  https://resources.workable.com/wp-content/uploads/2017/09/Employee-Handbook.pdf

- **Work From Home Policy**  
  https://blog.hrpartner.io/wp-content/uploads/Working-from-Home-Policy.pdf

- **Flexible / IT Work Policy**  
  https://www.delltechnologies.com/asset/en-us/products/servers/industry-market/flexible-work-policy.pdf

- **Code of Ethics & Conduct**  
  https://www.dol.gov/sites/dolgov/files/oasam/legacy/files/ethics-code-of-conduct.pdf

- **WHO Healthcare Guideline – Diabetes in Pregnancy**  
  https://www.who.int/publications/i/item/9789240091603

---

## Business-Critical Questions Evaluated

1. What actions are classified as ethical violations and what disciplinary consequences apply?
2. What determines eligibility for remote or hybrid work and who approves it?
3. What leave types are available to teaching staff and which require prior approval?
4. How should employees report handbook inconsistencies?
5. Who has final authority when HR policies conflict?

---

## Screenshot Evidence

### Screenshot 1 – Question Answer with Citations

<img width="790" height="295" alt="image" src="https://github.com/user-attachments/assets/44bbfa6d-10eb-4893-a884-45894a827004" />


---

### Screenshot 2 – Retrieved Context & Source Chunks

<img width="798" height="437" alt="image" src="https://github.com/user-attachments/assets/486f76d1-017a-41cf-ac33-5b265e2088cd" />


---

## Why This System Is Enterprise-Relevant

- Hybrid retrieval ensures **precision + recall**
- Enforces **zero hallucination tolerance**
- Supports **multi-document policy resolution**
- Fully **audit-friendly and explainable**
- Suitable for **HR, compliance, legal, and healthcare governance**

---

## Deployment

- Frontend: Streamlit  
- Retrieval: FAISS + BM25  
- Generation: GPT-based model with strict grounding  
- Hosting: Streamlit Cloud  

**Live URL**  
https://rag-playgrounds.streamlit.app/

---

## Final Note

This project demonstrates **real enterprise GenAI behavior**, not experimental demos:

- Correct document resolution
- Reliable retrieval
- Evidence-backed answers
- Production safety

---

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # add your OpenAI API key
streamlit run app/streamlit_app.py
```

Upload policy PDFs in the app, build the index, then ask questions. `ALPHA` sets the balance between semantic (FAISS) and keyword (BM25) scores.

## Tests and evaluation

```bash
pip install pytest
python -m pytest -q
python eval/eval_runner.py --k 3 --smoke true   # quick retrieval check, no API key
```

CI runs lint, the unit tests and the smoke evaluation on every push.

## Project structure

```
app/                Streamlit interface
rag_core/           Chunking, BM25 + FAISS hybrid retrieval, reranking, generation (Self-RAG / CRAG flows)
eval/               Retrieval and answer-quality evaluation
tests/              Unit tests (chunking, hybrid scoring, metrics)
```

## License

MIT, see [LICENSE](LICENSE). Built by [Lavanya Srivastava](https://github.com/lavanya1402), Lavanya AI Consultancy.

