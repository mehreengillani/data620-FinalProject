# Citation Networks and Answer Text of AI Search Engines

**DATA 620 Final Project**  
Mehreen Ali Gillani  
Instructor: **Professor Alain Ledon**  
December 2026

AI search engines answer questions directly and cite only a few web pages, so being cited increasingly decides which sources people see. This project studies **where three AI search engines (Perplexity, Claude and OpenAI) get their information and how they phrase their answers**, combining **network analysis** of their citations with **text processing** of their answers.

**Live app:** [ai-search-citations.streamlit.app](https://ai-search-citations.streamlit.app)  
**Project video:** [Watch the explanation on Loom](https://www.loom.com/share/2379d2d9a8e04d0280fd5c83b2421b5d) (a series of 6 short videos of about 5 minutes each; the link opens Part 1, and each video links to the next part)

## Guiding question

How similar are the sources that different AI search engines cite? Do engines that cite the same sources give similar answers, and does each engine have a distinctive citation network and writing style?

| # | Research question | Main methods |
|---|---|---|
| RQ1 | How similar are the sources that different engines cite? | 2-mode networks, Jaccard overlap |
| RQ2 | Which sources act as authorities, and how is the source network organized? | Centrality, island method, community detection |
| RQ3 | How do the engines differ in what they write and how they write it? | NLP features, word association, topic models, sentiment, style |
| RQ4 | Can text, citations, or both identify the engine and the topic of an answer? | Text-based prediction |
| RQ5 | Do answers that cite the same sources say the same things? | Fixed-effects regression, Mantel test |

## Data

The data was collected by the author through the official APIs of Perplexity, Anthropic (Claude) and OpenAI. Each of **115 prompts** was sent to each engine **5 times**.

| File | Contents |
|---|---|
| [`AiEngineCitationDataset.csv`](AiEngineCitationDataset.csv) | 16,757 rows: 1,725 answers (full text), 6,402 citations, 8,131 retrieved sources and 499 runs with no citations |
| [`prompts.py`](prompts.py) | The 115 prompts, with each prompt's topic category and intent (commercial or informational) |

The prompts cover 10 topic categories of 10 prompts each (business software, health, tech, finance, travel, food and cooking, home and DIY, fitness, education, careers), plus three groups of 5: reworded questions, brand comparisons and debated questions.

Each row of the CSV has a `source_type` column: `answer` (the engine's text), `citation` (a URL the answer cited, with its rank), `retrieval` (a URL retrieved while searching; Perplexity and Claude only) or `none` (a run with no citations).

## Key findings

- **The engines draw on largely separate sources:** 86% of cited websites are cited by only one engine; only 26 are cited by all three.
- **Each engine has its own sourcing profile:** OpenAI sends 29% of its citations to government sites, Claude relies on brands and blogs (83%), and Perplexity has the most balanced mix.
- **The source network is a small world held together by a few hubs**, above all forbes.com, which is cited by Perplexity and Claude but never by OpenAI. Communities found from citations alone match the topic categories (NMI 0.58).
- **Each engine writes in a recognizable style:** a text classifier identifies the engine on unseen questions with macro-F1 0.82. Perplexity and OpenAI write more authoritatively; Claude is the most neutral.
- **Shared sources make answers modestly more similar:** identical sources raise text similarity by 0.12 (95% CI 0.10 to 0.14) on a typical 0.47, so engine identity matters more than the sources cited.

## Repository contents

| File | Description |
|---|---|
| [`DATA620_FinalProject_AI_Search_Citations.ipynb`](DATA620_FinalProject_AI_Search_Citations.ipynb) | Full analysis notebook: every step, chart and takeaway |
| [`DATA620_FinalProject_Documentation.pdf`](DATA620_FinalProject_Documentation.pdf) | Project documentation (7 pages) |
| [`Data620_FinalProjectProposal.pdf`](Data620_FinalProjectProposal.pdf) | Project proposal |
| [`streamlit_app.py`](streamlit_app.py) | Interactive Streamlit app ([live version](https://ai-search-citations.streamlit.app)) |
| [`analysis.py`](analysis.py) | Analysis code shared by the app (same methods as the notebook) |
| `.streamlit/config.toml` | App theme |
| [`requirements.txt`](requirements.txt) | Python packages |
| [`README_streamlit.md`](README_streamlit.md) | How to run and publish the app |

## Methods

**Network analysis**
- 2-mode prompt-domain network and its projections onto domains and onto prompts
- Network structure: density, components, clustering, path length and a small-world comparison with a random graph
- Engine overlap (Jaccard similarity) and source-type mix
- Centrality: degree, eigenvector, PageRank, betweenness and closeness
- Island method and community detection (Louvain, greedy modularity, label propagation)
- Citation stability across the 5 repeated runs and across reworded questions

**Text processing**
- Cleaning (links, domain names, markdown and LaTeX removed) and writing features (length, readability, bullets, figures)
- Collocations (PMI) and a word co-occurrence network
- Topic modeling with NMF and LDA
- VADER sentiment and an authority score (verdicts, directives, certainty words and figures)
- TF-IDF cosine similarity and engine classification (Naive Bayes, logistic regression, linear SVM)

**Evaluation**
- Classifiers scored by accuracy and macro-F1 against chance and a formatting-only baseline
- 5-fold cross-validation grouped by prompt, so test questions are never seen in training
- Communities and topics compared with the real categories by modularity, NMI and ARI
- Fixed-effects regression with clustered standard errors and a Mantel test with 999 permutations

## How to run

**Notebook**
```
pip install pandas numpy networkx scikit-learn scipy statsmodels matplotlib vaderSentiment
jupyter notebook DATA620_FinalProject_AI_Search_Citations.ipynb
```
Keep the notebook in the same folder as `AiEngineCitationDataset.csv` and `prompts.py`.

**Streamlit app**
```
pip install -r requirements.txt
streamlit run streamlit_app.py
```
The app opens at http://localhost:8501. The published version is at [ai-search-citations.streamlit.app](https://ai-search-citations.streamlit.app); see [`README_streamlit.md`](README_streamlit.md) for how it was deployed.

## Limitations

- 115 prompts from one collection period; the debated and reworded groups have only 5 prompts each.
- Claude cites in only about 40% of runs, so its citation network is smaller.
- Sources are grouped by domain, and source types use a simple hand-made scheme.
- Sentiment and the authority score are based on word lists.

## References

- Tsvetovat, M. and Kouznetsov, A. *Social Network Analysis for Startups*. O'Reilly.
- Bird, S., Klein, E. and Loper, E. *Natural Language Processing with Python*. O'Reilly.
- Hutto, C. J. and Gilbert, E. (2014). VADER: A Parsimonious Rule-based Model for Sentiment Analysis of Social Media Text. ICWSM.
- Blondel, V. D. et al. (2008). Fast unfolding of communities in large networks. *Journal of Statistical Mechanics*.
