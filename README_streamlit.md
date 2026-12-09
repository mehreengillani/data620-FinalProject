# Where AI search engines get their answers: interactive app

An interactive companion to the DATA 620 final project notebook. It explores how Perplexity, Claude and OpenAI choose
their sources (network analysis of 6,402 citations) and how they write (text processing of 1,725 answers).

## Pages
- **Overview:** pick any of the 115 questions and compare the websites each engine cited, side by side.
- **Citation network:** interactive engine-website network by topic, source-type mix, and centrality rankings.
- **Agreement and stability:** overlap between engines by topic, run-to-run stability, rewording, retrieval vs citation.
- **Topic clusters:** community detection with adjustable algorithm and resolution, and the island method.
- **How they write:** writing features, word pairs, NMF topics, sentiment and authoritative style.
- **Spot the engine:** text classifier results and text vs citation features.
- **Sources vs answers:** citation overlap vs text similarity, fixed-effects estimate and Mantel test.
- **About the data:** links, the full question list, method and limitations.

## Files (place them in the repository root, next to the data)
| File | Purpose |
|---|---|
| `streamlit_app.py` | The app (pages and charts) |
| `analysis.py` | Analysis code shared by the pages (same methods as the notebook) |
| `requirements.txt` | Python packages |
| `.streamlit/config.toml` | Theme |
| `AiEngineCitationDataset.csv`, `prompts.py` | Data (already in the repository) |

If the CSV or `prompts.py` is not next to the app, it loads them from the GitHub repository automatically.

## Run it on your computer
```
pip install -r requirements.txt
streamlit run streamlit_app.py
```
The app opens at http://localhost:8501. The first visit to each page takes a few seconds while results are computed; after that they are cached.

## Publish it free on Streamlit Community Cloud
1. Push these files to the root of `mehreengillani/data620-FinalProject`.
2. Go to share.streamlit.io and sign in with GitHub.
3. Choose **Create app**, select the repository, branch `main`, and main file `streamlit_app.py`.
4. Deploy. You get a public link such as `https://<your-app-name>.streamlit.app` to share.

Note: the `.streamlit` folder starts with a dot, so it may be hidden in Finder (press Cmd+Shift+. to show it). Upload it too so the theme is applied.
