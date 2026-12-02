# WordNet N-gram Language Modeling

An interactive Streamlit application and preserved Jupyter notebook for exploring
statistical language models trained on WordNet definitions and example sentences.

## Project contents

```text
.
├── app.py
├── requirements.txt
├── notebooks/
│   └── N_Gram.ipynb
├── src/
│   └── ngram_model.py
├── tests/
│   └── test_ngram_model.py
├── diagrams/
│   ├── system-architecture.mmd
│   ├── wordnet-preprocessing.mmd
│   ├── ngram-training.mmd
│   ├── next-word-prediction.mmd
│   ├── text-generation.mmd
│   └── perplexity-evaluation.mmd
└── images/
```

The original notebook is retained in `notebooks/`; the app's implementation
preserves its preprocessing, seeded 90/10 split, vocabulary cutoff, n-gram counts,
Laplace probabilities, interpolation weights, and evaluation subsets. Kneser–Ney
is the separate NLTK bigram comparison used by the notebook, not a custom
implementation.

## Run locally

Python 3.10 or newer is recommended.

```powershell
cd "D:\NLP\LAB 2\WordNet-Ngram-Language-Modeling"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

The first use downloads the NLTK WordNet corpus. The app does not depend on
machine-specific corpus paths or a checked-in dataset. If the download cannot be
completed, the app displays the error and asks you to check network access.

Run the focused model tests with:

```powershell
python -m unittest discover -s tests -v
```

## Application features

- **Home:** project goals, dataset description, technologies, and system overview.
- **Language models:** unigram, bigram and trigram Laplace smoothing, fixed-weight
  interpolation, and the NLTK Kneser–Ney comparison.
- **Next-word prediction:** choose a model, enter context, and view the top five
  words with probabilities.
- **Text generation:** enter a starting phrase, set the word limit and temperature.
- **Evaluation:** view the notebook's saved train/test perplexity results and
  compare NLTK bigram Laplace with Kneser–Ney; optionally recompute on the current
  WordNet corpus (this may take several minutes).

### Model details

With vocabulary size `V`, the notebook uses:

```text
P(w)              = (count(w) + 1) / (total tokens + V)
P(w | h)          = (count(h, w) + 1) / (count(h) + V)
P(w | h1, h2)     = (count(h1, h2, w) + 1) / (count(h1, h2) + V)
P_interpolated    = 0.1 P_unigram + 0.3 P_bigram + 0.6 P_trigram
Perplexity        = exp(-sum(sentence log probabilities) / token count)
```

The vocabulary retains training words seen at least twice and maps rarer or unseen
words to `<UNK>`. Sentence boundaries are included in n-gram counts. NLTK's
bigram comparison is trained on the notebook's first 20,000 training sentences
and evaluated on its first 1,000 test sentences.

## Saved notebook baseline

These are values recorded in the existing notebook output, not results newly
invented for the app. Runtime evaluation recomputes them from the current NLTK
WordNet corpus and installed NLTK version.

| Model | Training perplexity (first 5,000 train sentences) | Testing perplexity (full test split) |
|---|---:|---:|
| Unigram | 874.520890 | 818.500071 |
| Bigram Laplace | 1856.197774 | 2110.299084 |
| Trigram Laplace | 5319.107531 | 7672.156415 |
| Interpolated | 14.139286 | 245.596142 |

| NLTK bigram model | Testing perplexity (first 1,000 test sentences) |
|---|---:|
| Laplace | 1247.487234 |
| Kneser–Ney Interpolated | 278.639184 |

The notebook also records 117,659 WordNet synsets, 156,107 retained text
sentences, 51,374 distinct training words before the cutoff, and a 31,725-item
vocabulary including special tokens.

## Diagrams

### Overall system architecture

```mermaid
flowchart LR
    A[NLTK WordNet] --> B[Preprocess definitions and examples]
    B --> C[Deterministic 90/10 split]
    C --> D[Unigram, bigram, trigram counts]
    D --> E[Laplace and fixed-weight interpolation]
    D --> F[NLTK bigram Laplace and Kneser-Ney]
    E --> G[Prediction and text generation]
    E --> H[Perplexity evaluation]
    F --> H
```

### WordNet preprocessing

```mermaid
flowchart TD
    A[Iterate WordNet synsets] --> B[Read each definition]
    A --> C[Read each example]
    B --> D[Lowercase]
    C --> D
    D --> E[Regex tokenize]
    E --> F{At least 3 tokens?}
    F -- Yes --> G[Keep sentence]
    F -- No --> H[Discard sentence]
    G --> I[Seeded shuffle and 90/10 split]
    I --> J[Map rare words to UNK]
```

### N-gram model training

```mermaid
flowchart TD
    A[Training sentences] --> B[Vocabulary cutoff: count at least 2]
    B --> C[Replace rare words with UNK]
    C --> D[Add sentence boundary markers]
    D --> E[Count unigrams, bigrams, trigrams]
    E --> F[Build context counts]
    F --> G[Laplace probabilities]
    F --> H[0.1 / 0.3 / 0.6 interpolation]
    C --> I[NLTK bigram comparison]
    I --> J[Laplace and Kneser-Ney]
```

### Next-word prediction

```mermaid
flowchart TD
    A[User context] --> B[Normalize and tokenize]
    B --> C[Replace out-of-vocabulary words]
    C --> D[Select model]
    D --> E[Score vocabulary candidates]
    E --> F[Sort by probability]
    F --> G[Display top five]
```

### Text generation

```mermaid
flowchart TD
    A[Starting sentence] --> B[Tokenize and map unknown words]
    B --> C[Look up trigram continuation]
    C --> D{Candidates available?}
    D -- No --> E[Look up bigram continuation]
    D -- Yes --> F[Apply temperature to count weights]
    E --> G{Candidates available?}
    G -- No --> H[Stop]
    G -- Yes --> F
    F --> I[Sample next token]
    I --> J{End marker or word limit?}
    J -- Yes --> H
    J -- No --> C
```

### Perplexity evaluation

```mermaid
flowchart TD
    A[Held-out sentences] --> B[Compute sentence log probabilities]
    B --> C[Sum log probabilities]
    C --> D[Count evaluated tokens]
    D --> E[exp of negative average log probability]
    E --> F[Compare models and show charts]
```

Editable Mermaid source files for all diagrams are in [`diagrams/`](diagrams/).

## Deploy on Streamlit Community Cloud

1. Push the project to the GitHub `main` branch.
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) with the
   GitHub account that can access this repository.
3. Choose **Create app**, select
   `tuhinbiswas404076-ai/WordNet-Ngram-Language-Modeling`, branch `main`, and
   entrypoint `app.py`.
4. Choose Python 3.10 or a compatible newer version and deploy. Cloud installs
   the dependencies from `requirements.txt`.
5. Wait for the first WordNet download/model build, then verify all five sidebar
   pages. Subsequent interactions reuse the app's resource cache.

The deployed application is available at
[wordnet-ngram-language-modeling-6ysfx9yd6uhe4gc2viqdyb.streamlit.app](https://wordnet-ngram-language-modeling-6ysfx9yd6uhe4gc2viqdyb.streamlit.app/).

## Updating the project

After editing files, run the tests and preview the app locally:

```powershell
python -m unittest discover -s tests -v
streamlit run app.py
```

Then commit and push your changes; Streamlit Community Cloud rebuilds the app
from the connected branch:

```powershell
git add .
git commit -m "Describe the update"
git push origin main
```

## License

This project is distributed under the MIT License in `LICENSE`.
