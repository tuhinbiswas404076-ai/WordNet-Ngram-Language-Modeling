from __future__ import annotations

from urllib.error import URLError
from zipfile import BadZipFile

import pandas as pd
import streamlit as st

from src.ngram_model import MODEL_OPTIONS, WordNetNGramModel

st.set_page_config(
    page_title="WordNet N-gram Lab",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; padding-bottom: 3rem; max-width: 1280px;}
    .hero {padding: 1.6rem 1.8rem; border-radius: 18px;
      background: linear-gradient(120deg, #10243a, #174f65); color: #f5fbff;
      margin-bottom: 1.2rem;}
    .hero h1 {margin: 0 0 .45rem 0; color: #ffffff;}
    .hero p {font-size: 1.05rem; margin: 0; color: #d7eaf0;}
    .diagram {display: grid; grid-template-columns: repeat(auto-fit, minmax(145px, 1fr));
      gap: .65rem; align-items: stretch; margin: 1rem 0 1.5rem;}
    .diagram div {background: #f2f7fa; border: 1px solid #d6e5ec; border-radius: 12px;
      padding: .9rem; text-align: center; color: #123047; font-weight: 600;}
    .diagram span {display: block; color: #527185; font-size: .82rem; font-weight: 400;
      margin-top: .35rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def get_model() -> WordNetNGramModel:
    return WordNetNGramModel.from_wordnet()


NOTEBOOK_BASELINE = {
    "unigram": {"train": 874.520890, "test": 818.500071},
    "bigram_laplace": {"train": 1856.197774, "test": 2110.299084},
    "trigram_laplace": {"train": 5319.107531, "test": 7672.156415},
    "interpolated": {"train": 14.139286, "test": 245.596142},
}
NLTK_NOTEBOOK_BASELINE = {
    "NLTK Laplace": 1247.487234,
    "NLTK Kneser-Ney": 278.639184,
}


def show_architecture() -> None:
    st.markdown(
        """
        <div class="diagram">
          <div>WordNet<span>Synset definitions and examples</span></div>
          <div>Preprocessing<span>Lowercase, tokenize, 90/10 split, &lt;UNK&gt;</span></div>
          <div>N-gram counts<span>Unigrams, bigrams, trigrams</span></div>
          <div>Language models<span>Laplace and fixed-weight interpolation</span></div>
          <div>Interactive results<span>Prediction, generation, perplexity</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_home() -> None:
    st.markdown(
        """
        <div class="hero">
          <h1>WordNet N-gram Language Modeling</h1>
          <p>Explore next-word prediction, text generation, smoothing, and perplexity
          with a statistical language model trained on WordNet.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.subheader("Project objectives")
    st.markdown(
        """
        - Build unigram, bigram, and trigram counts from WordNet definitions and examples.
        - Compare Laplace-smoothed models with the notebook's fixed-weight interpolation.
        - Explore next-word predictions, sampled continuations, and held-out perplexity.
        - Compare NLTK's bigram Laplace and interpolated Kneser–Ney implementations.
        """
    )
    st.subheader("Dataset and technologies")
    left, right = st.columns(2)
    with left:
        st.markdown(
            """
            **Dataset:** NLTK's WordNet lexical database. Each synset contributes its
            definition and any example sentences. Punctuation is removed by a
            lowercase alphabetic tokenizer; sentences shorter than three tokens are
            skipped. No local dataset file is required.
            """
        )
    with right:
        st.markdown(
            """
            **Stack:** Python, NLTK / WordNet, NumPy, pandas, and Streamlit.
            The corpus is downloaded by NLTK on first use and held in Streamlit's
            resource cache for the running app.
            """
        )
    show_architecture()
    st.info(
        "Choose a page from the sidebar. The first model page may take a little time "
        "to download WordNet and build its n-gram counts."
    )


def render_models() -> None:
    st.title("Language models")
    st.write(
        "The first four models follow the notebook's count and probability "
        "calculations. Kneser–Ney is provided by NLTK as the notebook's separate "
        "bigram comparison."
    )
    with st.expander("Unigram with Laplace smoothing", expanded=True):
        st.latex(r"P(w)=\frac{C(w)+1}{N+V}")
        st.caption("A smoothed word frequency independent of context.")
    with st.expander("Bigram with Laplace smoothing"):
        st.latex(r"P(w_i\mid w_{i-1})=\frac{C(w_{i-1},w_i)+1}{C(w_{i-1})+V}")
    with st.expander("Trigram with Laplace smoothing"):
        st.latex(
            r"P(w_i\mid w_{i-2},w_{i-1})="
            r"\frac{C(w_{i-2},w_{i-1},w_i)+1}{C(w_{i-2},w_{i-1})+V}"
        )
    with st.expander("Fixed-weight interpolation"):
        st.latex(
            r"P(w_i)=0.1P_{\mathrm{uni}}(w_i)"
            r"+0.3P_{\mathrm{bi}}(w_i\mid w_{i-1})"
            r"+0.6P_{\mathrm{tri}}(w_i\mid w_{i-2},w_{i-1})"
        )
        st.caption("The weights are the values used in the existing notebook.")
    with st.expander("NLTK Kneser–Ney comparison"):
        st.latex(
            r"P_{\mathrm{KN}}(w_i\mid h)="
            r"\frac{\max(C(h,w_i)-D,0)}{C(h)}+\lambda(h)P_{\mathrm{KN}}(w_i\mid h')"
        )
        st.caption(
            "The project uses NLTK's KneserNeyInterpolated bigram model for this "
            "comparison; it is not a custom Kneser–Ney implementation."
        )
    st.subheader("Processing flow")
    show_architecture()
    st.caption(
        "See the repository README and diagrams/ for the detailed preprocessing, "
        "training, prediction, generation, and evaluation flowcharts."
    )


def render_prediction(model: WordNetNGramModel) -> None:
    st.title("Next-word prediction")
    st.write("Enter a phrase and inspect the five highest-scoring continuations.")
    selected_model = st.selectbox("Prediction model", MODEL_OPTIONS)
    prompt = st.text_input("Context", placeholder="a person who")
    if st.button("Predict next words", type="primary"):
        try:
            predictions = model.predict_next(prompt, selected_model, limit=5)
        except ValueError as exc:
            st.error(str(exc))
        else:
            if not predictions:
                st.warning("No continuation was found for this context.")
            else:
                results = pd.DataFrame(
                    predictions, columns=["Next word", "Probability"]
                )
                results["Probability"] = results["Probability"].map(
                    lambda value: f"{value:.4%}"
                )
                st.dataframe(results, hide_index=True, width="stretch")
                numeric_scores = pd.Series(
                    [score for _, score in predictions],
                    index=[word for word, _ in predictions],
                    name="Probability",
                )
                st.bar_chart(numeric_scores)
                if selected_model.startswith("NLTK"):
                    st.caption(
                        "NLTK models are trained on the notebook's 20,000-sentence "
                        "WordNet training subset."
                    )


def render_generation(model: WordNetNGramModel) -> None:
    st.title("Text generation")
    st.write(
        "Generation samples from the trained trigram counts, backs off to bigrams, "
        "and stops at an end-of-sentence marker or when no continuation is available."
    )
    seed_text = st.text_area(
        "Starting sentence", placeholder="a large", height=100
    )
    left, right = st.columns(2)
    with left:
        max_words = st.slider("Maximum generated words", 1, 100, 15)
    with right:
        temperature = st.slider("Temperature", 0.1, 2.0, 1.0, 0.1)
    if st.button("Generate text", type="primary"):
        try:
            generated = model.generate(seed_text, max_words, temperature)
        except ValueError as exc:
            st.error(str(exc))
        else:
            st.subheader("Generated text")
            st.success(generated or "No continuation was available for this context.")


def show_evaluation_results(
    custom_results: dict[str, dict[str, float]],
    nltk_results: dict[str, float],
    title: str,
) -> None:
    custom_frame = pd.DataFrame.from_dict(custom_results, orient="index")
    custom_frame.index.name = "Model"
    custom_frame = custom_frame.rename(
        columns={"train": "Training perplexity", "test": "Testing perplexity"}
    )
    st.subheader(f"{title}: n-gram models")
    st.dataframe(custom_frame.style.format("{:.3f}"), width="stretch")
    st.bar_chart(custom_frame)

    nltk_frame = pd.DataFrame.from_dict(
        nltk_results, orient="index", columns=["Testing perplexity"]
    )
    nltk_frame.index.name = "NLTK bigram model"
    st.subheader(f"{title}: NLTK Laplace vs. Kneser–Ney")
    st.dataframe(nltk_frame.style.format("{:.3f}"), width="stretch")
    st.bar_chart(nltk_frame)


def render_evaluation() -> None:
    st.title("Model evaluation")
    st.write(
        "Perplexity is computed from the log probabilities of held-out tokens. "
        "Lower values indicate better fit for the same evaluation data."
    )
    show_evaluation_results(
        NOTEBOOK_BASELINE, NLTK_NOTEBOOK_BASELINE, "Saved notebook baseline"
    )
    st.caption(
        "These values are preserved from the notebook's saved output. A fresh run "
        "uses the first 5,000 training sentences for train perplexity, the full test "
        "split for test perplexity, and 20,000/1,000 sentences for NLTK comparison."
    )
    if st.button("Calculate perplexity comparisons", type="primary"):
        try:
            with st.spinner("Calculating model evaluation results..."):
                model = get_model()
                custom_results = model.evaluate()
                nltk_results = model.nltk_comparison()
        except (
            BadZipFile,
            LookupError,
            OSError,
            RuntimeError,
            URLError,
            ValueError,
        ) as exc:
            st.error(f"Evaluation failed: {exc}")
        else:
            show_evaluation_results(
                custom_results, nltk_results, "Freshly computed results"
            )
    st.caption("A fresh calculation may take several minutes.")


def main() -> None:
    with st.sidebar:
        st.title("🧠 WordNet N-gram Lab")
        page = st.radio(
            "Explore",
            ["Home", "Language models", "Next-word prediction", "Text generation", "Evaluation"],
            label_visibility="collapsed",
        )
        st.divider()
        st.caption("Statistical language modeling · WordNet")

    if page == "Home":
        render_home()
        return
    if page == "Language models":
        render_models()
        return
    if page == "Evaluation":
        render_evaluation()
        return

    try:
        with st.spinner("Loading WordNet and building the language models..."):
            model = get_model()
    except (
        BadZipFile,
        LookupError,
        OSError,
        RuntimeError,
        URLError,
        ValueError,
    ) as exc:
        st.error(f"The WordNet language model could not be loaded: {exc}")
        st.info(
            "Check network access so NLTK can download WordNet, then reload this page."
        )
        return

    with st.sidebar:
        st.success(f"{len(model.sentences):,} usable sentences")
    if page == "Next-word prediction":
        render_prediction(model)
    else:
        render_generation(model)


if __name__ == "__main__":
    main()
