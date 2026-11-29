# Expandorini

Expandorini is a Python toolkit for studying LLM-based query expansion for information retrieval. It brings query expansion, retrieval, and evaluation into a shared workflow so researchers can compare methods using the same data and evaluation settings.

The toolkit provides:

- Query expansion methods, including Query2Doc, HyDE, and Q2E, with reusable prompts and configurations.
- Sparse and dense retrieval through shared interfaces.
- Corpus and benchmark registries that bring together documents, queries, relevance judgments, and benchmark-specific evaluation rules.
- Experiment outputs that record generated text, model usage, retrieval runs, and evaluation scores.

Methods are available through both a Python API and a command-line interface.

## Documentation

- [Usage and development](docs/usage.md): installation, optional packages, LLM backends, Python APIs, and development commands.
- [BM25 reproduction](docs/onboarding_bm25.md): DL19 and DL20 onboarding, additional benchmarks, expected outputs, disk and runtime estimates, and reproduced scores.
- [Pre-retrieval methods](docs/onboarding_pre_retrieval.md): query expansion, BM25 retrieval, and evaluation on DL19 and DL20.
- [Post-retrieval methods](docs/onboarding_post_retrieval.md): CSQE, LameR, and ReFormeR with retrieved passage context on DL19 and DL20.
- [Iterative methods](docs/onboarding_iterative.md): ThinkQE and ADORE with repeated retrieval and feedback on DL19 and DL20.
- [CLIR methods](docs/onboarding_clir.md): translation controls, xThinkQE, xADORE, and MATE-QE on Persian, Russian, and Chinese NeuCLIR 2022.
