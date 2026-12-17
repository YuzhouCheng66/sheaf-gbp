# Source and scope notes

## Inputs

* [HotpotQA](https://aclanthology.org/D18-1259/) by Yang et al., 2018. [Distractor release](https://huggingface.co/datasets/hotpotqa/hotpot_qa/tree/1908d6afbbead072334abe2965f91bd2709910ab/distractor) under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). We reshuffle candidate positions, encode evidence membership and calculate retrieval outcomes. Derived HotpotQA annotations retain the same terms.
* [BEIR](https://arxiv.org/abs/2104.08663) by Thakur et al., 2021. SciFact and NFCorpus test judgments are used to evaluate ranking in a shuffled BM25 shortlist. The numerical tables store gains, ranks and model outputs. See [SciFact](https://github.com/allenai/scifact) and [NFCorpus](https://www.cl.uni-heidelberg.de/statnlpgroup/nfcorpus/) for original data and attribution. The upstream corpora are obtained separately.
* [Free Spoken Digit Dataset](https://github.com/Jakobovski/free-spoken-digit-dataset/tree/26eb9aaf76e81b692f806f9140c2d2777410d7a1), Zohar Jackson and contributors, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The derived measurements from recorded speech retain those terms. We window the recordings, simulate delayed channels and noise, and compute integer lags. See the [full protocol](audits/audio/README.md).
* Frozen checkpoints include [BGE reranker base](https://huggingface.co/BAAI/bge-reranker-base), [MS MARCO MiniLM L6 v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) and [Qwen2.5 0.5B Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct). We provide evaluation code and numerical measurements. Obtain weights from the model publishers.

## What's versioned

The numerical audit is based on a frozen archive with SHA-256 `ec8c6a98894b1a78d4b4671f334b93bf9ed09074a0cb3fe871aaed27f7c9a337`. This checkout surfaces the individual files, adds the speech test checksum at the path expected by the generator, requires the checksum manifest and makes the acquisition script fail on a missing download. The [manifest](audits/MANIFEST.sha256) covers the checkout. Historical hashes inside the run records identify the original scripts at execution time.

Clinical recommendations, speaker identification and inference about individual users are outside the scope of these tests. The source studies use heterogeneous tasks and accounting units. Consult the [historical guide](audits/archive/README.md) before drawing conclusions across them. Source notes, licenses and attributions continue to apply to their respective inputs.
