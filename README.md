# Movie catalog search with retrieval-augmented generation

A local command-line tool that ranks movies from a JSON catalog with BM25 and sentence embeddings, fuses those rankings, and answers from the retrieved descriptions with Gemma.

**Author:** Pedro Alano

Lexical search, chunked semantic search, hybrid fusion, optional reranking, and generation all run on one machine.

## Problem

A movie catalog is searched with loose language: a character, a scene, a mood, a half-remembered plot. Token overlap misses paraphrases. A language model asked the same question will name films that are outside the catalog.

This project answers from the catalog. It retrieves candidate movies, then asks a model to write from those descriptions: a direct answer, a short multi-movie summary, an answer with source markers, or a single-turn reply. A separate path ranks the same catalog text against a query image.

The prompts cast the assistant as a guide to Hoopla, the streaming service named in the prompt text. The tool reads a local JSON file and prints to the terminal.

## Architecture

Search is a set of CLIs over one catalog. Indexes are files under `cache/`, created on first use, gitignored, and resolved from the current working directory.

```mermaid
flowchart TD
  catalog["data/movies.json"]
  query["Text query"]
  image["Query image"]

  catalog --> tokens["Lowercase, strip punctuation, drop stopwords, Porter-stem"]
  tokens --> inv["Inverted index, term frequencies, doc lengths"]
  inv --> unranked["Posting-list union"]
  inv --> bm25["BM25 score for every movie"]

  catalog --> docEmb["Document embedding of title and description"]
  catalog --> windows["Sentence windows over the description"]
  windows --> chunkEmb["Embedding of each window"]
  docEmb --> docCos["Cosine similarity"]
  chunkEmb --> maxChunk["Best window per movie"]

  query --> unranked
  query --> bm25
  query --> docCos
  query --> maxChunk

  bm25 --> weighted["Min-max weighted sum"]
  maxChunk --> weighted
  bm25 --> rrf["Reciprocal rank fusion"]
  maxChunk --> rrf
  query --> queryEdit["Optional Gemma query edit on the RRF command"]
  queryEdit --> rrf

  rrf --> rerank["Optional rerank: Gemma per movie, Gemma batch, or TinyBERT"]
  rrf --> generate["Gemma answer from retrieved rows"]
  rerank --> generate

  catalog --> clipText["CLIP embedding of title and description"]
  image --> clipImg["CLIP embedding of the image"]
  clipText --> clipRank["Cosine similarity, top 5"]
  clipImg --> clipRank
  image --> imgRewrite["Gemma rewrite of image plus text"]
  query --> imgRewrite

  golden["data/golden_dataset.json"] --> eval["Precision, recall, and F1 at k"]
  rrf --> eval
```

On the RRF command, the optional Gemma edit replaces the query before BM25 and chunk retrieval. Weighted search, keyword search, and semantic search use the query as typed. The image-and-text rewrite ends at the new query string.

What each stage actually does:

| Stage | Implementation |
| --- | --- |
| Ingestion | Search commands load `data/movies.json` as `{"movies": [{"id", "title", "description"}, ...]}`. Each command opens the file itself. |
| Lexical index | `InvertedIndex` stores postings, per-document term counts, and document lengths. `save` writes four pickle files under `cache/`. |
| Chunking | `semantic_chunk` splits a description on `.`, `!`, and `?`, then packs sentences into windows of 4 with a 1-sentence overlap. The chunk index skips a movie whose description is blank. A separate CLI command only prints fixed-size word windows. |
| Embeddings | `all-MiniLM-L6-v2` encodes documents as `"{title}: {description}"` and encodes description chunks on their own. Sentence Transformers returns NumPy arrays. |
| Vector store | Document vectors go to `cache/movie_embeddings.npy`. Chunk vectors go to `cache/chunk_embeddings.npy` with `cache/chunk_metadata.json`. Retrieval is an in-process cosine scan. CLIP text vectors are kept in memory for one process and are not written to disk. |
| Retrieval | Unranked keyword union, BM25, document cosine, chunk cosine reduced by max score per movie, then weighted fusion or reciprocal rank fusion (RRF) of BM25 and chunk cosine. |
| Generation | One `generate_content` call to `gemma-3-27b-it` through the Google GenAI SDK. The prompt contains rows from RRF. |
| Evaluation | The evaluation CLI compares RRF titles with a golden list and prints precision, recall, and F1 per query. |

`describe_image_cli.py` prints the rewritten query and stops.

## Tech stack

Declared in `pyproject.toml` and locked in `uv.lock`. Python 3.14 (`.python-version`).

| Concern | Choice |
| --- | --- |
| Packaging and env | [uv](https://docs.astral.sh/uv/) |
| Lexical search | Custom inverted index, NLTK 3.9.1 Porter stemmer |
| Text embeddings | `sentence-transformers`, model `all-MiniLM-L6-v2` |
| Image and text embeddings | `sentence-transformers`, model `clip-ViT-B-32` |
| Cross-encoder rerank | `cross-encoder/ms-marco-TinyBERT-L2-v2` |
| Generation and query edits | `google-genai`, model id `gemma-3-27b-it`, key `GEMINI_API_KEY` |
| Arrays and images | NumPy, Pillow |
| Configuration | `python-dotenv` reading `.env` from the working directory |

The first command that constructs a model downloads it from Hugging Face. The Porter stemmer ships with NLTK and needs no extra corpus download.

## Design decisions

**Two keyword modes, two IDF formulas.** `search` walks postings and prints titles in document-id order. The inner loop stops after five titles for the current token, so a query with several tokens can print a few more than five. `bm25search` ranks every movie. BM25 uses `k1 = 1.5` and `b = 0.75`. Its IDF is `ln((N - df + 0.5) / (df + 0.5) + 1)`. The `idf` and `tfidf` commands use a different smoothed IDF, `ln((N + 1) / (df + 1))`. BM25 indexes `title` and `description` together.

Scoring every movie keeps the BM25 function short and still returns a number when a term is absent. Movies with none of the query terms score 0 and can fill the tail of `--limit`. The postings lists are already stored, and `bm25_search` does not use them to skip those movies. Runtime grows with catalog size times the number of query terms.

**Chunk, then keep the best window.** Descriptions are embedded as several sentence windows. A movie's semantic score is its highest chunk cosine. Chunk text is the description only. Title words still reach hybrid results through BM25. Document-level search remains a separate command and embeds the title and description as one string. The chunk step is `window - overlap`; overlap has to stay below the window size or the scanner does not advance.

**Fusion avoids a shared raw scale.** Weighted search min-max normalizes BM25 scores and cosine scores inside the candidate set, then computes `alpha * BM25 + (1 - alpha) * semantic`. `alpha` is the BM25 weight, default `0.5`. Equal inputs normalize to `1`. RRF ignores the raw scores and adds `1 / (k + rank)` for each list a movie appears in, default `k = 60`. A movie missing from one list contributes only the list it is on.

Both fusion functions ask each retriever for `limit * 500` rows before mixing, then return every fused row. The CLI truncates for display. On a catalog smaller than that cap, fusion sees a full ranking. With `--rerank-method`, the CLI passes `limit * 5` into `rrf_search`, that call multiplies by 500 again for the two retrievers, and the CLI keeps the first `limit * 5` fused rows for reranking.

**Rerankers and the `rag` prompt see a 100-character snippet.** Hybrid results store `description[:100]`. Per-document Gemma reranking, batch Gemma reranking, the cross-encoder, the `--evaluate` grader, and the `rag` prompt all read that snippet. `summarize`, `citations`, and `question` look up the full description by id. Per-document reranking sends one prompt per candidate and sleeps 3 seconds between calls. Batch reranking asks for a JSON list of movie ids in one call. The cross-encoder runs locally.

**Generation is one shot.** Each answer command builds a single prompt and prints the model text. `citations` asks for `[1]`, `[2]`, … markers and for the sentence `I don't have enough information` when the documents fall short. The CLI prints that text as returned. Each `question` invocation builds a new prompt from the movies retrieved for that question.

**The pickled index remembers whoever built it.** Keyword commands load stopwords from `data/stopwords.txt`, one word per line. `HybridSearch` builds with the fixed list `a, an, the, of, on, in, to, and`, and only when `cache/index.pkl` is missing. Later BM25 calls load that pickle as-is. Document embeddings are rebuilt when the vector count differs from the movie count. Chunk embeddings are reused whenever both cache files exist. CLIP encodings are recomputed on every image search.

**Image search compares a picture with catalog text.** `clip-ViT-B-32` embeds each `"{title}: {description}"` and the query image, then returns the five highest cosines. Movie rows store title and description. `data/paddington.jpeg` is a query image. The rewrite command sends the image bytes and the text query to Gemma and prints the rewritten query plus `usage_metadata.total_token_count` when the SDK provides it.

## Run locally

Run every command from the repository root. Cache paths, `python-dotenv`, and the keyword CLI's catalog path (`./data/movies.json`) depend on the working directory. Other CLIs resolve `movies.json` from the file location.

```bash
uv sync
```

### Catalog files

`data/*` is gitignored. `data/paddington.jpeg` is already tracked and is the sample query image. The catalog, stopword list, and golden file are not in the repository. Create them locally. The commands below say which file each one opens.

`data/movies.json`:

```json
{
  "movies": [
    {
      "id": 1,
      "title": "Paddington",
      "description": "A bear from Peru finds a home in London."
    }
  ]
}
```

`data/stopwords.txt`, one token per line. Any keyword command opens this file before it runs.

`data/golden_dataset.json`, used only by the evaluation CLI. `relevant_docs` are case-sensitive movie titles:

```json
{
  "test_cases": [
    {
      "query": "bear in london",
      "relevant_docs": ["Paddington"]
    }
  ]
}
```

### Environment

| Variable | Required for |
| --- | --- |
| `GEMINI_API_KEY` | Generation (`rag`, `summarize`, `citations`, `question`), image query rewrite, RRF query edits (`spell`, `rewrite`, `expand`), Gemma rerank (`individual`, `batch`), `--evaluate`, and `cli/test_gemini.py` |

Keyword search, semantic search, weighted search, plain RRF, cross-encoder rerank, CLIP image search, and the golden-file evaluation CLI run without the key.

```bash
# .env at the repository root, or export the variable in the shell
GEMINI_API_KEY=your_key_here
```

`.env` is gitignored.

### Commands

Keyword index and search. `build` has to run once before the other keyword commands, unless a hybrid command has already written `cache/index.pkl`.

```bash
uv run cli/keyword_search_cli.py build
uv run cli/keyword_search_cli.py search "dinosaur"
uv run cli/keyword_search_cli.py bm25search "dinosaur" --limit 10
uv run cli/keyword_search_cli.py tf 1 "dinosaur"
uv run cli/keyword_search_cli.py idf "dinosaur"
uv run cli/keyword_search_cli.py tfidf 1 "dinosaur"
uv run cli/keyword_search_cli.py bm25idf "dinosaur"
uv run cli/keyword_search_cli.py bm25tf 1 "dinosaur" 1.5 0.75
```

`bm25tf` takes optional positional `k1` and `b` after the term. Defaults are `1.5` and `0.75`.

Semantic search. `verify`, `embed_text`, `embedquery`, `chunk`, and `semantic_chunk` run without the catalog. The other semantic commands open `movies.json`. The first command that constructs `all-MiniLM-L6-v2` downloads it. `verify_embeddings`, `search`, `embed_chunks`, and `search_chunked` write `cache/`.

```bash
uv run cli/semantic_search_cli.py verify
uv run cli/semantic_search_cli.py verify_embeddings
uv run cli/semantic_search_cli.py embed_text "a bear in London"
uv run cli/semantic_search_cli.py embedquery "a bear in London"
uv run cli/semantic_search_cli.py search "romantic comedy" --limit 5
uv run cli/semantic_search_cli.py chunk "one two three four" --chunk-size 2 --overlap 0
uv run cli/semantic_search_cli.py semantic_chunk "Sentence one. Sentence two." --max-chunk-size 4 --overlap 0
uv run cli/semantic_search_cli.py embed_chunks
uv run cli/semantic_search_cli.py search_chunked "romantic comedy" --limit 5
```

`chunk` defaults to 200 words and overlap 0. The `semantic_chunk` command defaults to 4 sentences and overlap 0. The chunk index used by search is built with overlap 1.

Hybrid search:

```bash
uv run cli/hybrid_search_cli.py weighted-search "dinosaur movies" --alpha 0.5 --limit 5
uv run cli/hybrid_search_cli.py rrf-search "dinosaur movies" -k 60 --limit 5
uv run cli/hybrid_search_cli.py normalize 2 4 6
```

`normalize` min-max scales the numbers you pass and prints `* {value:.4f}` on each line. A flat list prints `* 1.0000` for every value.

Query edits and rerank run on `rrf-search` only. `spell`, `rewrite`, and `expand` replace the query before retrieval and need `GEMINI_API_KEY`. `spell` is prompted to fix high-confidence typos and leave everything else unchanged. `rewrite` is prompted for a shorter, more specific movie query. `expand` appends the model's extra terms to the original string.

```bash
uv run cli/hybrid_search_cli.py rrf-search "dinsoar" --enhance spell
uv run cli/hybrid_search_cli.py rrf-search "action" --enhance rewrite
uv run cli/hybrid_search_cli.py rrf-search "action" --enhance expand
uv run cli/hybrid_search_cli.py rrf-search "action" --rerank-method individual
uv run cli/hybrid_search_cli.py rrf-search "action" --rerank-method batch
uv run cli/hybrid_search_cli.py rrf-search "action" --rerank-method cross_encoder
uv run cli/hybrid_search_cli.py rrf-search "action" --debug
uv run cli/hybrid_search_cli.py rrf-search "action" --evaluate
```

`--debug` prints the query before and after editing, RRF rows, and rerank scores. `--evaluate` asks Gemma to grade each printed result from 0 to 3 and prints those grades. It uses the same key as generation. It is separate from `evaluation_cli.py`.

Evaluation, generation, and image commands:

```bash
uv run cli/evaluation_cli.py --limit 5

uv run cli/augmented_generation_cli.py rag "dinosaur movies"
uv run cli/augmented_generation_cli.py summarize "dinosaur movies" --limit 5
uv run cli/augmented_generation_cli.py citations "dinosaur movies" --limit 5
uv run cli/augmented_generation_cli.py question "What dinosaur movies do you have?" --limit 5

uv run cli/describe_image_cli.py --image data/paddington.jpeg --query "bear movie for kids"
uv run cli/multimodal_search_cli.py verify_image_embedding data/paddington.jpeg
uv run cli/multimodal_search_cli.py image_search data/paddington.jpeg
```

`rag` always retrieves five movies with RRF `k = 60`. The other generation commands default `--limit` to 5 and use the same `k`. `image_search` prints up to five rows. The first CLIP command downloads `clip-ViT-B-32`. The first cross-encoder command downloads `cross-encoder/ms-marco-TinyBERT-L2-v2`.

The interface is these scripts. Each one prints to stdout and exits.

## Tests

The only executable check in the tree is `cli/test_gemini.py`. The project has no `tests/` directory and no test runner in `pyproject.toml`.

```bash
uv run cli/test_gemini.py
```

The script loads `GEMINI_API_KEY`, sends one fixed prompt to `gemma-3-27b-it`, and prints the reply, `prompt_token_count`, and `candidates_token_count`. It raises at startup when the key is missing.

That call covers live generation and those two token-count fields. Tokenization, both IDF formulas, BM25, sentence chunking, cosine similarity, fusion, reranking, and the evaluation arithmetic have no automated tests.

Retrieval scoring against a golden file is a manual CLI, documented in the next section.

## Results / Evaluation

Measured scores, latency traces, and cost figures are not in the repository. `evaluation_cli.py` prints per-query retrieval metrics to stdout. It leaves macro averages, generation quality, latency, and cost for a later run. Fill the table from a real catalog and a real golden file, and leave a cell as `TODO: measure` until that run exists.

| Metric | Value | How this repo defines it |
| --- | --- | --- |
| Precision@k | TODO: measure | Title hits in the top k, divided by the requested k. The denominator stays k when fewer rows come back. |
| Recall@k | TODO: measure | Title hits divided by the number of unique titles in `relevant_docs`. |
| F1@k | TODO: measure | Harmonic mean of the precision and recall above, or 0 when both are 0. |
| Hit rate@k | TODO: measure | Share of queries with at least one title hit in the top k. The CLI prints the retrieved and relevant titles, which is enough to count this rate by hand. |
| Answer faithfulness | TODO: measure | A claim in the answer is supported by the full description of a retrieved movie. The CLIs print the answer and leave this judgment open. |
| Latency p50 | TODO: measure | Wall time of a warm query. No timer is recorded. |
| Latency p95 | TODO: measure | Wall time of a warm query. No timer is recorded. |
| Cost per query | TODO: measure | Gemma tokens for that command, priced on the current Google AI rate. Local BM25, MiniLM, CLIP, and the cross-encoder add no API charge. |

What the evaluation CLI does today:

```bash
uv run cli/evaluation_cli.py --limit 5
```

For each object in `test_cases` it runs `HybridSearch.rrf_search(query, 60, limit)`, keeps `limit` rows, and counts a hit when the movie title is a case-sensitive match for an entry in `relevant_docs`. It prints precision, recall, F1, the retrieved titles, and the relevant titles. The evaluator calls plain RRF. BM25-only and semantic-only numbers come from `keyword_search_cli.py bm25search` and `semantic_search_cli.py`.

`--evaluate` on `rrf-search` is a second grader. Gemma assigns each displayed result an integer from 0 to 3 and the CLI prints the grades. The grades score how relevant each retrieved movie is to the query. The CLI prints one grade per movie. Answer faithfulness is the separate row in the table above.

`citations` is the generation command to use for a faithfulness check: the prompt contains full descriptions and asks the model to cite them or to say `I don't have enough information`. `summarize` and `question` also pass full descriptions. The `rag` prompt contains the 100-character snippet.

## Roadmap

- Add a small tracked catalog, `stopwords.txt`, and golden file so a fresh clone can run, and build the inverted index from one stopword list.
- Rebuild `cache/chunk_embeddings.npy` and `cache/index.pkl` when the catalog changes, and write CLIP text embeddings to disk the way MiniLM embeddings are cached.
- Pass full descriptions into the `rag` prompt and the rerankers. `summarize`, `citations`, and `question` already look up the full text.
- Extend `evaluation_cli.py` to print macro-averaged precision, recall, F1, and hit rate for BM25, chunked semantic search, and RRF on the same golden queries.
- Add unit tests for stemming and stopwords, both IDF formulas, BM25 length normalization, sentence chunking, cosine similarity, and the RRF sum, using a few movies in memory.
- Send the query printed by `describe_image_cli.py` into hybrid search or CLIP search.
- Read `usage_metadata` on every Gemma call and print token counts. `describe_image_cli.py` and `test_gemini.py` already read that object.
- Score BM25 from the postings of the query terms. The index already stores those postings, and `bm25_search` currently visits every movie.

## Layout

```
cli/
  keyword_search_cli.py          # inverted index, TF-IDF inspection, BM25
  semantic_search_cli.py         # document and chunk embeddings, cosine search
  hybrid_search_cli.py           # weighted fusion, RRF, query edits, rerank
  evaluation_cli.py              # precision, recall, F1 against a golden file
  augmented_generation_cli.py    # rag, summarize, citations, question
  describe_image_cli.py          # image + text query rewrite
  multimodal_search_cli.py       # CLIP image-to-text search
  test_gemini.py                 # one live generation call
  inverted_index.py
  helpers.py
  lib/
    semantic_search.py
    hybrid_search.py
    multimodal_search.py
    search_utils.py                # empty file, unused
data/
  paddington.jpeg                # tracked sample image
pyproject.toml
uv.lock
```
