# SwipePlay AI — Adaptive Micro-Game & Trivia Engine

A swipe-based mobile-style game feed built for consumer AI trivia & puzzles. Instead of static single-pass prompting, SwipePlay adapts to implicit user behavior in real time (skips, swipe speed, win streaks, likes) and validates every AI-generated card before it reaches the player.

- **Live Demo:** https://snehal34-tech-swipeplay-engine-app-gxguhr.streamlit.app/

## Architecture

- **`schema.py`** — Strict Pydantic blueprint enforcing format-specific option counts, unique options, valid answer indices, and spoiler-free hints.
- **`profiler.py`** — Epsilon-greedy (75% personalized / 25% exploration) interest tracker scoring topics & formats from fast skips (<3s), plays, likes, and streak-based difficulty auto-calibration (Levels 1–3).
- **`generator.py`** — Side-by-side **Baseline** vs. **Improved** pipelines. Improved adds seed-angle injection, exact-answer + TF-IDF cosine similarity deduplication (`threshold=0.55`), an independent LLM-as-a-Judge critic (`score >= 4/5`), targeted retry feedback, and exponential backoff on API `429`/`500` errors.
- **`evaluate.py`** — Reproducible 12-slot benchmark evaluating both pipelines on the exact same rubric (including repeated topic/format slots to stress-test deduplication).
- **`app.py`** — Streamlit play feed + live **Brain & Metrics** dashboard with CSV interaction logging for real-user testing.

## Benchmark Results (Baseline vs. Improved, n = 12 Slots)

Model: `gemini-3.5-flash-lite` via Google AI Studio OpenAI-compatible endpoint.

| Metric | Baseline (Single-Pass) | Improved (Dedup + Critic) | Delta |
| :--- | :---: | :---: | :---: |
| Schema Valid Rate | 83.3% (10/12) | **100.0% (12/12)** | +16.7 pts |
| Duplicate Rate | 10.0% (1/10 valid) | **0.0% (0/12)** | -10.0 pts |
| Critic Pass Rate (≥ 4/5) | 50.0% (6/12) | **83.3% (10/12)** | +33.3 pts |
| Avg Quality (valid cards) | 3.90 / 5 | **4.42 / 5** | +0.52 pts |
| Effective Avg Quality (all 12 slots) | 3.25 / 5 | **4.42 / 5** | +1.17 pts |
| Avg Latency | **2.57 s** | 9.42 s | +6.85 s |

### Latency & Failure-Mode Notes
- Improved's `9.42s` mean includes 7 targeted retries across 5 slots plus one transient 8s API `InternalServerError` retry wait on slot 10 (`8.75s` excluding that backoff; **`6.03s`** mean on 0-retry cards).
- Baseline failed validation twice (malformed JSON syntax on `two_truths_one_lie` and invalid `format` enum on `logic_riddle`).
- The only two Improved cards scoring below `4/5` were `emoji_decoder` (`1/5`) and `logic_riddle` (`3/5`), which gracefully fell back to the highest-scoring valid draft instead of breaking the UI.

## Next Production Improvements
1. **Background card pre-fetching:** Buffer the next 2–3 cards asynchronously to cut perceived wait time near zero.
2. **Format-specific few-shot prompts:** Add curated examples for `emoji_decoder` and `logic_riddle` to lift critic pass rate above 95%.
3. **Dense embedding deduplication:** Swap TF-IDF for lightweight embeddings to catch paraphrased trivia with synonymous phrasing.

## Run Locally

```bash
git clone [https://github.com/YOUR-USERNAME/swipeplay-engine.git](https://github.com/YOUR-USERNAME/swipeplay-engine.git)
cd swipeplay-engine
python -m venv venv
venv\Scripts\activate      # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt