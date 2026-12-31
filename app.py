import csv
import json
import os
from pathlib import Path
import time

from dotenv import load_dotenv
import pandas as pd
import streamlit as st

from generator import generate_baseline, generate_improved
from profiler import InterestProfiler

load_dotenv()

# Load secrets automatically when deployed on Streamlit Community Cloud
try:
    for key in ("LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL"):
        if key in st.secrets and not os.getenv(key):
            os.environ[key] = str(st.secrets[key])
except Exception:
    pass

EVENTS_FILE = Path("user_events.csv")
EVAL_FILE = Path("eval_results.json")

FORMAT_LABELS = {
    "rapid_trivia": "Rapid Trivia",
    "two_truths_one_lie": "2 Truths & 1 Lie",
    "emoji_decoder": "Emoji Decoder",
    "logic_riddle": "Logic Riddle",
}


def append_event_csv(event: dict):
    file_exists = EVENTS_FILE.exists()
    with open(EVENTS_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(event.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(event)


def load_new_card(pipeline_mode: str):
    profiler: InterestProfiler = st.session_state.profiler
    topic, game_format, difficulty = profiler.choose_next()

    with st.spinner("Crafting your next card..."):
        if pipeline_mode == "improved":
            result = generate_improved(
                topic,
                game_format,
                difficulty,
                profiler.seen_prompts,
                profiler.seen_answers,
            )
        else:
            result = generate_baseline(topic, game_format, difficulty)

    st.session_state.current_result = result
    st.session_state.current_topic = topic
    st.session_state.current_format = game_format
    st.session_state.current_difficulty = difficulty
    st.session_state.answered = False
    st.session_state.chosen_index = None
    st.session_state.liked_current = False
    st.session_state.card_start_time = time.time()

    if result.card:
        profiler.remember_card(
            result.card.prompt,
            result.card.options[result.card.correct_index],
            result.card.options,
        )
        st.session_state.total_dups_caught += result.meta.get("duplicates_caught", 0)
        st.session_state.total_critic_retries += result.meta.get("critic_rejections", 0)


st.set_page_config(page_title="SwipePlay AI Engine", page_icon="🎮", layout="centered")

st.markdown(
    """
    <style>
    .game-card {
        background: linear-gradient(145deg, #0f172a, #1e293b);
        color: #f8fafc;
        padding: 1.5rem 1.75rem;
        border-radius: 18px;
        border: 1px solid #334155;
        margin-bottom: 1rem;
        box-shadow: 0 10px 24px rgba(0, 0, 0, 0.22);
    }
    .badge {
        display: inline-block;
        background: #334155;
        color: #e2e8f0;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-right: 0.4rem;
        margin-bottom: 0.75rem;
    }
    .badge-accent {
        background: #4f46e5;
        color: #ffffff;
    }
    .prompt-text {
        font-size: 1.25rem;
        line-height: 1.45;
        font-weight: 600;
        margin-top: 0.35rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

if not os.getenv("LLM_API_KEY") or not os.getenv("LLM_MODEL"):
    st.error("Missing LLM_API_KEY or LLM_MODEL in .env or Streamlit Secrets.")
    st.stop()

# Initialize session state once
if "profiler" not in st.session_state:
    st.session_state.profiler = InterestProfiler()
    st.session_state.total_dups_caught = 0
    st.session_state.total_critic_retries = 0
    st.session_state.current_result = None
    st.session_state.answered = False
    st.session_state.chosen_index = None
    st.session_state.liked_current = False
    st.session_state.card_start_time = time.time()

with st.sidebar:
    st.header("Engine Controls")
    mode_label = st.radio(
        "Generation Pipeline",
        ["Improved (Dedup + Critic)", "Baseline (Single-Pass)"],
        index=0,
    )
    pipeline_mode = "improved" if mode_label.startswith("Improved") else "baseline"

    prof: InterestProfiler = st.session_state.profiler
    st.metric("Current Difficulty", f"Level {prof.difficulty} / 3")
    st.metric("Win Streak", f"{prof.correct_streak}")

    if st.button("Reset Profile & Restart", use_container_width=True):
        st.session_state.profiler = InterestProfiler()
        st.session_state.total_dups_caught = 0
        st.session_state.total_critic_retries = 0
        st.session_state.current_result = None
        st.rerun()

st.title("SwipePlay AI")
st.caption("Adaptive micro-game & trivia feed powered by real-time personalization and LLM evaluation.")

tab_play, tab_stats = st.tabs(["Play Feed", "Brain & Metrics"])

with tab_play:
    if st.session_state.current_result is None:
        load_new_card(pipeline_mode)

    result = st.session_state.current_result
    card = result.card
    meta = result.meta

    if card is None:
        st.warning(f"Baseline mode returned an invalid card! Error: {meta.get('error')}")
        if st.button("Try Next Card", type="primary", use_container_width=True):
            load_new_card(pipeline_mode)
            st.rerun()
    else:
        fmt_label = FORMAT_LABELS.get(card.format, card.format)
        st.markdown(
            f"""
            <div class="game-card">
              <span class="badge badge-accent">{fmt_label}</span>
              <span class="badge">{card.topic}</span>
              <span class="badge">Lvl {card.difficulty}</span>
              <div class="prompt-text">{card.prompt}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Tiny live diagnostic line for recruiters watching the demo
        st.caption(
            f"Pipeline: **{meta['mode']}** · Attempts: {meta['attempts']} · "
            f"Critic Score: {meta.get('quality_score') or '—'}/5 · Latency: {meta['latency_ms']} ms"
        )

        if not st.session_state.answered:
            with st.expander("Need a hint?"):
                st.write(card.hint)

            for idx, option_text in enumerate(card.options):
                if st.button(option_text, key=f"opt_{idx}_{id(result)}", use_container_width=True):
                    elapsed = time.time() - st.session_state.card_start_time
                    st.session_state.chosen_index = idx
                    st.session_state.answered = True
                    action = "correct" if idx == card.correct_index else "wrong"
                    event = prof.record_action(
                        st.session_state.current_topic,
                        st.session_state.current_format,
                        action,
                        elapsed,
                        pipeline_mode,
                    )
                    append_event_csv(event)
                    st.rerun()

            st.divider()
            if st.button("Skip / Next Swipe →", use_container_width=True):
                elapsed = time.time() - st.session_state.card_start_time
                event = prof.record_action(
                    st.session_state.current_topic,
                    st.session_state.current_format,
                    "skip",
                    elapsed,
                    pipeline_mode,
                )
                append_event_csv(event)
                load_new_card(pipeline_mode)
                st.rerun()
        else:
            is_right = st.session_state.chosen_index == card.correct_index
            if is_right:
                st.success(f"Spot on! {card.explanation}")
            else:
                correct_ans = card.options[card.correct_index]
                st.error(f"Not quite — the answer is **{correct_ans}**. {card.explanation}")

            col1, col2 = st.columns([1, 2])
            with col1:
                if st.button(
                    "❤️ More like this" if not st.session_state.liked_current else "Liked!",
                    disabled=st.session_state.liked_current,
                    use_container_width=True,
                ):
                    event = prof.record_action(
                        st.session_state.current_topic,
                        st.session_state.current_format,
                        "like",
                        0.0,
                        pipeline_mode,
                    )
                    append_event_csv(event)
                    st.session_state.liked_current = True
                    st.rerun()
            with col2:
                if st.button("Next Card →", type="primary", use_container_width=True):
                    load_new_card(pipeline_mode)
                    st.rerun()

with tab_stats:
    summary = prof.stats_summary()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Cards Seen", summary["total_cards"])
    c2.metric("Accuracy", f"{summary['accuracy_pct']}%")
    c3.metric("Dups Blocked", st.session_state.total_dups_caught)
    c4.metric("Critic Retries", st.session_state.total_critic_retries)

    st.subheader("Live Topic Interest Weights")
    topic_df = pd.DataFrame(
        {"Weight": prof.topic_scores.values()},
        index=list(prof.topic_scores.keys()),
    )
    st.bar_chart(topic_df)

    st.subheader("Format Preference Weights")
    fmt_df = pd.DataFrame(
        {"Weight": prof.format_scores.values()},
        index=[FORMAT_LABELS[k] for k in prof.format_scores.keys()],
    )
    st.bar_chart(fmt_df)

    if EVAL_FILE.exists():
        st.subheader("Offline Evaluation Benchmark (evaluate.py)")
        eval_data = json.loads(EVAL_FILE.read_text(encoding="utf-8"))
        st.dataframe(pd.DataFrame(eval_data["summary"]), use_container_width=True)

    if prof.events:
        st.subheader("Session Interaction Log")
        ev_df = pd.DataFrame(prof.events)
        st.dataframe(ev_df, use_container_width=True)
        st.download_button(
            "Download Session CSV",
            ev_df.to_csv(index=False).encode("utf-8"),
            file_name="swipeplay_session.csv",
            mime="text/csv",
        )