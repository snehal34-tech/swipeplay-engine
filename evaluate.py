import json
from pathlib import Path
import sys
import time

from dotenv import load_dotenv

from generator import check_duplicate, generate_baseline, generate_improved, run_critic

load_dotenv()

SLOT_DELAY_SEC = 10  # Raise to 15 if you still see frequent 429 waits

TEST_SLOTS = [
    ("Cricket & IPL", "rapid_trivia", 1),
    ("Cricket & IPL", "rapid_trivia", 1),
    ("Cricket & IPL", "two_truths_one_lie", 2),
    ("Bollywood & Pop Culture", "emoji_decoder", 1),
    ("Bollywood & Pop Culture", "emoji_decoder", 1),
    ("Bollywood & Pop Culture", "rapid_trivia", 2),
    ("Tech & Startups", "rapid_trivia", 2),
    ("Tech & Startups", "two_truths_one_lie", 2),
    ("Logic & Riddles", "logic_riddle", 1),
    ("Logic & Riddles", "logic_riddle", 2),
    ("Indian History & GK", "rapid_trivia", 2),
    ("Science & Space", "two_truths_one_lie", 3),
]


def evaluate_pipeline(mode: str, slots: list[tuple[str, str, int]]) -> dict:
    seen_prompts: list[str] = []
    seen_answers: list[str] = []
    schema_ok = 0
    dups = 0
    critic_pass = 0
    scores: list[int] = []
    latencies: list[int] = []

    print(f"\n--- Running {mode.upper()} across {len(slots)} test slots ---")
    for i, (topic, fmt, diff) in enumerate(slots, 1):
        if mode == "baseline":
            res = generate_baseline(topic, fmt, diff)
        else:
            res = generate_improved(topic, fmt, diff, seen_prompts, seen_answers)

        latencies.append(res.meta["latency_ms"])

        if res.card is not None:
            schema_ok += 1
            ans = res.card.options[res.card.correct_index]
            is_dup, _, _ = check_duplicate(
                res.card.prompt, res.card.options, ans, seen_prompts, seen_answers
            )
            if is_dup:
                dups += 1

            if mode == "baseline":
                verdict = run_critic(res.card)
                passed = (
                    verdict.is_valid
                    and verdict.has_single_unambiguous_answer
                    and verdict.is_factually_confident
                    and verdict.quality_score >= 4
                )
                score = verdict.quality_score
            else:
                passed = bool(res.meta["critic_passed"])
                score = res.meta["quality_score"]

            if passed:
                critic_pass += 1
            if score is not None:
                scores.append(score)

            seen_prompts.append(f"{res.card.prompt} {' '.join(res.card.options)}")
            seen_answers.append(ans.strip().lower())
            status = (
                f"OK | score={score}/5 | dup={is_dup} | "
                f"retries={res.meta['attempts'] - 1} | {res.meta['latency_ms']}ms"
            )
        else:
            status = f"FAILED ({res.meta['error'][:60]})"

        print(f"  [{i:02d}/{len(slots)}] {topic} ({fmt}): {status}")

        if i < len(slots):
            time.sleep(SLOT_DELAY_SEC)

    n = len(slots)
    return {
        "pipeline": mode.capitalize(),
        "schema_valid_pct": round((schema_ok / n) * 100, 1),
        "duplicate_rate_pct": round((dups / schema_ok) * 100, 1) if schema_ok else 0.0,
        "critic_pass_pct": round((critic_pass / n) * 100, 1),
        "avg_quality_score": round(sum(scores) / len(scores), 2) if scores else 0.0,
        "avg_latency_sec": round((sum(latencies) / n) / 1000, 2),
    }


if __name__ == "__main__":
    count = int(sys.argv[1]) if len(sys.argv) > 1 else len(TEST_SLOTS)
    slots = TEST_SLOTS[:count]

    baseline_summary = evaluate_pipeline("baseline", slots)
    print("\nCooling down 15s before IMPROVED run...")
    time.sleep(15)
    improved_summary = evaluate_pipeline("improved", slots)

    output = {"slots_tested": len(slots), "summary": [baseline_summary, improved_summary]}
    Path("eval_results.json").write_text(json.dumps(output, indent=2), encoding="utf-8")

    print("\n=== FINAL BENCHMARK ===")
    for row in output["summary"]:
        print(row)
    print("\nSaved to eval_results.json (now visible inside the Brain & Metrics tab!).")