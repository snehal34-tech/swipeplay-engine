from dataclasses import dataclass
import json
import os
import random
import re
import time

from openai import APIConnectionError, InternalServerError, OpenAI, RateLimitError
from pydantic import ValidationError
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from schema import CriticVerdict, GameCard

FORMAT_GUIDES = {
    "rapid_trivia": (
        "Ask one crisp, surprising trivia question with 4 distinct options "
        "and 1 undeniably correct answer. Avoid cliché beginner questions."
    ),
    "two_truths_one_lie": (
        "Write a short intro prompt asking the user to spot the FALSE statement. "
        "Provide exactly 3 plausible statements as options: 2 true facts and 1 subtle lie. "
        "correct_index MUST point to the LIE."
    ),
    "emoji_decoder": (
        "Give a clever sequence of 3 to 6 emojis representing a famous movie, event, "
        "company, or concept inside the topic. Provide 4 distinct guesses as options."
    ),
    "logic_riddle": (
        "Write a short, clever 1-to-2 sentence brain teaser or lateral-thinking puzzle "
        "lightly themed around the topic, with 4 distinct options and 1 unambiguous answer."
    ),
}

RIDDLE_ANGLES = [
    "time, clocks, or calendars",
    "numbers, math tricks, or ages",
    "nature, weather, or shadows",
    "travel, maps, or directions",
    "everyday household objects (NOT a keyboard)",
    "wordplay or spelling",
    "food, cooking, or kitchen logic",
]


@dataclass
class GenerationResult:
    card: GameCard | None
    meta: dict


def _get_client() -> tuple[OpenAI, str]:
    api_key = os.getenv("LLM_API_KEY", "").strip()
    base_url = os.getenv("LLM_BASE_URL", "").strip() or None
    model = os.getenv("LLM_MODEL", "").strip()
    if not api_key or not model:
        raise RuntimeError(
            "Missing LLM_API_KEY or LLM_MODEL. Set them in .env or Streamlit Secrets."
        )
    # max_retries=0 so our backoff handler controls rate-limit waits cleanly
    client = OpenAI(api_key=api_key, base_url=base_url, max_retries=0)
    return client, model


def _extract_json_text(raw: str) -> str:
    text = raw.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.DOTALL)
    if fence_match:
        return fence_match.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


def _parse_retry_wait(err: Exception, default_wait: float) -> float:
    resp = getattr(err, "response", None)
    if resp is not None:
        retry_after = resp.headers.get("retry-after")
        if retry_after:
            try:
                return max(2.0, min(65.0, float(retry_after)))
            except ValueError:
                pass
    match = re.search(r"retry\s+in\s+([\d.]+)s", str(err), flags=re.IGNORECASE)
    if match:
        return max(2.0, min(65.0, float(match.group(1)) + 1.0))
    return default_wait


def check_duplicate(
    prompt: str,
    options: list[str],
    answer_text: str,
    seen_prompts: list[str],
    seen_answers: list[str],
    similarity_threshold: float = 0.55,
) -> tuple[bool, float, str]:
    """Blocks exact repeated answers and near-duplicate question wording (TF-IDF cosine)."""
    clean_ans = answer_text.strip().lower()
    if clean_ans in seen_answers:
        return True, 1.0, f"Exact answer '{answer_text}' was already used."

    if not seen_prompts:
        return False, 0.0, ""

    candidate = f"{prompt} {' '.join(options)}"
    try:
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        matrix = vectorizer.fit_transform([candidate] + seen_prompts)
        sims = cosine_similarity(matrix[0:1], matrix[1:]).flatten()
        max_sim = float(sims.max()) if len(sims) else 0.0
    except ValueError:
        return False, 0.0, ""

    if max_sim >= similarity_threshold:
        return True, round(max_sim, 2), f"Too similar to a previous card (similarity {max_sim:.2f})."
    return False, round(max_sim, 2), ""


def _call_llm(
    client: OpenAI,
    model: str,
    system_msg: str,
    user_msg: str,
    temperature: float,
    wait_log: list[float] | None = None,
    max_retries: int = 5,
) -> str:
    backoffs = [8, 15, 25, 35, 50]
    for attempt in range(max_retries + 1):
        try:
            resp = client.chat.completions.create(
                model=model,
                temperature=temperature,
                messages=[
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": user_msg},
                ],
            )
            return resp.choices[0].message.content or ""
        except (RateLimitError, APIConnectionError, InternalServerError) as exc:
            if attempt >= max_retries:
                raise
            default_wait = backoffs[min(attempt, len(backoffs) - 1)]
            wait_sec = _parse_retry_wait(exc, default_wait)
            print(
                f"    [API {type(exc).__name__}] Waiting {wait_sec:.0f}s "
                f"before retry ({attempt + 1}/{max_retries})..."
            )
            if wait_log is not None:
                wait_log.append(wait_sec)
            time.sleep(wait_sec)
    return ""


def run_critic(card: GameCard, wait_log: list[float] | None = None) -> CriticVerdict:
    """Independent LLM judge scoring accuracy, uniqueness, clarity, and fun factor."""
    client, model = _get_client()
    system_msg = (
        "You are a strict quiz and micro-game editor. Evaluate the candidate game card harshly. "
        "Return ONLY valid JSON matching this schema: "
        '{"is_valid": bool, "has_single_unambiguous_answer": bool, '
        '"is_factually_confident": bool, "is_fun_and_fresh": bool, '
        '"quality_score": int (1-5), "critique_reason": str}. '
        "Score 4 or 5 only if the card is genuinely fun, culturally accurate, and has zero ambiguity."
    )
    user_msg = f"Candidate Game Card:\n{card.model_dump_json(indent=2)}"
    raw = _call_llm(client, model, system_msg, user_msg, temperature=0.0, wait_log=wait_log)
    try:
        parsed = json.loads(_extract_json_text(raw))
        return CriticVerdict.model_validate(parsed)
    except Exception as exc:
        return CriticVerdict(
            is_valid=False,
            has_single_unambiguous_answer=False,
            is_factually_confident=False,
            is_fun_and_fresh=False,
            quality_score=2,
            critique_reason=f"Critic JSON parse failed: {exc}",
        )


def generate_baseline(topic: str, game_format: str, difficulty: int) -> GenerationResult:
    """Single-pass naive generation with no history, no retry, and no critic."""
    start = time.time()
    wait_log: list[float] = []
    client, model = _get_client()

    system_msg = "You generate short mobile trivia and micro-games. Reply with JSON."
    user_msg = (
        f"Make a difficulty {difficulty}/3 {game_format} card about '{topic}'. "
        "Include fields: format, topic, difficulty, prompt, options, correct_index, hint, explanation."
    )

    card = None
    error = ""
    try:
        raw = _call_llm(client, model, system_msg, user_msg, temperature=0.9, wait_log=wait_log)
        data = json.loads(_extract_json_text(raw))
        card = GameCard.model_validate(data)
    except Exception as exc:
        error = str(exc)

    net_ms = max(0, int((time.time() - start - sum(wait_log)) * 1000))
    return GenerationResult(
        card=card,
        meta={
            "mode": "baseline",
            "attempts": 1,
            "schema_valid": card is not None,
            "duplicates_caught": 0,
            "critic_rejections": 0,
            "critic_passed": None,
            "quality_score": None,
            "latency_ms": net_ms,
            "error": error,
        },
    )


def generate_improved(
    topic: str,
    game_format: str,
    difficulty: int,
    seen_prompts: list[str],
    seen_answers: list[str],
    max_attempts: int = 3,
) -> GenerationResult:
    """Schema-enforced, deduplicated, critic-verified generator with targeted retry feedback."""
    start = time.time()
    wait_log: list[float] = []
    client, model = _get_client()

    difficulty_label = {1: "Easy & breezy", 2: "Medium / clever", 3: "Hard / niche"}[difficulty]
    expected_options = 3 if game_format == "two_truths_one_lie" else 4
    format_guide = FORMAT_GUIDES[game_format]

    system_msg = (
        "You are an expert game designer for an Indian consumer trivia & puzzle app. "
        "Return ONLY raw JSON (no markdown, no commentary) matching these exact keys:\n"
        f'- "format": "{game_format}"\n'
        f'- "topic": "{topic}"\n'
        f'- "difficulty": {difficulty}\n'
        '- "prompt": string\n'
        f'- "options": list of exactly {expected_options} unique strings\n'
        f'- "correct_index": integer from 0 to {expected_options - 1}\n'
        '- "hint": helpful clue that does NOT contain the exact answer word\n'
        '- "explanation": punchy 1-sentence fun fact explaining the answer'
    )

    rejected_answers: list[str] = []
    feedback_history = ""
    duplicates_caught = 0
    critic_rejections = 0
    best_card: GameCard | None = None
    best_verdict: CriticVerdict | None = None
    last_error = ""

    for attempt in range(1, max_attempts + 1):
        all_blocked = list(dict.fromkeys(seen_answers[-15:] + rejected_answers))
        blocked_text = ", ".join(all_blocked) if all_blocked else "none yet"

        angle_line = ""
        if game_format == "logic_riddle":
            angle_line = f"Theme angle to use: {random.choice(RIDDLE_ANGLES)}\n"

        user_msg = (
            f"Topic: {topic}\n"
            f"Format: {game_format} — {format_guide}\n"
            f"Difficulty: {difficulty}/3 ({difficulty_label})\n"
            f"{angle_line}"
            f"BANNED answers (strictly do NOT use these or close variants): {blocked_text}\n"
        )
        if feedback_history:
            user_msg += f"\nFix this issue from your previous draft:\n{feedback_history}\n"

        temp = min(1.0, 0.75 + 0.1 * (attempt - 1))
        raw = _call_llm(client, model, system_msg, user_msg, temperature=temp, wait_log=wait_log)

        # Gate 1: Strict JSON & Pydantic schema validation
        try:
            data = json.loads(_extract_json_text(raw))
            card = GameCard.model_validate(data)
        except (json.JSONDecodeError, ValidationError) as exc:
            last_error = str(exc)
            feedback_history = f"Schema/format error: {exc}"
            continue

        # Gate 2: Duplicate detection
        answer_text = card.options[card.correct_index]
        is_dup, sim_score, dup_reason = check_duplicate(
            card.prompt, card.options, answer_text, seen_prompts, seen_answers
        )
        if is_dup:
            duplicates_caught += 1
            rejected_answers.append(answer_text.strip().lower())
            last_error = dup_reason
            feedback_history = (
                f"Duplicate detected ({dup_reason}). Invent a completely different concept and answer."
            )
            continue

        # Gate 3: Independent Critic check
        verdict = run_critic(card, wait_log=wait_log)
        if best_verdict is None or verdict.quality_score > best_verdict.quality_score:
            best_card = card
            best_verdict = verdict

        passed_critic = (
            verdict.is_valid
            and verdict.has_single_unambiguous_answer
            and verdict.is_factually_confident
            and verdict.quality_score >= 4
        )
        if passed_critic:
            net_ms = max(0, int((time.time() - start - sum(wait_log)) * 1000))
            return GenerationResult(
                card=card,
                meta={
                    "mode": "improved",
                    "attempts": attempt,
                    "schema_valid": True,
                    "duplicates_caught": duplicates_caught,
                    "critic_rejections": critic_rejections,
                    "critic_passed": True,
                    "quality_score": verdict.quality_score,
                    "max_similarity": sim_score,
                    "latency_ms": net_ms,
                    "error": "",
                },
            )
        else:
            critic_rejections += 1
            rejected_answers.append(answer_text.strip().lower())
            last_error = verdict.critique_reason
            feedback_history = (
                f"Critic rejected (score {verdict.quality_score}/5): {verdict.critique_reason}"
            )

    net_ms = max(0, int((time.time() - start - sum(wait_log)) * 1000))
    return GenerationResult(
        card=best_card,
        meta={
            "mode": "improved",
            "attempts": max_attempts,
            "schema_valid": best_card is not None,
            "duplicates_caught": duplicates_caught,
            "critic_rejections": critic_rejections,
            "critic_passed": False,
            "quality_score": best_verdict.quality_score if best_verdict else None,
            "latency_ms": net_ms,
            "error": last_error,
        },
    )