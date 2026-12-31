from dataclasses import dataclass, field
import random
import time

TOPICS = [
    "Cricket & IPL",
    "Bollywood & Pop Culture",
    "Tech & Startups",
    "Indian History & GK",
    "Logic & Riddles",
    "Science & Space",
]

FORMATS = [
    "rapid_trivia",
    "two_truths_one_lie",
    "emoji_decoder",
    "logic_riddle",
]


@dataclass
class InterestProfiler:
    topic_scores: dict[str, float] = field(
        default_factory=lambda: {t: 2.0 for t in TOPICS}
    )
    format_scores: dict[str, float] = field(
        default_factory=lambda: {f: 2.0 for f in FORMATS}
    )
    difficulty: int = 1
    correct_streak: int = 0
    wrong_streak: int = 0
    epsilon: float = 0.25  # 25% exploration, 75% personalization

    seen_prompts: list[str] = field(default_factory=list)
    seen_answers: list[str] = field(default_factory=list)
    events: list[dict] = field(default_factory=list)

    def _clamp(self, value: float) -> float:
        return round(max(0.2, min(10.0, value)), 2)

    def choose_next(self) -> tuple[str, str, int]:
        """Choose the next (topic, game_format, difficulty) using epsilon-greedy sampling."""
        if random.random() < self.epsilon:
            topic = random.choice(TOPICS)
            game_format = random.choice(FORMATS)
        else:
            topic = random.choices(
                TOPICS,
                weights=[self.topic_scores[t] for t in TOPICS],
                k=1,
            )[0]
            game_format = random.choices(
                FORMATS,
                weights=[self.format_scores[f] for f in FORMATS],
                k=1,
            )[0]
        return topic, game_format, self.difficulty

    def remember_card(self, prompt: str, answer_text: str, options: list[str]):
        fingerprint = f"{prompt} {' '.join(options)}"
        self.seen_prompts.append(fingerprint)
        self.seen_answers.append(answer_text.strip().lower())

    def record_action(
        self,
        topic: str,
        game_format: str,
        action: str,
        time_spent_sec: float,
        pipeline_mode: str,
    ) -> dict:
        """
        action must be one of: 'correct', 'wrong', 'skip', 'like'
        """
        if action == "skip":
            if time_spent_sec < 3.0:
                resolved_action = "fast_skip"
                self.topic_scores[topic] = self._clamp(self.topic_scores[topic] - 1.5)
                self.format_scores[game_format] = self._clamp(
                    self.format_scores[game_format] - 0.4
                )
            else:
                resolved_action = "skip"
                self.topic_scores[topic] = self._clamp(self.topic_scores[topic] - 0.5)
                self.format_scores[game_format] = self._clamp(
                    self.format_scores[game_format] - 0.2
                )
        elif action == "wrong":
            resolved_action = "wrong"
            self.topic_scores[topic] = self._clamp(self.topic_scores[topic] + 0.5)
            self.correct_streak = 0
            self.wrong_streak += 1
            if self.wrong_streak >= 2 and self.difficulty > 1:
                self.difficulty -= 1
                self.wrong_streak = 0
        elif action == "correct":
            resolved_action = "correct"
            self.topic_scores[topic] = self._clamp(self.topic_scores[topic] + 1.2)
            self.format_scores[game_format] = self._clamp(
                self.format_scores[game_format] + 0.5
            )
            self.correct_streak += 1
            self.wrong_streak = 0
            if self.correct_streak >= 2 and self.difficulty < 3:
                self.difficulty += 1
                self.correct_streak = 0
        elif action == "like":
            resolved_action = "like"
            self.topic_scores[topic] = self._clamp(self.topic_scores[topic] + 2.0)
            self.format_scores[game_format] = self._clamp(
                self.format_scores[game_format] + 0.8
            )
        else:
            raise ValueError(f"Unknown action: {action}")

        event = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "pipeline_mode": pipeline_mode,
            "topic": topic,
            "format": game_format,
            "difficulty": self.difficulty,
            "action": resolved_action,
            "time_spent_sec": round(time_spent_sec, 2),
        }
        self.events.append(event)
        return event

    def stats_summary(self) -> dict:
        card_events = [e for e in self.events if e["action"] != "like"]
        total = len(card_events)
        correct = sum(1 for e in card_events if e["action"] == "correct")
        wrong = sum(1 for e in card_events if e["action"] == "wrong")
        skipped = sum(
            1 for e in card_events if e["action"] in ("skip", "fast_skip")
        )
        played = correct + wrong
        avg_time = (
            round(sum(e["time_spent_sec"] for e in card_events) / total, 2)
            if total
            else 0.0
        )
        return {
            "total_cards": total,
            "played": played,
            "skipped": skipped,
            "accuracy_pct": round((correct / played) * 100, 1) if played else 0.0,
            "avg_time_sec": avg_time,
        }