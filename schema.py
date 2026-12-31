from typing import Literal
from pydantic import BaseModel, Field, model_validator

GameFormat = Literal[
    "rapid_trivia",
    "two_truths_one_lie",
    "emoji_decoder",
    "logic_riddle",
]


class GameCard(BaseModel):
    format: GameFormat
    topic: str
    difficulty: int = Field(ge=1, le=3)
    prompt: str = Field(min_length=6)
    options: list[str] = Field(min_length=3, max_length=4)
    correct_index: int = Field(ge=0, le=3)
    hint: str = Field(min_length=3)
    explanation: str = Field(min_length=5)

    @model_validator(mode="after")
    def validate_card_rules(self):
        expected_options = 3 if self.format == "two_truths_one_lie" else 4
        if len(self.options) != expected_options:
            raise ValueError(
                f"{self.format} requires exactly {expected_options} options, got {len(self.options)}."
            )

        if not (0 <= self.correct_index < len(self.options)):
            raise ValueError("correct_index is out of bounds for options.")

        cleaned = [opt.strip().lower() for opt in self.options]
        if len(set(cleaned)) != len(cleaned):
            raise ValueError("Options must all be unique.")

        # Block hints that give away the exact answer text (ignore very short words/numbers)
        answer_text = cleaned[self.correct_index]
        if len(answer_text) >= 4 and answer_text in self.hint.lower():
            raise ValueError("Hint leaks the exact answer text.")

        return self


class CriticVerdict(BaseModel):
    is_valid: bool
    has_single_unambiguous_answer: bool
    is_factually_confident: bool
    is_fun_and_fresh: bool
    quality_score: int = Field(ge=1, le=5)
    critique_reason: str