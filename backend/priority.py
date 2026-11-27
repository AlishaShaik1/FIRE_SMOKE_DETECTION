STRONG_CONFIDENCE = 0.65
MEDIUM_SECONDS = 0.25
HIGH_SECONDS = 0.75
LIVE_WINDOW = 2.0
LEVELS = ("none", "low", "medium", "high")


def image_priority(detections: list[dict]) -> dict:
    if not detections:
        return {"level": "none", "reason": "No fire or smoke detected in this image."}
    strongest = max(detections, key=lambda item: item["confidence"])
    score = strongest["confidence"]
    return {
        "level": "medium" if score >= STRONG_CONFIDENCE else "low",
        "reason": f'{strongest["label"].capitalize()} detected at {score:.2%} model confidence.',
    }


class SequencePriority:
    """Track same-class detection streaks and summarize a clip or recent camera frames."""

    def __init__(self, window: float | None = None):
        self.window = window
        self.previous_frame = None
        self.streaks = {}
        self.last_seen = {}

    def _sustained(self, key: tuple, present: bool, time: float, duration: float) -> bool:
        if not present:
            self.streaks.pop(key, None)
            return False
        start, count = self.streaks.get(key, (time, 0))
        count += 1
        self.streaks[key] = (start, count)
        return count >= 3 and time - start >= duration - 1e-9

    def add_frame(self, detections: list[dict], time: float) -> None:
        if self.window is not None and self.previous_frame is not None:
            if time - self.previous_frame >= self.window:
                self.streaks.clear()
        self.previous_frame = time
        scores = {}
        for item in detections:
            label = item["label"]
            scores[label] = max(scores.get(label, 0), item["confidence"])

        for label in ("fire", "smoke"):
            if self._sustained((label, "any"), label in scores, time, MEDIUM_SECONDS):
                self.last_seen[2] = (time, label)
            if self._sustained(
                (label, "strong"), scores.get(label, 0) >= STRONG_CONFIDENCE, time, HIGH_SECONDS
            ):
                self.last_seen[3] = (time, label)
        if scores:
            self.last_seen[1] = (time, max(scores, key=scores.get))

    def summary(self, time: float = 0) -> dict:
        for rank in (3, 2, 1):
            if rank not in self.last_seen:
                continue
            seen_at, label = self.last_seen[rank]
            if self.window is not None and time - seen_at >= self.window:
                continue
            reasons = {
                1: f"{label.capitalize()} detected without a sustained sequence.",
                2: f"{label.capitalize()} detected across consecutive frames.",
                3: f"Strong {label} detections across consecutive frames.",
            }
            return {"level": LEVELS[rank], "reason": reasons[rank]}
        scope = "recent camera frames" if self.window is not None else "this video"
        return {"level": "none", "reason": f"No fire or smoke detected in {scope}."}
