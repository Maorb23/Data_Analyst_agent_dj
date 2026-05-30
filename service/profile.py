"""Persistent distilled user profile storage."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class UserProfile:
    """Distilled facts about one user, stored separately from chat logs."""

    user_id: str
    name: str | None = None
    preferred_output_style: str | None = None
    frequently_asked_topics: dict[str, int] = field(default_factory=dict)
    analytical_interests: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize profile to a JSON-compatible dictionary."""

        return {
            "user_id": self.user_id,
            "name": self.name,
            "preferred_output_style": self.preferred_output_style,
            "frequently_asked_topics": self.frequently_asked_topics,
            "analytical_interests": self.analytical_interests,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], user_id: str) -> "UserProfile":
        """Create a profile from stored JSON."""

        return cls(
            user_id=str(data.get("user_id") or user_id),
            name=data.get("name"),
            preferred_output_style=data.get("preferred_output_style"),
            frequently_asked_topics=dict(data.get("frequently_asked_topics") or {}),
            analytical_interests=list(data.get("analytical_interests") or []),
        )


class ProfileStore:
    """Read and write per-user distilled profiles under .state/profiles."""

    def __init__(self, state_dir: str | Path = ".state") -> None:
        self.profile_dir = Path(state_dir) / "profiles"
        self.profile_dir.mkdir(parents=True, exist_ok=True)

    def load(self, user_id: str) -> UserProfile:
        """Load a profile, returning an empty profile if none exists."""

        path = self._path(user_id)
        if not path.exists():
            return UserProfile(user_id=user_id)
        with path.open("r", encoding="utf-8") as handle:
            return UserProfile.from_dict(json.load(handle), user_id)

    def save(self, profile: UserProfile) -> None:
        """Persist a profile atomically enough for local CLI usage."""

        path = self._path(profile.user_id)
        with path.open("w", encoding="utf-8") as handle:
            json.dump(profile.to_dict(), handle, indent=2, sort_keys=True)

    def update_from_query(self, user_id: str, query: str, route: str) -> UserProfile:
        """Distill lightweight profile facts from a new user query."""

        profile = self.load(user_id)
        lowered = query.casefold()

        if "my name is " in lowered:
            after = query[lowered.index("my name is ") + len("my name is ") :].strip()
            profile.name = after.split(".")[0].split(",")[0].strip()[:80] or profile.name

        if "brief" in lowered or "concise" in lowered:
            profile.preferred_output_style = "concise"
        elif "detail" in lowered or "detailed" in lowered:
            profile.preferred_output_style = "detailed"

        topics = [
            "refund",
            "shipping",
            "account",
            "complaint",
            "cancellation",
            "invoice",
            "payment",
            "delivery",
            "intent distribution",
            "category distribution",
        ]
        for topic in topics:
            if topic in lowered:
                profile.frequently_asked_topics[topic] = profile.frequently_asked_topics.get(topic, 0) + 1
                if topic not in profile.analytical_interests:
                    profile.analytical_interests.append(topic)

        if route in {"structured", "unstructured"}:
            profile.frequently_asked_topics[route] = profile.frequently_asked_topics.get(route, 0) + 1

        self.save(profile)
        return profile

    def describe(self, user_id: str) -> str:
        """Render the stored profile in human-readable form."""

        profile = self.load(user_id)
        facts = []
        if profile.name:
            facts.append(f"Name: {profile.name}")
        if profile.preferred_output_style:
            facts.append(f"Preferred output style: {profile.preferred_output_style}")
        if profile.analytical_interests:
            facts.append(f"Analytical interests: {', '.join(profile.analytical_interests[:8])}")
        if profile.frequently_asked_topics:
            top = sorted(profile.frequently_asked_topics.items(), key=lambda item: item[1], reverse=True)[:8]
            facts.append("Frequently asked topics: " + ", ".join(f"{k} ({v})" for k, v in top))
        if not facts:
            return "I do not have any distilled profile facts for you yet."
        return "Here is what I remember about you:\n" + "\n".join(f"- {fact}" for fact in facts)

    def _path(self, user_id: str) -> Path:
        """Return a safe profile JSON path for a user id."""

        safe = "".join(char for char in user_id if char.isalnum() or char in {"_", "-", "."}) or "default"
        return self.profile_dir / f"{safe}.json"
