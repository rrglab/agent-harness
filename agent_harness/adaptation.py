"""Dependency-free controls adopted from recent agent-harness research.

The module provides small, auditable primitives for:
- source-aware fact deduplication (anti-echo);
- explicit memory-control directives;
- local runtime controllers at decision boundaries;
- training/evaluation budget distributions;
- provenance-bound compiled context artifacts.

These are control-plane primitives, not claims of model learning or latent-state
support. Callers must provide independent verification and enforce authorization.
"""

from __future__ import annotations

import hashlib
import json
import math
from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Mapping, Sequence


def _digest(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=True,
                          separators=(",", ":"), default=str).encode()
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class Fact:
    """A claim with stable identity and source provenance."""

    key: str
    value: Any
    source_id: str

    def __post_init__(self) -> None:
        if not all(isinstance(item, str) and item.strip()
                   for item in (self.key, self.source_id)):
            raise ValueError("fact key and source_id are required")

    @property
    def fingerprint(self) -> str:
        return _digest({"key": self.key, "value": self.value})


def relay_missing_facts(
    facts: Sequence[Fact],
    recipient_fingerprints: set[str],
) -> tuple[Fact, ...]:
    """Relay each fact only when the recipient does not already hold it.

    Duplicate content is collapsed by fingerprint, retaining only one source.
    This is a lossy content relay, not a source-independence measurement.
    Use relay_missing_evidence for provenance-sensitive evidence.
    """

    if not isinstance(recipient_fingerprints, set):
        raise TypeError("recipient_fingerprints must be a set")
    seen: set[str] = set()
    result: list[Fact] = []
    for fact in facts:
        if not isinstance(fact, Fact):
            raise TypeError("facts must contain Fact instances")
        if fact.fingerprint in seen or fact.fingerprint in recipient_fingerprints:
            continue
        seen.add(fact.fingerprint)
        result.append(fact)
    return tuple(result)


def relay_missing_evidence(
    facts: Sequence[Fact],
    recipient_evidence: set[tuple[str, str]],
) -> tuple[Fact, ...]:
    """Relay distinct (content fingerprint, source ID) pairs.

    Source ID is caller-supplied provenance, not authenticated independence.
    Content already known from one source does not suppress another source.
    """
    if not isinstance(recipient_evidence, set) or any(
        not isinstance(pair, tuple) or len(pair) != 2
        or not all(isinstance(x, str) and x.strip() for x in pair)
        for pair in recipient_evidence
    ):
        raise TypeError("recipient_evidence must be a set of fingerprint/source pairs")
    seen = set(recipient_evidence)
    result = []
    for fact in facts:
        if not isinstance(fact, Fact):
            raise TypeError("facts must contain Fact instances")
        pair = (fact.fingerprint, fact.source_id)
        if pair not in seen:
            seen.add(pair)
            result.append(fact)
    return tuple(result)


def independent_source_count(facts: Sequence[Fact]) -> int:
    """Count distinct supplied source IDs; independence requires external proof."""

    return len({fact.source_id for fact in facts})


class MemoryDirective(str, Enum):
    INCOGNITO = "INCOGNITO"
    FORGET = "FORGET"
    WITHHOLD = "WITHHOLD"


@dataclass(frozen=True)
class MemoryItem:
    item_id: str
    value: Any

    def __post_init__(self) -> None:
        if not isinstance(self.item_id, str) or not self.item_id.strip():
            raise ValueError("item_id is required")


class MemoryStore:
    """Explicit memory semantics for store, forget and temporary withholding."""

    def __init__(self) -> None:
        self._items: dict[str, MemoryItem] = {}
        self._withheld: set[str] = set()
        self._write_blocked: set[str] = set()

    def apply(
        self,
        directive: MemoryDirective,
        *,
        item_id: str,
        value: Any = None,
    ) -> bool:
        if not isinstance(directive, MemoryDirective):
            raise TypeError("directive must be a MemoryDirective")
        if not isinstance(item_id, str) or not item_id.strip():
            raise ValueError("item_id is required")
        if directive is MemoryDirective.INCOGNITO:
            self._write_blocked.add(item_id)
            return False
        if directive is MemoryDirective.FORGET:
            self._items.pop(item_id, None)
            self._withheld.discard(item_id)
            self._write_blocked.add(item_id)
            return True
        if directive is MemoryDirective.WITHHOLD:
            if item_id not in self._items:
                return False
            self._withheld.add(item_id)
            return True
        raise ValueError("unsupported memory directive")

    def remember(self, item: MemoryItem) -> None:
        if not isinstance(item, MemoryItem):
            raise TypeError("item must be a MemoryItem")
        if item.item_id not in self._write_blocked:
            self._items[item.item_id] = item

    def release_withhold(self, item_id: str) -> bool:
        """Caller must independently authorize an explicit withholding release."""
        if item_id not in self._withheld:
            return False
        self._withheld.discard(item_id)
        return True

    def readmit(self, item: MemoryItem) -> None:
        """Explicit fresh admission; caller must independently authorize it.

        Local item-ID guard only: not persistence, derived-data deletion,
        origin authentication or proof that the caller has authority.
        """
        if not isinstance(item, MemoryItem):
            raise TypeError("item must be a MemoryItem")
        self._write_blocked.discard(item.item_id)
        self.remember(item)

    def recall(self, item_id: str) -> MemoryItem | None:
        if item_id in self._withheld:
            return None
        return self._items.get(item_id)

    def contains(self, item_id: str) -> bool:
        return item_id in self._items

    def withheld(self, item_id: str) -> bool:
        return item_id in self._withheld


@dataclass(frozen=True)
class RuntimeDecision:
    boundary: str
    action: str
    controller_id: str

    def __post_init__(self) -> None:
        if not all(isinstance(item, str) and item.strip()
                   for item in (self.boundary, self.action, self.controller_id)):
            raise ValueError("runtime decision fields are required")


Predicate = Callable[[Mapping[str, Any]], bool]


@dataclass(frozen=True)
class RuntimeController:
    """A bounded local policy attached to one runtime decision boundary."""

    controller_id: str
    boundary: str
    predicate: Predicate
    action: str

    def decide(
        self,
        boundary: str,
        signals: Mapping[str, Any],
    ) -> RuntimeDecision | None:
        if boundary != self.boundary:
            return None
        if not isinstance(signals, Mapping):
            raise TypeError("signals must be a mapping")
        if self.predicate(signals):
            return RuntimeDecision(boundary, self.action, self.controller_id)
        return None


@dataclass(frozen=True)
class BudgetDistribution:
    """A probability distribution over test-time sample budgets."""

    weights: tuple[tuple[int, float], ...]

    def __post_init__(self) -> None:
        if not self.weights:
            raise ValueError("budget distribution cannot be empty")
        budgets = [budget for budget, _ in self.weights]
        if len(set(budgets)) != len(budgets) or any(
            type(budget) is not int or budget < 1 for budget in budgets
        ):
            raise ValueError("budgets must be unique positive integers")
        if any(type(weight) is not float or not math.isfinite(weight) or weight < 0
               for _, weight in self.weights):
            raise ValueError("weights must be finite non-negative floats")
        total = sum(weight for _, weight in self.weights)
        if not math.isfinite(total) or total <= 0:
            raise ValueError("budget weights must have finite positive mass")

    @classmethod
    def from_mapping(cls, weights: Mapping[int, float]) -> "BudgetDistribution":
        if any(type(weight) not in (int, float) for weight in weights.values()):
            raise ValueError("weights must be numeric, excluding bool")
        try:
            return cls(tuple((budget, float(weight))
                            for budget, weight in sorted(weights.items())))
        except OverflowError as exc:
            raise ValueError("weights must be finite") from exc

    @property
    def normalized(self) -> tuple[tuple[int, float], ...]:
        total = sum(weight for _, weight in self.weights)
        return tuple((budget, weight / total) for budget, weight in self.weights)

    def expected_success(self, success_by_budget: Mapping[int, float]) -> float:
        normalized = dict(self.normalized)
        if set(success_by_budget) != set(normalized):
            raise ValueError("success values must cover exactly the configured budgets")
        if any(type(value) not in (int, float) or not 0 <= value <= 1
               for value in success_by_budget.values()):
            raise ValueError("success values must be in [0, 1]")
        return sum(normalized[budget] * float(success_by_budget[budget])
                   for budget in normalized)


@dataclass(frozen=True)
class CompiledContext:
    """A provenance-bound compiled context; representation remains opaque."""

    source_digest: str
    compiler_id: str
    representation: Any
    fallback: Any
    experimental: bool = True
    _fallback_snapshot: Any = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not all(isinstance(item, str) and item.strip()
                   for item in (self.source_digest, self.compiler_id)):
            raise ValueError("compiled context provenance is required")
        object.__setattr__(self, "_fallback_snapshot", deepcopy(self.fallback))

    @classmethod
    def compile(
        cls,
        source: Any,
        *,
        compiler_id: str,
        representation: Any,
        fallback: Any,
        experimental: bool = True,
    ) -> "CompiledContext":
        return cls(_digest(source), compiler_id, representation, fallback, experimental)

    def matches(self, source: Any) -> bool:
        return self.source_digest == _digest(source)

    def replay(self) -> Any:
        # A defensive local copy, not cryptographic integrity or latent portability.
        return deepcopy(self._fallback_snapshot)
