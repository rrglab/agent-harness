"""Evidence-bound validation for agent completion claims.

A completion summary is a claim. This module checks whether the claim has the
minimum machine-readable artefacts required to support it. It does not attest
that logs are genuine or replace an independent verifier.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

EvidenceKind = Literal["test", "reproduction", "diff", "build", "suite"]
ClaimKind = Literal[
    "tests_pass",
    "bug_fixed",
    "files_changed",
    "build_succeeded",
    "no_regressions",
]


@dataclass(frozen=True)
class Evidence:
    """One observable artefact supporting a completion claim."""

    kind: EvidenceKind
    reference: str
    command: str | None = None
    output: str | None = None
    exit_code: int | None = None
    baseline_status: str | None = None
    current_status: str | None = None
    full_suite: bool = False
    written_before_fix: bool = False
    self_written: bool = False

    def __post_init__(self) -> None:
        if not self.reference.strip():
            raise ValueError("evidence reference required")
        if self.command is not None and not self.command.strip():
            raise ValueError("evidence command cannot be blank")
        if self.output is not None and not self.output.strip():
            raise ValueError("evidence output cannot be blank")


@dataclass(frozen=True)
class EvidenceAssessment:
    """Result of deterministic claim-to-evidence validation."""

    claim: ClaimKind
    supported: bool
    missing: tuple[str, ...] = ()


def assess_claim(
    claim: ClaimKind,
    evidence: tuple[Evidence, ...],
) -> EvidenceAssessment:
    """Assess minimum artefacts without treating a summary as verification.

    The checks deliberately reject self-written post-fix tests as the only
    support. Independent verification remains the caller's responsibility.
    """

    if not isinstance(evidence, tuple):
        raise TypeError("evidence must be a tuple")

    missing: list[str] = []

    def matching(kind: EvidenceKind) -> tuple[Evidence, ...]:
        return tuple(item for item in evidence if item.kind == kind)

    def has_command_output(kind: EvidenceKind) -> bool:
        return any(
            item.command and item.output and item.exit_code == 0
            for item in matching(kind)
        )

    if claim == "tests_pass":
        tests = matching("test")
        if not has_command_output("test"):
            missing.append("test command, runner output and exit code 0")
        if tests and all(item.self_written for item in tests):
            missing.append("existing project test or independent test evidence")

    elif claim == "bug_fixed":
        reproductions = matching("reproduction")
        if not any(
            item.baseline_status == "failed"
            and item.current_status == "passed"
            and item.written_before_fix
            for item in reproductions
        ):
            missing.append(
                "reproduction evidence failing before the fix and passing after it"
            )

    elif claim == "files_changed":
        if not has_command_output("diff"):
            missing.append("git diff --stat output with exit code 0")

    elif claim == "build_succeeded":
        if not has_command_output("build"):
            missing.append("build command, build output and exit code 0")

    elif claim == "no_regressions":
        suites = matching("suite")
        if not any(
            item.command
            and item.output
            and item.exit_code == 0
            and item.full_suite
            for item in suites
        ):
            missing.append("complete project suite output with exit code 0")

    else:
        raise ValueError(f"unsupported claim kind: {claim!r}")

    return EvidenceAssessment(claim, not missing, tuple(missing))
