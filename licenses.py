"""License audit for a dataset or code dependency set.

Built for the job these actually do: before a model ships, someone has to say
which inputs came from where and on what terms. This turns a manifest into a
report and refuses to call a set clean when it is not.

Rule of thumb encoded here: permissive licences can ship in a commercial
product, copyleft ones need a decision, and an unknown or missing licence is a
blocker rather than a maybe.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

PERMISSIVE = {
    "MIT", "ISC", "BSD-2-Clause", "BSD-3-Clause", "Apache-2.0", "Unlicense", "0BSD", "CC0-1.0",
}
COPYLEFT = {
    "GPL-3.0", "GPL-2.0", "AGPL-3.0", "LGPL-3.0", "MPL-2.0", "EPL-2.0",
}
NONCOMMERCIAL = {"CC-BY-NC-4.0", "CC-BY-NC-SA-4.0", "CC-BY-NC-ND-4.0"}


class Verdict(str, Enum):
    CLEAR = "clear"
    REVIEW = "review"
    BLOCKED = "blocked"


@dataclass(frozen=True)
class Asset:
    name: str
    kind: str          # "dataset", "code", "model"
    license: str
    source: str


def classify(license_id: str) -> Verdict:
    lid = (license_id or "").strip()
    if not lid or lid.upper() in {"UNKNOWN", "NONE", "NOASSERTION", "PROPRIETARY"}:
        return Verdict.BLOCKED
    if lid in NONCOMMERCIAL:
        return Verdict.BLOCKED
    if lid in PERMISSIVE:
        return Verdict.CLEAR
    if lid in COPYLEFT:
        return Verdict.REVIEW
    # An unrecognised identifier is never silently treated as fine.
    return Verdict.REVIEW


@dataclass
class Report:
    verdicts: dict[str, Verdict]

    @property
    def overall(self) -> Verdict:
        if any(v is Verdict.BLOCKED for v in self.verdicts.values()):
            return Verdict.BLOCKED
        if any(v is Verdict.REVIEW for v in self.verdicts.values()):
            return Verdict.REVIEW
        return Verdict.CLEAR

    @property
    def summary(self) -> str:
        counts = {v: 0 for v in Verdict}
        for v in self.verdicts.values():
            counts[v] += 1
        return (f"{len(self.verdicts)} assets checked. "
                f"{counts[Verdict.CLEAR]} clear, {counts[Verdict.REVIEW]} need review, "
                f"{counts[Verdict.BLOCKED]} blocked. Overall: {self.overall.value}.")


def audit(assets: list[Asset]) -> Report:
    return Report({a.name: classify(a.license) for a in assets})


def to_markdown(assets: list[Asset], report: Report) -> str:
    lines = ["| Asset | Kind | Licence | Verdict | Source |", "|---|---|---|---|---|"]
    for a in assets:
        v = report.verdicts[a.name]
        lines.append(f"| {a.name} | {a.kind} | {a.license or 'none stated'} | {v.value} | {a.source} |")
    lines.append("")
    lines.append(report.summary)
    return "\n".join(lines)
