"""Which sample a FASTQ file belongs to, read from its name and from the sample list.

One reading for every command (`watch`, `submission-prep`, `mixs-export`,
`validate-metadata`), so the same folder gives the same pairs everywhere. A name
that starts like a sample ID is not enough: with samples `S1` and `S1_2`, the
file `S1_2_R1.fastq.gz` belongs to `S1_2`.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

FASTQ_ENDINGS = (".fastq.gz", ".fq.gz", ".fastq", ".fq")
MATE_RE = re.compile(r"^(?P<sample>.+?)(?:_S\d+)?(?:_L\d{3})?[._][Rr]?(?P<mate>[12])(?:_001)?$")
ILLUMINA_RE = re.compile(r"^(?P<sample>.+?)(?:_S\d+)?(?:_L\d{3})?_(?P<mate>[RI][12])_001$")


def is_fastq(name: str) -> bool:
    return name.lower().endswith(FASTQ_ENDINGS)


def fastq_stem(name: str) -> str:
    ending = next((e for e in FASTQ_ENDINGS if name.lower().endswith(e)), "")
    return name[: len(name) - len(ending)]


def split_mate(stem: str) -> tuple[str, str | None]:
    """Sample and mate (R1, R2, I1, I2) of a file name without its ending."""
    m = ILLUMINA_RE.match(stem)
    if m:
        return m["sample"], m["mate"]
    m = MATE_RE.match(stem)
    return (m["sample"], f"R{m['mate']}") if m else (stem, None)


@dataclass
class SampleFiles:
    """Files of one sample. More than one name in `r1` or `r2` means the folder does not say which."""

    r1: list[str] = field(default_factory=list)
    r2: list[str] = field(default_factory=list)
    extra_text: list[str] = field(default_factory=list)  # accepted, but the name says more than the ID


def match_samples(
    names: Iterable[str], sample_ids: Iterable[str], *, single: bool = False
) -> tuple[dict[str, SampleFiles], list[str]]:
    """Files of each sample and the FASTQ files that belong to none.

    The sample written in the file name comes first. A name with more text after
    the ID (`S1_V4_R1`) counts only for a sample without files of its own, goes to
    the longest ID that fits, and is listed in `extra_text`. Index reads (I1, I2)
    belong to no pair and stay in the second list.
    """
    ids = list(sample_ids)
    known = set(ids)
    out = {sid: SampleFiles() for sid in ids}
    orphans: list[str] = []
    later: list[tuple[str, str, str | None]] = []

    def add(sid: str, name: str, mate: str | None) -> None:
        (out[sid].r2 if mate == "R2" else out[sid].r1).append(name)

    for name in sorted(n for n in names if is_fastq(n)):
        stem = fastq_stem(name)
        sample, mate = split_mate(stem)
        if mate in ("I1", "I2"):
            orphans.append(name)
        elif stem in known and (single or sample not in known):
            add(stem, name, None)
        elif sample in known:
            add(sample, name, mate)
        else:
            later.append((name, stem, mate))

    own = {sid for sid in ids if out[sid].r1 or out[sid].r2}
    for name, stem, mate in later:
        fits = [sid for sid in known if stem.startswith((f"{sid}_", f"{sid}."))]
        best = max(fits, key=len, default=None)
        if best is None or best in own:
            orphans.append(name)
            continue
        add(best, name, mate)
        out[best].extra_text.append(name)
    return out, sorted(orphans)
