"""Which rank each name of a taxonomy text is (`d__Bacteria; p__Bacillota; ...`).

Shared by every command that reads a `Taxon` column, so all of them agree.
"""

from __future__ import annotations

import re

from .choices import TAXONOMY_RANKS as RANKS

# D_0__Bacteria;D_1__Firmicutes: how SILVA up to 132 is written for QIIME 2.
OLD_SILVA_PREFIX = re.compile(r"D_(\d)__", re.IGNORECASE)
PREFIX_TO_RANK = {
    "d": "domain",
    "k": "domain",
    "p": "phylum",
    "c": "class",
    "o": "order",
    "f": "family",
    "g": "genus",
    "s": "species",
}
# sf__ (subfamily), sh__ (UNITE species hypothesis), t__ (strain): a rank that has no name here.
ANY_PREFIX = re.compile(r"([A-Za-z]{1,3})\d*\s*__")


class LineageRefused(ValueError):
    """The text does not tell which rank each name is."""


def split_lineage(taxon: str) -> tuple[dict[str, str], bool]:
    """`{rank: name without its prefix}`, and whether the position of a name told its rank."""
    parts = [part.strip() for part in str(taxon).split(";")]
    while parts and not parts[-1]:
        parts.pop()
    named: dict[str, str] = {}
    placed: dict[str, str] = {}
    beyond = prefixed = False
    # Without prefixes the position is the only thing that tells the rank, so an empty one still counts.
    for position, part in enumerate(parts):
        if not part:
            continue
        old = OLD_SILVA_PREFIX.match(part)
        if old:
            prefixed = True
            if int(old[1]) < len(RANKS):
                named[RANKS[int(old[1])]] = part[old.end():].strip()
            continue
        prefix = ANY_PREFIX.match(part)
        if prefix:
            prefixed = True
            rank = PREFIX_TO_RANK.get(prefix[1].lower())
            if rank and part[len(prefix[1])] in "_ ":
                named[rank] = part[prefix.end():].strip()
            continue
        if position < len(RANKS):
            placed[RANKS[position]] = part
        else:
            beyond = True
    if beyond and not prefixed:
        raise LineageRefused(
            f"a taxonomia tem {len(parts)} níveis sem prefixo (como g__), e aqui só {len(RANKS)} têm nome "
            f"({', '.join(RANKS)}): não dá para saber qual é o nível de cada nome. Use a tabela com uma coluna por "
            f"nível, como a dada2/ASV_tax*.tsv do nf-core/ampliseq. Texto lido: {str(taxon)[:200]}"
        )
    return {**placed, **named}, bool(set(placed) - set(named))
