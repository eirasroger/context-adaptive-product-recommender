"""Find EN 15804+A2 facade EPDs on open soda4LCA registry nodes and tabulate what the facade indicators need."""

from __future__ import annotations

import argparse
from pathlib import Path

from ingest.epd.search import Vocabulary, add_arguments, collect

#: Name fragments per typology, in the registries' main languages.
TERMS = {
    "sandwich_panel": ["sandwich panel", "sandwich element", "sandwichelement", "sandwichpaneel", "insulated panel"],
    "precast": ["precast concrete sandwich", "precast concrete wall", "precast concrete facade", "precast wall",
                "precast facade", "precast façade", "wall element", "sandwich wall",
                "precast concrete cladding", "fassadenelement", "betonfertigteil"],
    "etics": ["etics", "external thermal insulation composite", "wdvs", "wärmedämmverbundsystem", "eifs"],
    "ventilated": ["ventilated facade", "ventilated façade", "rainscreen", "facade panel", "façade panel",
                   "fassadenplatte", "cladding panel", "cladding board", "cladding", "fibre cement", "fiber cement",
                   "faserzement", "hinterlüftet", "ceramic facade", "ceramic cladding", "terracotta",
                   "hpl", "high pressure laminate", "natural stone cladding"],
    "masonry": ["facing brick", "clay brick", "vormauerziegel", "mauerziegel", "clay block", "masonry"],
    "insulation_layer": ["stone wool", "rock wool", "mineral wool", "glass wool", "expanded polystyrene",
                         "polyisocyanurate", "wood fibre insulation", "steinwolle", "mineralwolle"],
    "substructure": ["substructure", "subframe", "sub-frame", "unterkonstruktion", "facade bracket", "fassadenanker"],
    "render": ["exterior render", "external render", "außenputz", "silicone render", "mineral render"],
}

#: Names that match a facade term but describe another product.
EXCLUDED = (
    "window", "door", "floor", "interior", "cold room", "roof tile", "pipe", "duct", "table", "desk",
    "furniture", "worktop", "topcoat", "partition", "retaining wall", "kryssfiner",
)

VOCABULARY = Vocabulary(TERMS, EXCLUDED)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_arguments(parser, Path("data/facade/epd"))
    args = parser.parse_args()
    collect(VOCABULARY, args.out, args.valid_from)


if __name__ == "__main__":
    main()
