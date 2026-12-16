"""The held-out validation set: five facades and five partitions composed from named EPDs, and the expert page's data.

The page also carries the labelling scenarios, read from `ingest.expert_labelling`'s file.

The scenarios are a fixed instrument while experts answer them, so their ids, wording and order are declared here.
"""

from __future__ import annotations

import csv
import json
import statistics
from functools import cache
from pathlib import Path

from ingest.epd.layers import Build, Layer, mass_law_reduction, number, per_unit
from ingest.expert_labelling import SCENARIOS as LABELLING_SCENARIOS

EPD_TABLES = (Path("data/facade/epd/candidates.csv"), Path("data/partition/epd/curated.csv"))
PRODUCTS = Path("data/expert/holdout_products.json")
PAGE_DATA = Path("frontend/src/expert/holdout.json")


@cache
def _epds() -> dict[str, dict]:
    epds: dict[str, dict] = {}
    for table in EPD_TABLES:
        with table.open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                epds.setdefault(row["uuid"], row)
    return epds


def find(prefix: str) -> dict:
    hits = [row for uuid, row in _epds().items() if uuid.startswith(prefix)]
    if len(hits) != 1:
        raise LookupError(f"{prefix} matches {len(hits)} EPDs")
    return hits[0]


def layer(prefix, per="kg"):
    r = find(prefix)
    amount = number(r["declared_amount"]) or 1.0
    if per == "m2":
        return Layer("x", "x", r["uuid"], r["name"], per_unit(r, amount), None)
    mass = number(r["mass_kg"]) or amount
    return Layer("x", "x", r["uuid"], r["name"], per_unit(r, mass), 1.0)


def add_kg(b, prefix, kg):
    b.add(layer(prefix), kg, kg)


def add_m2(b, prefix, count, kg_each):
    b.add(layer(prefix, "m2"), count, count * kg_each)


def finish(key, b, perf, description):
    values = {**b.indicators(), **perf}
    return {"id_prod": key, "description": description, "sources": sorted(set(b.sources)),
            **{k: v if isinstance(v, str) else round(v, 3) for k, v in values.items()}}


KERATERM, CLAY_ES, CONCRETE_BLOCK, MORTAR, PLASTER = "96254edb", "eff38a32", "c4bfbb2c", "5c661f79", "c16bb2d6"
R_PLASTER = 0.015 / 0.57


def etics(key, kit, insulation_mm, conductivity, delta_sound, fire, substrate, cost, health, description, incinerated_kg):
    b = Build()
    epd, sub_mm, sub_kg, sub_r = substrate
    mortar = 25 if sub_mm > 150 else 18
    add_kg(b, epd, sub_kg)
    add_kg(b, MORTAR, mortar)
    add_kg(b, PLASTER, 17)
    if isinstance(kit, str):
        b.add(layer(kit, "m2"), 1.0, number(find(kit)["mass_kg"]))
    else:
        for prefix, per, factor, mass in kit:
            b.add(layer(prefix, per), factor, mass)
    b.add_estimate(0.0, mer=incinerated_kg)
    perf = {
        "u_value": 1 / (0.17 + sub_r + R_PLASTER + insulation_mm / 1000 / conductivity),
        "acoustic_reduction": mass_law_reduction(sub_kg + mortar + 17) + delta_sound,
        "heat_capacity": min(0.6 * sub_kg, 250),
        "fire_reaction": fire,
        "thickness": sub_mm + 15 + insulation_mm + 10,
        "cost_product": cost[0], "cost_labour": cost[1], "cost_maintenance": cost[2],
        "health": health,
    }
    return finish(key, b, perf, description)


def cost(etics_base, extra_mm, per_mm, wall):
    product = etics_base[0] + extra_mm * per_mm + wall[0] + 2.60
    labour = etics_base[1] + wall[1] + 8.06
    maintenance = 5 * (etics_base[2] + wall[2] + 1.81)
    return round(product, 2), round(labour, 2), round(maintenance, 2)


EPS, WOOL, WOOD = (29.89, 34.25, 7.11), (100.59, 34.25, 6.74), (52.55, 34.25, 9.62)
BLOCK24, CBLOCK20, BLOCK115 = (22.19, 21.15, 2.17), (27.64, 23.74, 2.57), (15.72, 10.52, 0.79)
LIGHT_CLAY_24 = (KERATERM, 240, 210, 0.75)
CONCRETE_20 = (CONCRETE_BLOCK, 200, 200, 0.30)
CLAY_115 = (CLAY_ES, 115, 130, 0.17)
# The ETICS EPDs burn combustible insulation in C3 and report it as exported energy, leaving MER at 0;
# burned mass = kit mass less what C3 and C4 landfill (NHWD), per the IBU datasets (docs/EXPERT.md 4.3).
EPS_110_BURNED = 0.110 * 15.0
# Basic ETICS from parts: a 100 mm EPS board EPD scaled to 60 mm, and adhesive, base coat and render from the
# ETICS mortar EPD (about 4 + 4 + 2.5 kg per m2).
THIN_EPS_KIT = [("b85606ef", "m2", 0.6, 0.894), ("3d176d07", "kg", 10.5, 10.5)]

def facade_products() -> list[dict]:
    return [
        etics("facade_holdout_a", "0e462457", 110, 0.037, 0, "b", LIGHT_CLAY_24, cost(EPS, 50, 0.08, BLOCK24), "h2",
              "ETICS, 110 mm EPS, thin mineral render, on a 240 mm lightweight clay block wall, gypsum plaster inside", EPS_110_BURNED),
        etics("facade_holdout_b", "dc7f4fb1", 170, 0.035, 0, "b", CONCRETE_20, cost(EPS, 110, 0.08, CBLOCK20), "h2",
              "ETICS, 170 mm EPS, bonded and dowelled, on a 200 mm hollow lightweight-aggregate concrete block wall, gypsum plaster inside", 13.9 - 11.53),
        etics("facade_holdout_c", "f756421b", 170, 0.036, 4, "a2", LIGHT_CLAY_24, cost(WOOL, 110, 0.25, BLOCK24), "h2",
              "ETICS, 170 mm stone wool, bonded and dowelled, on a 240 mm lightweight clay block wall, gypsum plaster inside", 0.0),
        etics("facade_holdout_d", "a3b10cdc", 170, 0.042, 2, "b", CLAY_115, cost(WOOD, 110, 0.25, BLOCK115), "h2",
              "ETICS, 170 mm wood fibre, on a 115 mm perforated clay brick wall, gypsum plaster inside", 39.6 - 11.14),
        etics("facade_holdout_e", THIN_EPS_KIT, 60, 0.037, 0, "b", CLAY_115, cost(EPS, 0, 0.08, BLOCK115), "h2",
              "ETICS, 60 mm EPS, on a 115 mm perforated clay brick wall, gypsum plaster inside", 0.894),
    ]

STD125, STD15, STEEL, JOINT, WOOL_LOW, LHD = "e3da16ef", "a5d49af9", "2f814105", "df61472a", "f721d148", "eff38a32"
BOARD_KG = {STD125: 9.0, STD15: 11.0}


def framed(key, boards, board_mm, frames, wool_mm, rw, c, thickness, cost, grade, health, description):
    b = Build()
    for prefix, count in boards:
        add_m2(b, prefix, count, BOARD_KG[prefix])
    add_kg(b, STEEL, 1.6 * frames)
    add_kg(b, JOINT, 0.8)
    add_kg(b, WOOL_LOW, wool_mm / 1000 * 24 * frames)
    boards_per_face = sum(n for _, n in boards) / 2
    resistance = 0.26 + 2 * boards_per_face * board_mm / 1000 / 0.25 + frames * (wool_mm / 1000 / 0.037 + 0.17)
    face_kg = sum(BOARD_KG[p] * n for p, n in boards) / 2 + 0.4
    perf = {"acoustic_reduction_pink": rw + c, "u_value": 1 / resistance, "heat_capacity": face_kg,
            "thickness": thickness, "fire_reaction": "a2", "impact_resistance": grade,
            "cost_product": cost[0], "cost_labour": cost[1], "cost_maintenance": cost[2], "health": health}
    return finish(key, b, perf, description)


def masonry(key, leaves, wool_mm, gain, thickness, cost, health, description):
    b = Build()
    for _ in range(leaves):
        add_kg(b, LHD, 60)
        add_kg(b, MORTAR, 15)
    if wool_mm:
        add_kg(b, WOOL_LOW, wool_mm / 1000 * 40)
        b.add_estimate(0.5, gwp=1.5)
    add_kg(b, PLASTER, 34)
    resistance = 0.26 + leaves * 0.16 + 2 * R_PLASTER + (wool_mm / 1000 / 0.037 if wool_mm else 0)
    perf = {"acoustic_reduction_pink": mass_law_reduction(b.mass) + gain, "u_value": 1 / resistance,
            "heat_capacity": 17 + 60 * 35 / 70, "thickness": thickness, "fire_reaction": "a1",
            "impact_resistance": "category_iii",
            "cost_product": cost[0], "cost_labour": cost[1], "cost_maintenance": cost[2], "health": health}
    return finish(key, b, perf, description)


def partition_products() -> list[dict]:
    return [
        framed("partition_holdout_a", [(STD15, 2)], 15, 1, 40, 45, -3, 78, (24.1, 15.1, 10.0), "category_ii", "h2",
               "Steel-stud partition, 48 mm studs, one 15 mm standard plasterboard per face, 40 mm mineral wool"),
        framed("partition_holdout_b", [(STD125, 4)], 12.5, 1, 40, 51, 0, 98, (41.1, 19.2, 15.0), "category_iv", "h2",
               "Steel-stud partition, 48 mm studs, two 12.5 mm standard plasterboards per face, 40 mm mineral wool"),
        framed("partition_holdout_c", [(STD125, 4)], 12.5, 2, 40, 60, -1, 146, (53.7, 19.2, 18.0), "category_iv", "h2",
               "Braced double steel-stud partition, two 12.5 mm standard plasterboards per face, mineral wool in both frames"),
        masonry("partition_holdout_d", 1, 0, 0, 100, (14.2, 29.3, 20.1), "h2",
                "70 mm double hollow clay brick, 15 mm gypsum plaster on both faces"),
        masonry("partition_holdout_e", 2, 40, 12, 210, (28.2, 46.0, 22.1), "h2",
                "Two leaves of 70 mm double hollow clay brick on elastic bands, 40 mm mineral wool between, 15 mm gypsum plaster on both faces"),
    ]


SHOWN = ["gwp", "wdp", "fwu", "circ_orig", "fu_recyc", "fu_incin", "fu_haz", "fu_inert", "surface_mass", "u_value",
        "acoustic_reduction", "acoustic_reduction_pink", "heat_capacity", "fire_reaction", "impact_resistance",
        "thickness", "cost_product", "cost_labour", "cost_maintenance", "health"]


def table(products: dict[str, list[dict]]) -> str:
    lines = []
    for category, items in products.items():
        lines.append(category)
        lines.append("key".ljust(24) + "".join(p["id_prod"][-1].upper().rjust(10) for p in items))
        lines += [k.ljust(24) + "".join(str(p.get(k)).rjust(10) for p in items) for k in SHOWN if k in items[0]]
    return "\n".join(lines)


FACADE_PAGE = {
    "A": ("Polystyrene on clay block", "110 mm polystyrene · 240 mm clay block",
          [("render", 10, "Render"), ("eps", 110, "Expanded polystyrene"), ("clay_block", 240, "Lightweight clay block"), ("plaster", 15, "Gypsum plaster")]),
    "B": ("Thick polystyrene on concrete block", "170 mm polystyrene · 200 mm concrete block",
          [("render", 10, "Render"), ("eps", 170, "Expanded polystyrene"), ("concrete_block", 200, "Lightweight concrete block"), ("plaster", 15, "Gypsum plaster")]),
    "C": ("Stone wool on clay block", "170 mm stone wool · 240 mm clay block",
          [("render", 10, "Render"), ("stone_wool", 170, "Stone wool"), ("clay_block", 240, "Lightweight clay block"), ("plaster", 15, "Gypsum plaster")]),
    "D": ("Wood fibre on brick", "170 mm wood fibre · 115 mm brick",
          [("render", 10, "Render"), ("wood_fibre", 170, "Wood fibre"), ("clay_brick", 115, "Perforated clay brick"), ("plaster", 15, "Gypsum plaster")]),
    "E": ("Thin polystyrene on brick", "60 mm polystyrene · 115 mm brick",
          [("render", 10, "Render"), ("eps", 60, "Expanded polystyrene"), ("clay_brick", 115, "Perforated clay brick"), ("plaster", 15, "Gypsum plaster")]),
}

PARTITION_PAGE = {
    "A": ("Plasterboard wall, single board", "15 mm board each side · 48 mm studs, 40 mm wool",
          [("plasterboard", 15, "Standard plasterboard"), ("glass_wool", 40, "Mineral wool"), ("air", 8, "Air gap"),
           ("plasterboard", 15, "Standard plasterboard")]),
    "B": ("Plasterboard wall, double board", "2 × 12.5 mm boards each side · 48 mm studs, 40 mm wool",
          [("plasterboard", 12.5, "Standard plasterboard"), ("plasterboard", 12.5, "Standard plasterboard"),
           ("glass_wool", 40, "Mineral wool"), ("air", 8, "Air gap"),
           ("plasterboard", 12.5, "Standard plasterboard"), ("plasterboard", 12.5, "Standard plasterboard")]),
    "C": ("Double-frame plasterboard wall", "2 × 12.5 mm boards each side · two 48 mm frames, wool in both",
          [("plasterboard", 12.5, "Standard plasterboard"), ("plasterboard", 12.5, "Standard plasterboard"),
           ("glass_wool", 40, "Mineral wool"), ("air", 8, "Air gap"), ("glass_wool", 40, "Mineral wool"), ("air", 8, "Air gap"),
           ("plasterboard", 12.5, "Standard plasterboard"), ("plasterboard", 12.5, "Standard plasterboard")]),
    "D": ("Plastered hollow brick wall", "70 mm hollow brick · 15 mm plaster each side",
          [("plaster", 15, "Gypsum plaster"), ("clay_brick", 70, "Double hollow clay brick"), ("plaster", 15, "Gypsum plaster")]),
    "E": ("Double brick wall on elastic bands", "two 70 mm hollow brick leaves · 40 mm wool between",
          [("plaster", 15, "Gypsum plaster"), ("clay_brick", 70, "Double hollow clay brick"), ("glass_wool", 40, "Mineral wool"),
           ("clay_brick", 70, "Double hollow clay brick"), ("plaster", 15, "Gypsum plaster")]),
}

SITUATIONS = {
    "facade_system": {
        "new_build_mild": "A new residential building in a temperate climate: moderate outdoor noise, low fire and seismic risk, facade up to 18 m, room for the wall to grow outwards.",
        "thermal_insulation": "Coldest month below 0 °C, long heating seasons.",
        "hot_summer": "Warmest month at least 22 °C, as in most of southern Europe.",
        "acoustic_insulation": "The facade faces a main road, a railway or an airport approach (Lden of 65 dB or more).",
        "wildfire_edge": "Within 100 m of forest or shrubland, in a region of high fire danger.",
        "seismic": "Reference peak ground acceleration of 0.1 g or more.",
        "high_rise": "The top of the facade is more than 18 m above the ground.",
        "no_room_outwards": "The outer face of the wall is fixed, so any extra thickness is taken from the rooms.",
    },
    "indoor_partition": {
        "partition_within_home": "A wall between two heated rooms of one home, in a new building in a temperate climate.",
        "unit_separation": "The wall separates two different units, such as two dwellings, classrooms or hotel rooms.",
        "noisy_neighbour": "A car park, shop, bar, gym, workshop or plant room is on the other side.",
        "unheated_neighbour": "A garage, unheated stair or store is on the other side.",
        "heavy_use": "Rooms in hard use: school or hospital corridors, sports halls, workshops.",
        "limited_support": "The floor has little spare capacity: old timber, a light frame or a refurbishment.",
        "seismic": "Reference peak ground acceleration of 0.1 g or more.",
        "hot_summer": "Warmest month at least 22 °C, as in most of southern Europe.",
    },
}

STAKEHOLDERS = ["balanced_optimizer", "sustainability_maximalist", "cost_conscious_developer", "occupant_comfort_focused",
                "health_safety_focused", "circular_economy_advocate", "regulatory_aligned_builder", "pragmatic_contractor"]

BALANCED = "balanced_optimizer"
COST_PARTS = ("cost_product", "cost_labour", "cost_maintenance")
CORPUS = {"facade_system": Path("data/facade/complete_products.json"),
          "indoor_partition": Path("data/partition/complete_products.json")}


def typical_ranges(category: str) -> dict[str, list[float]]:
    """The middle 80 % of each numeric indicator over the category's composed products, total cost included."""
    corpus = json.loads(CORPUS[category].read_text(encoding="utf-8"))
    for product in corpus:
        product["cost_total"] = sum(product[k] for k in COST_PARTS)
    keys = [k for k, v in corpus[0].items() if isinstance(v, (int, float)) and not isinstance(v, bool)]
    ranges = {}
    for key in keys:
        deciles = statistics.quantiles(sorted(p[key] for p in corpus if p.get(key) is not None), n=10)
        ranges[key] = [float(f"{deciles[0]:.3g}"), float(f"{deciles[-1]:.3g}")]
    return ranges

GRID = {
    "facade_system": {
        "contexts": ["thermal_insulation", "hot_summer", "acoustic_insulation", "wildfire_edge", "seismic", "high_rise",
                     "no_room_outwards"],
        "combined": [
            ["hot_summer", "seismic"],
            ["hot_summer", "seismic", "wildfire_edge"],
            ["thermal_insulation", "hot_summer"],
            ["thermal_insulation", "hot_summer", "seismic"],
            ["thermal_insulation", "acoustic_insulation"],
            ["thermal_insulation", "no_room_outwards"],
            ["acoustic_insulation", "no_room_outwards"],
            ["acoustic_insulation", "high_rise"],
            ["acoustic_insulation", "no_room_outwards", "high_rise"],
            ["thermal_insulation", "acoustic_insulation", "high_rise", "no_room_outwards"],
        ],
        "other_stakeholder": [
            (["thermal_insulation"], "sustainability_maximalist"),
            (["acoustic_insulation"], "cost_conscious_developer"),
        ],
    },
    "indoor_partition": {
        "contexts": ["unit_separation", "noisy_neighbour", "unheated_neighbour", "heavy_use", "limited_support", "seismic",
                     "hot_summer"],
        "combined": [
            ["unit_separation", "noisy_neighbour"],
            ["noisy_neighbour", "unheated_neighbour"],
            ["noisy_neighbour", "heavy_use"],
            ["limited_support", "seismic"],
            ["heavy_use", "limited_support", "seismic"],
            ["hot_summer", "limited_support"],
            ["unit_separation", "seismic"],
            ["unit_separation", "limited_support"],
            ["unit_separation", "limited_support", "seismic"],
            ["unit_separation", "limited_support", "seismic", "hot_summer"],
        ],
        "other_stakeholder": [
            (["unit_separation"], "cost_conscious_developer"),
            (["heavy_use"], "pragmatic_contractor"),
        ],
    },
}


def scenario_grid() -> list[dict]:
    """The validation scenarios in study order, every value shown."""
    scenarios = []
    for category, plan in GRID.items():
        shortlist = [f"{category}_holdout_{letter}" for letter in "abcde"]
        rows = [([], stakeholder) for stakeholder in STAKEHOLDERS]
        rows += [([context], BALANCED) for context in plan["contexts"]]
        rows += [(contexts, BALANCED) for contexts in plan["combined"]]
        rows += plan["other_stakeholder"]
        for position, (contexts, stakeholder) in enumerate(rows, start=1):
            scenarios.append({"id": f"validation_{category}_{position:02d}", "category": category, "products": shortlist,
                              "contexts": contexts, "stakeholders": [stakeholder]})
    return scenarios


TYPOLOGY_TITLES = {
    "facade_system": {"etics": "External thermal insulation (ETICS)", "ventilated": "Ventilated facade",
                      "sandwich_panel": "Sandwich panel", "precast": "Precast concrete panel", "masonry": "Masonry wall"},
    "indoor_partition": {"framed": "Framed partition", "masonry": "Masonry partition",
                         "lined_masonry": "Lined masonry partition", "double_leaf": "Double-leaf partition"},
}


def labelling_page() -> tuple[dict, list[dict]]:
    """The labelling scenarios and their products as the page shows them: hidden values left out, titled by typology."""
    products, scenarios = {}, []
    for scenario in json.loads(LABELLING_SCENARIOS.read_text(encoding="utf-8")):
        category = scenario["id"].removeprefix("labelling_").rsplit("_", 1)[0]
        for product in scenario["alternatives"]:
            values = {k: v for k, v in product.items() if k not in ("id_prod", "typology", "sources") and v is not None}
            if all(k in values for k in COST_PARTS):
                values["cost_total"] = round(sum(values[k] for k in COST_PARTS), 2)
            products[product["id_prod"]] = {"title": TYPOLOGY_TITLES[category][product["typology"]], "buildUp": "",
                                            "layers": [], "values": values}
        scenarios.append({"id": scenario["id"], "category": category,
                          "products": [p["id_prod"] for p in scenario["alternatives"]],
                          "contexts": scenario["contexts"], "stakeholders": scenario["stakeholders"]})
    return products, scenarios


def page_product(category: str, product: dict, page: dict) -> tuple[str, dict]:
    letter = product["id_prod"][-1].upper()
    title, build_up, layers = page[letter]
    values = {k: v for k, v in product.items() if k not in ("id_prod", "description", "sources")}
    values["cost_total"] = round(sum(product[k] for k in COST_PARTS), 2)
    key = f"{category}_holdout_{letter.lower()}"
    return key, {"title": title, "buildUp": build_up,
                 "layers": [{"material": m, "mm": mm, "label": label} for m, mm, label in layers], "values": values}


def main() -> None:
    facades, partitions = facade_products(), partition_products()
    products = {"facade_system": facades, "indoor_partition": partitions}
    PRODUCTS.parent.mkdir(parents=True, exist_ok=True)
    PRODUCTS.write_text(json.dumps(products, indent=1, ensure_ascii=False), encoding="utf-8")
    print(table(products))
    labelling_products, labelling_scenarios = labelling_page()
    PAGE_DATA.write_text(json.dumps({
        "products": dict([page_product("facade_system", p, FACADE_PAGE) for p in facades]
                         + [page_product("indoor_partition", p, PARTITION_PAGE) for p in partitions]) | labelling_products,
        "situations": SITUATIONS,
        "typical": {category: typical_ranges(category) for category in CORPUS},
        "scenarios": scenario_grid() + labelling_scenarios,
    }, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {PRODUCTS} and {PAGE_DATA}")


if __name__ == "__main__":
    main()
