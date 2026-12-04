import study from "./holdout.json";

export type Value = number | string;

export type Material =
  | "render" | "plaster" | "eps" | "stone_wool" | "wood_fibre" | "glass_wool"
  | "clay_block" | "clay_brick" | "concrete_block" | "plasterboard" | "air" | "band";

export type Layer = { material: Material; mm: number; label: string };

export type Product = {
  title: string;
  buildUp: string;
  layers: Layer[];
  values: Record<string, Value>;
};

export type Scenario = {
  id: string;
  category: string;
  products: string[];
  contexts: string[];
  stakeholder: string;
  hidden: Record<string, string[]>;
};

export type Shown = Product & { letter: string };

export const products = study.products as unknown as Record<string, Product>;

export const shortlistOf = (scenario: Scenario): Shown[] =>
  scenario.products.map((id, i) => ({ letter: String.fromCharCode(65 + i), ...products[id]! }));
export const situations = study.situations as Record<string, Record<string, string>>;
export const scenarios = study.scenarios as Scenario[];
/** Per category and indicator, the middle 80 % of the composed products the model learned from. */
export const typical = study.typical as unknown as Record<string, Record<string, [number, number]>>;

export type StudySet = "validation" | "labelling";

export const setFromAddress = (): StudySet | null => {
  const asked = new URLSearchParams(location.search).get("set");
  return asked === "validation" || asked === "labelling" ? asked : null;
};

export const scenariosOf = (set: StudySet) => scenarios.filter((s) => s.id.startsWith(`${set}_`));
