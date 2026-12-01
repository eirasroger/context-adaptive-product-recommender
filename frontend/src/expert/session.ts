import type { Scenario } from "./content";

const sessionKey = (set: string) => `expert-${set}-session`;

function read(key: string) {
  try {
    return localStorage.getItem(key);
  } catch {
    return null;
  }
}

function write(key: string, value: string | null) {
  try {
    if (value === null) localStorage.removeItem(key);
    else localStorage.setItem(key, value);
  } catch {
    // Storage blocked: the session lasts as long as the tab.
  }
}

export const rememberedSession = (set: string) => read(sessionKey(set));
export const remember = (set: string, session: string) => write(sessionKey(set), session);
export const forget = (set: string) => write(sessionKey(set), null);

function seeded(seed: string) {
  let state = [...seed].reduce((hash, char) => (Math.imul(hash, 31) + char.charCodeAt(0)) >>> 0, 2166136261);
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Each session sees the categories in study order and the scenarios within each in its own fixed order. */
export function orderFor(session: string, scenarios: Scenario[]): Scenario[] {
  const random = seeded(session);
  const blocks = new Map<string, Scenario[]>();
  for (const scenario of scenarios) blocks.set(scenario.category, [...(blocks.get(scenario.category) ?? []), scenario]);
  return [...blocks.values()].flatMap((block) => {
    const shuffled = [...block];
    for (let i = shuffled.length - 1; i > 0; i--) {
      const j = Math.floor(random() * (i + 1));
      [shuffled[i], shuffled[j]] = [shuffled[j]!, shuffled[i]!];
    }
    return shuffled;
  });
}
