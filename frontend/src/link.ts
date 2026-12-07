import type { Form, ShortlistRequest } from "./api/client";
import { keepOffered } from "./contexts";
import { blankColumn, column, type Shortlist } from "./shortlist";

const FORMAT = "v2";
/** Links shared before contexts combined carry one context as a string. */
const SINGLE_CONTEXT_FORMAT = "v1";
const MAX_LINK_LENGTH = 8_000;
const MAX_DECODED_BYTES = 64_000;
const MAX_ALTERNATIVES_READ = 20;

type Entries = Record<string, string>;

export type Snapshot = {
  registry: string | null;
  category: string;
  contexts: string[];
  stakeholders: string[];
  alternatives: { name: string; values: Entries; levels: Entries }[];
};

export type Restored = { shortlist: Shortlist; notes: string[] };

export const snapshotOf = (shortlist: Shortlist, registry: string | null): Snapshot => ({
  registry,
  category: shortlist.category,
  contexts: shortlist.contexts,
  stakeholders: shortlist.stakeholders,
  alternatives: shortlist.columns.map(({ name, values, levels }) => ({ name, values, levels })),
});

/** A score request as the page holds it: values become the text of their fields. */
export const snapshotOfRequest = (request: ShortlistRequest, registry: string | null): Snapshot => ({
  registry,
  category: request.category,
  contexts: request.context ?? [],
  stakeholders: request.stakeholders,
  alternatives: request.alternatives.map((a) => ({
    name: a.id,
    values: Object.fromEntries(Object.entries(a.values ?? {}).map(([key, value]) => [key, String(value)])),
    levels: a.levels ?? {},
  })),
});

export async function encodeLink(snapshot: Snapshot): Promise<string> {
  const json = new TextEncoder().encode(JSON.stringify(snapshot));
  const packed = await transform(json, new CompressionStream("deflate-raw"));
  return `${FORMAT}.${toBase64Url(packed)}`;
}

export async function decodeLink(fragment: string): Promise<Snapshot | null> {
  const code = fragment.replace(/^#/, "");
  const [format, body] = code.split(".", 2);
  if (!body || (format !== FORMAT && format !== SINGLE_CONTEXT_FORMAT) || code.length > MAX_LINK_LENGTH) {
    return null;
  }
  try {
    const json = await transform(fromBase64Url(body), new DecompressionStream("deflate-raw"), MAX_DECODED_BYTES);
    const parsed: unknown = JSON.parse(new TextDecoder().decode(json));
    const snapshot = format === SINGLE_CONTEXT_FORMAT ? withContextList(parsed) : parsed;
    return isSnapshot(snapshot) ? snapshot : null;
  } catch {
    return null;
  }
}

function withContextList(parsed: unknown): unknown {
  if (typeof parsed !== "object" || parsed === null) return parsed;
  const { context, ...rest } = parsed as Record<string, unknown>;
  return { ...rest, contexts: typeof context === "string" ? [context] : context };
}

export function restore(snapshot: Snapshot, form: Form): Restored | null {
  const category = form.categories.find((c) => c.key === snapshot.category);
  const [fallbackStakeholder] = form.stakeholders;
  if (!category || !fallbackStakeholder) return null;

  const dropped: string[] = [];
  const quoted = JSON.stringify;

  const { contexts, dropped: unkept } = keepOffered(category, snapshot.contexts);
  for (const key of unkept) dropped.push(`context ${quoted(key)}`);

  const known = new Set(form.stakeholders.map((s) => s.key));
  let stakeholders = [...new Set(snapshot.stakeholders)].filter((key) => {
    if (!known.has(key)) dropped.push(`stakeholder ${quoted(key)}`);
    return known.has(key);
  });
  for (const key of stakeholders.slice(category.max_stakeholders)) dropped.push(`stakeholder ${quoted(key)}`);
  stakeholders = stakeholders.slice(0, category.max_stakeholders);
  if (stakeholders.length === 0) stakeholders = [fallbackStakeholder.key];

  const fields = new Map(category.fields.map((field) => [field.key, field]));
  const columns = snapshot.alternatives.slice(0, form.max_alternatives).map((alternative, index) => {
    const values: Entries = {};
    for (const [key, value] of Object.entries(alternative.values)) {
      const field = fields.get(key);
      if (field && field.levels.length === 0 && isNumber(value)) values[key] = value;
      else dropped.push(`${quoted(key)} = ${quoted(value)} in ${alternative.name}`);
    }
    const levels: Entries = {};
    for (const [key, level] of Object.entries(alternative.levels)) {
      if (fields.get(key)?.levels.some((l) => l.key === level)) levels[key] = level;
      else dropped.push(`${quoted(key)} = ${quoted(level)} in ${alternative.name}`);
    }
    return column(alternative.name, index, values, levels);
  });
  const extra = snapshot.alternatives.length - form.max_alternatives;
  if (extra > 0) dropped.push(`${extra} alternative${extra === 1 ? "" : "s"} past the ${form.max_alternatives}th`);
  while (columns.length < form.min_alternatives) columns.push(blankColumn(columns));

  const notes: string[] = [];
  if (snapshot.registry !== form.registry_version) {
    notes.push(
      `This link was made under registry ${snapshot.registry ?? "unknown"}; ` +
        `the page runs ${form.registry_version ?? "unknown"}.`,
    );
  }
  if (dropped.length > 0) notes.push(`Left out as unrecognised: ${dropped.join(", ")}.`);

  return { shortlist: { category: category.key, contexts, stakeholders, columns }, notes };
}

const isNumber = (text: string) => text.trim() !== "" && Number.isFinite(Number(text));

const isEntries = (value: unknown): value is Entries =>
  typeof value === "object" &&
  value !== null &&
  !Array.isArray(value) &&
  Object.values(value).every((v) => typeof v === "string");

function isSnapshot(value: unknown): value is Snapshot {
  if (typeof value !== "object" || value === null) return false;
  const s = value as Record<string, unknown>;
  return (
    (s.registry === null || typeof s.registry === "string") &&
    typeof s.category === "string" &&
    Array.isArray(s.contexts) &&
    s.contexts.every((key) => typeof key === "string") &&
    Array.isArray(s.stakeholders) &&
    s.stakeholders.every((key) => typeof key === "string") &&
    Array.isArray(s.alternatives) &&
    s.alternatives.length <= MAX_ALTERNATIVES_READ &&
    s.alternatives.every(
      (a: unknown) =>
        typeof a === "object" &&
        a !== null &&
        typeof (a as Record<string, unknown>).name === "string" &&
        isEntries((a as Record<string, unknown>).values) &&
        isEntries((a as Record<string, unknown>).levels),
    )
  );
}

async function transform(
  input: Uint8Array<ArrayBuffer>,
  stream: CompressionStream | DecompressionStream,
  limit = Number.POSITIVE_INFINITY,
): Promise<Uint8Array<ArrayBuffer>> {
  const reader = new Blob([input]).stream().pipeThrough(stream).getReader();
  const chunks: Uint8Array[] = [];
  let size = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    size += value.length;
    if (size > limit) {
      await reader.cancel();
      throw new Error("the link expands past the size any comparison needs");
    }
    chunks.push(value);
  }
  const joined = new Uint8Array(size);
  let offset = 0;
  for (const chunk of chunks) {
    joined.set(chunk, offset);
    offset += chunk.length;
  }
  return joined;
}

function toBase64Url(bytes: Uint8Array): string {
  let binary = "";
  for (const byte of bytes) binary += String.fromCharCode(byte);
  return btoa(binary).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

function fromBase64Url(text: string): Uint8Array<ArrayBuffer> {
  const binary = atob(text.replace(/-/g, "+").replace(/_/g, "/"));
  return Uint8Array.from(binary, (char) => char.charCodeAt(0));
}
