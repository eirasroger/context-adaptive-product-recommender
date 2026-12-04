import { useEffect, useState } from "react";

import { api, type Form, type FormCategory, type FormField, unwrap } from "../api/client";
import { Tip, type TipContent } from "../components/Tip";
import { unitText } from "../format";
import {
  type Scenario,
  scenariosOf,
  setFromAddress,
  type Shown,
  shortlistOf,
  situations,
  type StudySet,
  typical,
  type Value,
} from "./content";
import { forget, remember, rememberedSession } from "./session";
import { WallIllustration } from "./WallIllustration";

type Answers = Record<string, number | null>;
type Response = { scores: Answers; confidence: Answers; note: string };
type SaveState = { kind: "idle" | "saving" | "saved" | "failed"; detail?: string };
type Study = { code: string; session: string; order: Scenario[] };

const WALL_EXTENT = 80;
const CONFIDENT = 90;
const MINUTES_PER_SCENARIO = 2;

const whatItIs = (definition: string) => definition.split(/(?<=\.)\s+(?=[A-Z])/)[0] ?? definition;
const messageOf = (error: unknown) => (error instanceof Error ? error.message : String(error));

function formatValue(field: FormField, value: Value | undefined) {
  if (value === undefined) return "Not declared";
  if (field.levels.length > 0) return field.levels.find((level) => level.key === value)?.display_name ?? String(value);
  const number = Number(value);
  const magnitude = Math.abs(number);
  const decimals = magnitude === 0 || magnitude >= 100 ? 0 : magnitude >= 10 ? 1 : 2;
  return new Intl.NumberFormat("en-GB", { minimumFractionDigits: decimals, maximumFractionDigits: decimals }).format(number);
}

const COST_FAMILY = "cost";

const directionWords: Record<number, string> = { [-1]: "lower is better", 1: "higher is better", 0: "depends on the situation" };

/** What a value of this indicator usually is, and which way is better. */
function scaleNote(category: FormCategory, field: FormField) {
  if (field.levels.length > 0) {
    return `${field.levels[0]!.display_name} (worst) to ${field.levels.at(-1)!.display_name} (best)`;
  }
  const range = typical[category.key]?.[field.key];
  const words = directionWords[field.direction] ?? "";
  return range ? `Typical ${formatValue(field, range[0])} to ${formatValue(field, range[1])}, ${words}` : words;
}

function atypical(category: FormCategory, field: FormField, value: Value | undefined) {
  const range = typical[category.key]?.[field.key];
  if (!range || typeof value !== "number") return null;
  return value < range[0] ? "below typical" : value > range[1] ? "above typical" : null;
}

/** The fields experts see: the cost components become one total, which the page data carries as cost_total. */
function shownFields(category: FormCategory): FormField[] {
  const costs = category.fields.filter((field) => field.family === COST_FAMILY);
  if (costs.length === 0) return category.fields;
  const total: FormField = {
    ...costs[0]!,
    key: "cost_total",
    display_name: "Total cost",
    definition: "Product, labour and maintenance cost over the service life.",
    range: null,
  };
  const first = category.fields.indexOf(costs[0]!);
  const others = category.fields.filter((field) => field.family !== COST_FAMILY);
  return [...others.slice(0, first), total, ...others.slice(first)];
}

function familyGroups(category: FormCategory) {
  const groups = new Map<string, FormField[]>();
  for (const field of shownFields(category)) {
    groups.set(field.family, [...(groups.get(field.family) ?? []), field]);
  }
  return [...groups.values()];
}

const lettersOf = (scenario: Scenario) => shortlistOf(scenario).map((p) => p.letter);

const blankResponse = (letters: string[]): Response => {
  const empty = Object.fromEntries(letters.map((letter) => [letter, null]));
  return { scores: { ...empty }, confidence: { ...empty }, note: "" };
};

const isComplete = (response: Response | undefined) =>
  response !== undefined &&
  Object.values(response.scores).every((v) => v !== null) &&
  Object.values(response.confidence).every((v) => v !== null);

function scenarioTitle(form: Form, scenario: Scenario) {
  const category = form.categories.find((c) => c.key === scenario.category)!;
  const shown = scenario.contexts.length > 0 ? scenario.contexts : [category.default_context];
  const situation = shown.map((key) => category.contexts.find((c) => c.key === key)?.display_name ?? key).join(" + ");
  const stakeholder = form.stakeholders.find((s) => s.key === scenario.stakeholder)?.display_name ?? scenario.stakeholder;
  return { category, shown, situation, stakeholder };
}

/** A typed value beside the slider: digits only, capped at 100, committed as you type. */
function ScoreInput({ value, label, onChange }: { value: number | null; label: string; onChange: (value: number) => void }) {
  const [draft, setDraft] = useState<string | null>(null);
  const commit = (text: string) => {
    const digits = text.replace(/\D/g, "").slice(0, 3);
    if (digits === "") return setDraft("");
    const capped = Math.min(100, Number(digits));
    setDraft(String(capped));
    onChange(capped);
  };
  return (
    <input
      className="x-score-input"
      inputMode="numeric"
      placeholder="–"
      aria-label={label}
      value={draft ?? (value === null ? "" : String(value))}
      onFocus={(event) => event.target.select()}
      onChange={(event) => commit(event.target.value)}
      onBlur={() => setDraft(null)}
      onKeyDown={(event) => {
        if (event.key === "Enter") event.currentTarget.blur();
        if (event.key !== "ArrowUp" && event.key !== "ArrowDown") return;
        event.preventDefault();
        const next = Math.max(0, Math.min(100, (value ?? 50) + (event.key === "ArrowUp" ? 1 : -1)));
        setDraft(null);
        onChange(next);
      }}
    />
  );
}

function SliderRow({ label, hint, letters, answers, onChange }: {
  label: string;
  hint: string;
  letters: string[];
  answers: Answers;
  onChange: (letter: string, value: number) => void;
}) {
  return (
    <div className="x-slider-row">
      <div className="x-dock-label">
        <strong>{label}</strong>
        <span>{hint}</span>
      </div>
      {letters.map((letter) => {
        const value = answers[letter] ?? null;
        return (
          <div key={letter} className={`x-score${value === null ? " unset" : ""}`}>
            <span className="x-letter">{letter}</span>
            <input
              type="range"
              min={0}
              max={100}
              value={value ?? 50}
              aria-label={`${label} for product ${letter}`}
              onChange={(event) => onChange(letter, Number(event.target.value))}
            />
            <ScoreInput value={value} label={`${label} for product ${letter}, typed`} onChange={(typed) => onChange(letter, typed)} />
          </div>
        );
      })}
    </div>
  );
}

function Drawer({ title, onClose, children }: { title: string; onClose: () => void; children: React.ReactNode }) {
  return (
    <div className="x-drawer-backdrop" onClick={onClose}>
      <aside className="x-drawer" onClick={(event) => event.stopPropagation()} aria-label={title}>
        <div className="x-drawer-head">
          <h2>{title}</h2>
          <button onClick={onClose}>Close</button>
        </div>
        {children}
      </aside>
    </div>
  );
}

function Guide({ category, onClose }: { category: FormCategory; onClose: () => void }) {
  const reference = category.contexts.find((context) => context.key === category.default_context);
  return (
    <Drawer title="Guide" onClose={onClose}>
      <h3>How to score</h3>
      <p>
        Score each product from 0 to 100 for how well it suits this situation and this decision-maker. Close scores
        mean you see little difference; a large gap means a clear preference. Then set how confident you are in each
        score.
      </p>
      <p>{category.eligibility_precondition}</p>
      {reference && (
        <>
          <h3>Reference case: {reference.display_name}</h3>
          <p>{situations[category.key]?.[reference.key]}</p>
        </>
      )}
      <h3>Indicators, per {unitText(category.functional_unit_symbol)}</h3>
      <dl>
        {shownFields(category).map((field) => (
          <div key={field.key}>
            <dt>
              {field.display_name} {field.unit && <span className="x-muted">{unitText(field.unit)}</span>}
            </dt>
            <dd>
              {whatItIs(field.definition)} <span className="x-muted">{scaleNote(category, field)}.</span>
            </dd>
          </div>
        ))}
      </dl>
    </Drawer>
  );
}

function Overview({ form, order, index, responses, onJump, onClose }: {
  form: Form;
  order: Scenario[];
  index: number;
  responses: Record<string, Response>;
  onJump: (index: number) => void;
  onClose: () => void;
}) {
  const done = order.filter((s) => isComplete(responses[s.id])).length;
  return (
    <Drawer title="Overview" onClose={onClose}>
      <p className="x-overview-count">{done} of {order.length} scored</p>
      <ol className="x-overview">
        {order.map((scenario, i) => {
          const { category, situation, stakeholder } = scenarioTitle(form, scenario);
          const first = i === 0 || order[i - 1]!.category !== scenario.category;
          const state = i === index ? "current" : isComplete(responses[scenario.id]) ? "done" : "open";
          return (
            <li key={scenario.id}>
              {first && <h3>{category.display_name}</h3>}
              <button className={`x-overview-item ${state}`} onClick={() => onJump(i)}>
                <span className="x-dot" aria-label={state} />
                <span className="x-overview-number">{i + 1}</span>
                <span className="x-overview-text">
                  <strong>{situation}</strong>
                  <span>{stakeholder}</span>
                </span>
              </button>
            </li>
          );
        })}
      </ol>
    </Drawer>
  );
}

function SaveIndicator({ state }: { state: SaveState }) {
  if (state.kind === "idle") return null;
  const text = { saving: "Saving", saved: "Saved", failed: "Not saved" }[state.kind];
  return <span className={`x-save ${state.kind}`} title={state.detail}>{text}</span>;
}

function ScenarioScreen({ form, scenario, position, total, response, saveState, onChange, onBack, onNext, onOverview }: {
  form: Form;
  scenario: Scenario;
  position: number;
  total: number;
  response: Response;
  saveState: SaveState;
  onChange: (response: Response) => void;
  onBack: () => void;
  onNext: () => void;
  onOverview: () => void;
}) {
  const { category, shown, situation, stakeholder } = scenarioTitle(form, scenario);
  const stakeholderText = form.stakeholders.find((s) => s.key === scenario.stakeholder)?.definition;
  const shortlist = shortlistOf(scenario);
  const letters = shortlist.map((p) => p.letter);
  const [noting, setNoting] = useState(response.note !== "");
  const [guideOpen, setGuideOpen] = useState(false);
  const [tip, setTip] = useState<TipContent | null>(null);

  const columns = { gridTemplateColumns: `260px repeat(${shortlist.length}, minmax(150px, 1fr))` };
  const complete = isComplete(response);
  const hiddenFor = (letter: string) => new Set(scenario.hidden[letter] ?? []);

  const explain = (title: string, body: string) => (event: React.MouseEvent) =>
    setTip({ x: event.clientX, y: event.clientY, title, body });
  const explainProduct = (product: Shown) =>
    explain(`Product ${product.letter}`, product.layers.map((l) => `${l.mm} mm ${l.label}`).join(" · "));

  return (
    <div className="x-wrap">
      <header className="x-top">
        <div className="x-study">
          <strong>Expert study</strong>
          <span>{category.display_name}</span>
        </div>
        <div className="x-step">
          <SaveIndicator state={saveState} />
          <span>{position} / {total}</span>
          <div className="x-progress"><span style={{ width: `${(100 * position) / total}%` }} /></div>
        </div>
        <button onClick={onOverview}>Overview</button>
        <button onClick={() => setGuideOpen(true)}>Guide</button>
      </header>

      <section className="x-scenario">
        <div>
          <span className="x-kicker">Situation</span>
          <h1>{situation}</h1>
          {shown.map((key) => <p key={key}>{situations[scenario.category]?.[key]}</p>)}
        </div>
        <div>
          <span className="x-kicker">Decision-maker</span>
          <h1>{stakeholder}</h1>
          <p>{stakeholderText}</p>
        </div>
      </section>

      <section className="x-table card">
        <div className="x-grid" style={columns}>
          <div className="x-corner">Per {unitText(category.functional_unit_symbol)}, installed</div>
          {shortlist.map((p) => (
            <div key={p.letter} className="x-head" onMouseMove={explainProduct(p)} onMouseLeave={() => setTip(null)}>
              <div className="x-figure"><WallIllustration layers={p.layers} extent={WALL_EXTENT} /></div>
              <div className="x-name-line">
                <span className="x-letter">{p.letter}</span>
                <span className="x-title">{p.title}</span>
              </div>
              <span className="x-buildup">
                {p.buildUp.split(" · ").map((part) => (
                  <span key={part}>{part}</span>
                ))}
              </span>
            </div>
          ))}

          {familyGroups(category).map((group, g) =>
            group.map((field, i) => (
              <div key={field.key} className={`x-row${i === 0 && g > 0 ? " x-family-start" : ""}`}>
                <div
                  className="x-label"
                  onMouseMove={explain(field.display_name, whatItIs(field.definition))}
                  onMouseLeave={() => setTip(null)}
                >
                  <span>{field.display_name}</span>
                  {field.unit && <span className="x-unit">{unitText(field.unit)}</span>}
                  <span className="x-scale">{scaleNote(category, field)}</span>
                </div>
                {shortlist.map((p) => {
                  const hidden = hiddenFor(p.letter).has(field.key);
                  const value = hidden ? undefined : p.values[field.key];
                  const flag = atypical(category, field, value);
                  return (
                    <div key={p.letter} className={`x-value${hidden ? " x-unknown" : ""}`}>
                      {formatValue(field, value)}
                      {flag && <span className="x-atypical">{flag}</span>}
                    </div>
                  );
                })}
              </div>
            )),
          )}
        </div>
      </section>

      <section className="x-dock card" aria-label="Your scores">
        <div className="x-grid" style={columns}>
          <SliderRow
            label="Score"
            hint="0 unsuitable · 100 ideal"
            letters={letters}
            answers={response.scores}
            onChange={(letter, value) => onChange({ ...response, scores: { ...response.scores, [letter]: value } })}
          />
          <SliderRow
            label="Confidence"
            hint="0 a guess · 100 certain"
            letters={letters}
            answers={response.confidence}
            onChange={(letter, value) => onChange({ ...response, confidence: { ...response.confidence, [letter]: value } })}
          />
        </div>
        <div className="x-actions">
          {noting ? (
            <input
              className="x-note"
              autoFocus
              value={response.note}
              onChange={(event) => onChange({ ...response, note: event.target.value })}
              placeholder="Optional note: what decided it?"
            />
          ) : (
            <button className="x-link" onClick={() => setNoting(true)}>Add a note</button>
          )}
          <button
            className="x-link x-all"
            onClick={() => onChange({ ...response, confidence: Object.fromEntries(letters.map((l) => [l, CONFIDENT])) })}
          >
            Confident in all ({CONFIDENT})
          </button>
          <button disabled={position === 1} onClick={onBack}>Back</button>
          <button
            className="primary"
            disabled={!complete}
            title={complete ? "" : "Set a score and a confidence for every product"}
            onClick={onNext}
          >
            {position === total ? "Finish" : "Next"}
          </button>
        </div>
      </section>

      {guideOpen && <Guide category={category} onClose={() => setGuideOpen(false)} />}
      <Tip tip={tip} />
    </div>
  );
}

const purpose: Record<StudySet, { title: string; use: string }> = {
  validation: {
    title: "Expert validation",
    use: "Your scores are the reference used to check a recommendation model's results.",
  },
  labelling: {
    title: "Expert labelling",
    use: "Your scores are used as expert labels to train a recommendation model.",
  },
};

function Welcome({ set, pool, resumable, failure, busy, onStart }: {
  set: StudySet;
  pool: Scenario[];
  resumable: boolean;
  failure: string;
  busy: boolean;
  onStart: (code: string, fresh: boolean) => void;
}) {
  const total = pool.length;
  const [code, setCode] = useState("");

  return (
    <div className="x-wrap x-welcome">
      <span className="x-kicker">Expert study</span>
      <h1>{purpose[set].title}</h1>
      <p className="x-lead">
        Each scenario shows a shortlist of wall systems, a situation and a decision-maker. You score how well each
        product suits them. {purpose[set].use}
      </p>
      <dl className="x-facts">
        <div>
          <dt>Scenarios</dt>
          <dd>{total}</dd>
        </div>
        <div>
          <dt>Time</dt>
          <dd>About {Math.round((total * MINUTES_PER_SCENARIO) / 10) * 10} min</dd>
          <dd className="x-fact-note">Stop and resume whenever you like</dd>
        </div>
        <div>
          <dt>Privacy</dt>
          <dd>Anonymous</dd>
          <dd className="x-fact-note">No name or email is stored</dd>
        </div>
      </dl>
      <ol className="x-welcome-steps">
        <li>Read the situation and the decision-maker.</li>
        <li>Compare the products. Hover over an indicator for its meaning; the Guide explains every one.</li>
        <li>Score each product from 0 to 100. Close scores mean little difference; a large gap means a clear preference.</li>
        <li>Set how confident you are in each score.</li>
      </ol>
      <p className="x-muted">Answers are saved as you go. Come back with the same browser to continue where you stopped.</p>
      <form
        className="x-welcome-form"
        onSubmit={(event) => {
          event.preventDefault();
          onStart(code.trim(), !resumable);
        }}
      >
        <label>
          Access code
          <input value={code} onChange={(event) => setCode(event.target.value)} autoComplete="off" required />
        </label>
        <button className="primary" type="submit" disabled={busy || code.trim() === "" || total === 0}>
          {resumable ? "Continue" : "Start"}
        </button>
      </form>
      {total === 0 && <p className="x-muted">No scenarios are open yet.</p>}
      {failure && <p className="x-error">{failure}</p>}
    </div>
  );
}

function Finished({ onReview }: { onReview: () => void }) {
  return (
    <div className="x-wrap x-finished">
      <h1>Thank you</h1>
      <p>Every scenario is scored and saved. You can close this page.</p>
      <button onClick={onReview}>Review your answers</button>
    </div>
  );
}

function Choose() {
  return (
    <div className="x-wrap x-welcome">
      <span className="x-kicker">Expert study</span>
      <h1>Choose your study</h1>
      <nav className="x-choices">
        {(["validation", "labelling"] as const).map((key) => (
          <a key={key} href={`?set=${key}`}>
            <span>
              <strong>{purpose[key].title}</strong>
              <span>{purpose[key].use}</span>
            </span>
            <span className="x-arrow" aria-hidden="true">→</span>
          </a>
        ))}
      </nav>
    </div>
  );
}

export function ExpertApp() {
  const set = setFromAddress();
  const pool = set ? scenariosOf(set) : [];
  const [form, setForm] = useState<Form | null>(null);
  const [loadFailure, setLoadFailure] = useState("");
  const [study, setStudy] = useState<Study | null>(null);
  const [startFailure, setStartFailure] = useState("");
  const [starting, setStarting] = useState(false);
  const [index, setIndex] = useState(0);
  const [finished, setFinished] = useState(false);
  const [responses, setResponses] = useState<Record<string, Response>>({});
  const [saveState, setSaveState] = useState<SaveState>({ kind: "idle" });
  const [overviewOpen, setOverviewOpen] = useState(false);

  useEffect(() => {
    unwrap(api.GET("/api/explore/form")).then(setForm, (error: unknown) => setLoadFailure(messageOf(error)));
  }, []);

  useEffect(() => {
    window.scrollTo({ top: 0 });
  }, [index, finished]);

  async function start(code: string, fresh: boolean) {
    if (!set) return;
    setStarting(true);
    setStartFailure("");
    const header = { params: { header: { "x-study-code": code } } };
    try {
      const stored = rememberedSession(set);
      const saved =
        !fresh && stored
          ? await unwrap(api.GET("/api/study/sessions/{session}", { params: { path: { session: stored }, header: { "x-study-code": code } } }))
          : await unwrap(api.POST("/api/study/sessions", header));
      if (fresh) forget(set);
      remember(set, saved.session);
      const restored = saved.responses as Record<string, Response>;
      const next = pool.findIndex((s) => !isComplete(restored[s.id]));
      setResponses(restored);
      setIndex(next === -1 ? pool.length - 1 : next);
      setFinished(next === -1);
      setStudy({ code, session: saved.session, order: pool });
    } catch (error) {
      setStartFailure(messageOf(error));
    } finally {
      setStarting(false);
    }
  }

  async function save(scenario: Scenario) {
    const response = responses[scenario.id];
    if (!study || !isComplete(response)) return;
    setSaveState({ kind: "saving" });
    try {
      await unwrap(
        api.POST("/api/study/sessions/{session}/{scenario}", {
          params: { path: { session: study.session, scenario: scenario.id }, header: { "x-study-code": study.code } },
          body: response as { scores: Record<string, number>; confidence: Record<string, number>; note: string },
        }),
      );
      setSaveState({ kind: "saved" });
    } catch (error) {
      setSaveState({ kind: "failed", detail: messageOf(error) });
    }
  }

  if (loadFailure) return <p className="x-wrap x-muted">The study could not load: {loadFailure}</p>;
  if (!form) return <p className="x-wrap x-muted">Loading.</p>;
  if (!set) return <Choose />;
  if (!study) {
    return (
      <Welcome
        set={set}
        pool={pool}
        resumable={rememberedSession(set) !== null}
        failure={startFailure}
        busy={starting}
        onStart={start}
      />
    );
  }
  if (finished) return <Finished onReview={() => setFinished(false)} />;

  const scenario = study.order[index]!;
  const response = responses[scenario.id] ?? blankResponse(lettersOf(scenario));
  const move = (target: number) => {
    void save(scenario);
    setOverviewOpen(false);
    if (target >= study.order.length) setFinished(true);
    else setIndex(Math.max(0, target));
  };

  return (
    <>
      <ScenarioScreen
        key={scenario.id}
        form={form}
        scenario={scenario}
        position={index + 1}
        total={study.order.length}
        response={response}
        saveState={saveState}
        onChange={(next) => setResponses((current) => ({ ...current, [scenario.id]: next }))}
        onBack={() => move(index - 1)}
        onNext={() => move(index + 1)}
        onOverview={() => setOverviewOpen(true)}
      />
      {overviewOpen && (
        <Overview
          form={form}
          order={study.order}
          index={index}
          responses={responses}
          onJump={move}
          onClose={() => setOverviewOpen(false)}
        />
      )}
    </>
  );
}
