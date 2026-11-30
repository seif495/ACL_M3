import { Card, SectionHeading } from '../ui';
import { DataDisclosure } from './DataDisclosure';
import { ImportanceBars, type ImportanceItem } from './ImportanceBars';

// A one-off head-to-head with OpenFPL (github.com/daniegr/OpenFPL, MIT; paper arXiv 2508.09992), the
// strongest open-source FPL points model we know of: its authors report accuracy comparable to a
// leading paid forecast service. Both models predicted 70 gameweeks neither had trained on (2024-25
// GW1-32 and all of 2025-26), and every gameweek the Team of the Week's optimiser picked a squad from
// each one's predictions, scored with FPL's rules. Numbers from the OpenFPL benchmark (CI runs
// 46310629132 and 46312333126 on exp/openfpl-bench): the points model is the backtest's production
// ensemble (v4_trees05, refit protocol, seed-averaged), OpenFPL its released models with their own
// Understat inputs for 2024-25 and estimated ones for 2025-26. Static: rerun the benchmark before
// changing them.

const RUN_DATE = '30 Nov 2026';
const GAMEWEEKS = 70;
const WINS = 52;
const LEAD = { value: 7.4, low: 4.0, high: 10.7 };
/** The same comparison with the points model trained only on 2020-21..2023-24, as OpenFPL was. */
const LIKE_FOR_LIKE_LEAD = 6.8;
/** Average per gameweek over the 70. */
const SQUAD = { model: 68.1, openfpl: 60.7 };
const CAPTAIN = { model: 9.5, openfpl: 8.1 };

const SEASONS = [
  { season: '2024-25, GW1–32', gameweeks: 32, model: 71.8, openfpl: 69.1 },
  { season: '2025-26', gameweeks: 38, model: 65.0, openfpl: 53.7 },
];

const PAPER_URL = 'https://arxiv.org/abs/2508.09992';
const CODE_URL = 'https://github.com/daniegr/OpenFPL';

function bars(values: { model: number; openfpl: number }): ImportanceItem[] {
  return [
    { key: 'model', label: 'Pitch Me model', value: values.model, tone: 'accent' },
    { key: 'openfpl', label: 'OpenFPL', value: values.openfpl, tone: 'baseline' },
  ];
}

const linkClass = 'text-accent underline-offset-2 hover:underline';

export function ModelComparison() {
  return (
    <Card>
      <SectionHeading
        as="h2"
        size="md"
        title="How it compares"
        subtitle="Against OpenFPL, an open-source model whose authors report accuracy comparable to a leading paid forecast service."
      />

      <p className="flex flex-wrap items-baseline gap-x-2">
        <span className="font-display text-h2 font-bold text-gradient">+{LEAD.value.toFixed(1)}</span>
        <span className="text-data text-fg-muted">
          squad points a gameweek, ahead in {WINS} of {GAMEWEEKS} gameweeks
        </span>
      </p>
      <p className="mt-1 text-micro text-fg-subtle">
        Gameweeks neither model was trained on: 2024-25 GW1–32 and all of 2025-26, so the figures differ from the test above.
      </p>

      <div className="mt-4 space-y-5">
        <section aria-label="Squad points">
          <h3 className="text-micro font-semibold uppercase text-fg-muted">Squad points a gameweek</h3>
          <p className="mb-2 text-micro text-fg-subtle">
            The same optimiser picked a £100m squad from each model’s predictions, scored with FPL’s rules.
          </p>
          <ImportanceBars items={bars(SQUAD)} label="Average squad points a gameweek" digits={1} axis={false} />
        </section>
        <section aria-label="Captain pick">
          <h3 className="text-micro font-semibold uppercase text-fg-muted">Captain pick</h3>
          <p className="mb-2 text-micro text-fg-subtle">Actual points of each model’s top prediction, the next one if he didn’t play.</p>
          <ImportanceBars items={bars(CAPTAIN)} label="Average captain points a gameweek" digits={1} axis={false} />
        </section>
      </div>

      <p className="mt-4 text-data text-fg-muted">
        The Pitch Me model’s forecasts were also closer to what players scored, in both seasons.
      </p>

      <DataDisclosure summary="How the comparison was run">
        <table className="w-full text-left text-data">
          <caption className="sr-only">Average squad points a gameweek, by season</caption>
          <thead>
            <tr className="border-b border-line text-micro uppercase text-fg-subtle">
              <th scope="col" className="py-1.5 pr-2 font-semibold">Season</th>
              <th scope="col" className="py-1.5 pr-2 text-right font-semibold">Pitch Me model</th>
              <th scope="col" className="py-1.5 text-right font-semibold">OpenFPL</th>
            </tr>
          </thead>
          <tbody>
            {SEASONS.map((s) => (
              <tr key={s.season} className="border-b border-line last:border-0">
                <th scope="row" className="py-1.5 pr-2 font-normal text-fg-muted">
                  {s.season}
                  <span className="block text-micro text-fg-subtle">{s.gameweeks} gameweeks</span>
                </th>
                <td className="py-1.5 pr-2 text-right font-semibold text-fg">{s.model.toFixed(1)}</td>
                <td className="py-1.5 text-right text-fg-muted">{s.openfpl.toFixed(1)}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <ul className="mt-3 list-disc space-y-1.5 pl-4 text-data text-fg-muted">
          <li>
            Both models predicted only gameweeks they hadn’t been trained on. Trained on the same seasons as OpenFPL (2020-21 to 2023-24),
            the Pitch Me model still led by {LIKE_FOR_LIKE_LEAD.toFixed(1)} points a gameweek.
          </li>
          <li>
            Over all {GAMEWEEKS} gameweeks the lead is +{LEAD.low.toFixed(1)} to +{LEAD.high.toFixed(1)} points with 95% confidence.
          </li>
          <li>
            OpenFPL also reads Understat’s player numbers (shots, expected goals and the like). Understat went offline in November 2026, so
            for 2025-26 they were estimated from FPL’s own stats. On 2024-25, where both could be run, the estimates left OpenFPL’s accuracy
            unchanged and its squads no worse.
          </li>
          <li>
            Most of the lead comes from 2025-26. On the 32 gameweeks with OpenFPL’s own inputs it was 2.7 points, too small to be sure of
            on its own.
          </li>
          <li>
            OpenFPL’s{' '}
            <a href={PAPER_URL} target="_blank" rel="noopener noreferrer" className={linkClass}>
              paper
            </a>{' '}
            and{' '}
            <a href={CODE_URL} target="_blank" rel="noopener noreferrer" className={linkClass}>
              code
            </a>
            . Compared on {RUN_DATE}.
          </li>
        </ul>
      </DataDisclosure>
    </Card>
  );
}
