import { useId, useState, type ReactNode } from 'react';
import { ArrowLeftRight, ArrowUp, CalendarClock, CheckCircle2, FlaskConical, Lock, Radio, type LucideIcon } from 'lucide-react';
import {
  handleApiError,
  isNotFoundError,
  type MlManagerGameweek,
  type MlManagerGameweekRef,
  type MlManagerHistoryRow,
  type MlManagerView,
  type ShadowManagerInfo,
} from '../../services/api';
import { cn } from '../../utils/cn';
import {
  Button,
  Card,
  Chip,
  Countdown,
  DataTable,
  EmptyState,
  ErrorState,
  Pitch,
  PitchPlayer,
  PitchRow,
  SectionHeading,
  Select,
  Skeleton,
  StatCard,
  type Column,
} from '../ui';
import { formatDateTime, signed } from '../explain/format';
import { PITCH_LINES } from './pitchLines';
import { usePlayerDialog } from '../../hooks/usePlayerDialog';
import { ShareImageButton } from '../share/ShareImage';
import { useExportPhoto } from '../share/exportPhoto';
import { useExport } from '../share/exportContext';
import { PointsChart } from './MlManagerChart';
import { BenchCard, ChipsPanel, MovesCard } from './MlManagerPanels';
import { MlManagerTable } from './MlManagerTable';
import {
  CHIP_NAMES,
  captainMultiplier,
  formationOf,
  lineupOf,
  money,
  nextFreeTransfers,
  opponentsOf,
  plural,
  rankText,
  shownProjection,
  teamValueOf,
  topShare,
  unlimitedTransfers,
  type Lineup,
} from './mlManagerFormat';

// "ML manager" view of the Team of the Week page: a season-long team the points model runs under
// the game's rules from GW9 on (transfers, hits, chips), compared with the managers who started
// that same gameweek. The backend plans, locks and scores each gameweek; this only lays it out.
// The beta shadow manager uses the same view (`shadow`): it plays like the ML manager but also follows
// what skilled FPL managers own, and may be merged into the ML manager later.

/** What the gameweek on show is: a plan that can still change, a locked team, or a scored one. */
// live: locked, with a provisional result (FPL's live points, or the matches finished so far) until
// the pipeline scores it.
type Phase = 'planned' | 'locked' | 'live' | 'scored';
const hasPoints = (phase: Phase) => phase === 'scored' || phase === 'live';

const multiplierWord = (m: number) => (m === 3 ? 'tripled' : 'doubled');

/** Small round badge on a pitch photo (give it a label: it's the only text). */
function PhotoMarker({ icon: Icon, label, tone }: { icon: LucideIcon; label: string; tone: 'accent' | 'accent-2' }) {
  return (
    <span
      title={label}
      className={cn(
        'inline-flex h-5 w-5 shrink-0 items-center justify-center rounded-full text-accent-on ring-1 ring-fg/70',
        tone === 'accent' ? 'bg-accent' : 'bg-accent-2',
      )}
    >
      <Icon className="h-3.5 w-3.5" strokeWidth={3} aria-hidden="true" />
      <span className="sr-only">{label}</span>
    </span>
  );
}

/** A button to the other gameweek worth seeing: the live one from a plan, the plan from a live one. */
interface Jump {
  gameweek: number;
  label: string;
  onClick: () => void;
}

interface StatusBannerProps {
  gw: MlManagerGameweek;
  phase: Phase;
  nextDeadline: string | null;
  jump?: Jump | null;
}

function StatusBanner({ gw, phase, nextDeadline, jump }: StatusBannerProps) {
  const deadline = formatDateTime(gw.deadline);
  const plannedAt = formatDateTime(gw.planned_at);
  let icon: ReactNode;
  let title: ReactNode;
  let detail: ReactNode;
  let side: ReactNode = null;

  if (phase === 'planned') {
    icon = <CalendarClock className="h-6 w-6" aria-hidden="true" />;
    title = (
      <>
        Planned for GW{gw.gameweek}
        <span className="font-normal text-fg-muted"> – can change until the deadline{deadline ? `, ${deadline}` : ''}</span>
      </>
    );
    detail = `Replanned after every data update with the latest predictions and team news; the last plan before the deadline is the one that counts.${plannedAt ? ` Last planned ${plannedAt}.` : ''}`;
    if (gw.deadline) {
      side = (
        <div className="shrink-0 sm:text-right">
          <p className="text-micro font-semibold uppercase text-fg-subtle">Deadline in</p>
          <Countdown target={gw.deadline} passedLabel="Deadline passed" />
        </div>
      );
    }
  } else if (phase === 'live') {
    const result = gw.result;
    const at = result?.live ? new Date(result.live.fetched_at) : null;
    icon = <Radio className="h-6 w-6" aria-hidden="true" />;
    if (result?.finished) {
      title = (
        <>
          GW{gw.gameweek} finished: {plural(result.points, 'point')}
          {result.gw_average != null && <span className="font-normal text-fg-muted"> against an average of {result.gw_average}</span>}
        </>
      );
      detail = 'Every match is played. The score is final once FPL has added the last bonus points and checked the gameweek.';
    } else {
      title = (
        <>
          GW{gw.gameweek} live: {result ? plural(result.points, 'point') : '–'} so far
          <span className="font-normal text-fg-muted"> – the team locked at the deadline{deadline ? ` (${deadline})` : ''}</span>
        </>
      );
      detail = at
        ? `FPL's live points, updated ${at.toLocaleTimeString(undefined, { hour: '2-digit', minute: '2-digit' })} and every minute while matches are on. Bonus points appear once FPL adds them, auto-subs once a player's matches are over; the gameweek is scored for good when FPL finishes it.`
        : 'Points from the matches finished so far, updated every minute. Bonus points appear once FPL adds them, auto-subs once a player’s matches are over.';
      side = (
        <Chip tone="danger" className="shrink-0">
          Live
        </Chip>
      );
    }
  } else if (phase === 'locked') {
    icon = <Lock className="h-6 w-6" aria-hidden="true" />;
    title = (
      <>
        Locked for GW{gw.gameweek}
        <span className="font-normal text-fg-muted"> – the deadline passed{deadline ? ` (${deadline})` : ''}</span>
      </>
    );
    detail = 'This is the team that plays: nothing changes after the deadline. Its points are counted once every match of the gameweek has finished.';
  } else {
    const result = gw.result;
    icon = <CheckCircle2 className="h-6 w-6" aria-hidden="true" />;
    title = (
      <>
        GW{gw.gameweek} scored: {result ? plural(result.points, 'point') : '–'}
        {result?.gw_average != null && <span className="font-normal text-fg-muted"> against an average of {result.gw_average}</span>}
      </>
    );
    const next = formatDateTime(nextDeadline);
    detail = next
      ? `The plan for the next gameweek appears after the next data update, before the ${next} deadline.`
      : 'The plan for the next gameweek appears after the next data update.';
  }

  return (
    <Card tone="brand" className="flex flex-col gap-3 sm:flex-row sm:items-center">
      <div className="flex min-w-0 flex-1 items-start gap-3">
        <span className="mt-0.5 shrink-0 text-accent">{icon}</span>
        <div className="min-w-0">
          <p className="font-display text-h3 font-bold text-fg">{title}</p>
          <p className="mt-0.5 text-data text-fg-muted">{detail}</p>
        </div>
      </div>
      {(side || jump) && (
        <div className="flex shrink-0 flex-wrap items-center gap-3 sm:flex-col sm:items-end">
          {side}
          {jump && (
            <Button variant="secondary" size="sm" onClick={jump.onClick}>
              {jump.label}
            </Button>
          )}
        </div>
      )}
    </Card>
  );
}

/** The shadow manager's beta note: what it is, that it may be merged, and what this plan used. */
function BetaNote({ info }: { info?: ShadowManagerInfo }) {
  return (
    <Card className="flex items-start gap-3">
      <FlaskConical className="mt-0.5 h-6 w-6 shrink-0 text-accent-2" aria-hidden="true" />
      <div className="min-w-0 space-y-1">
        <p className="flex flex-wrap items-center gap-2 font-display text-h3 font-bold text-fg">
          Shadow manager <Chip tone="info">Beta</Chip>
        </p>
        <p className="text-data text-fg-muted">
          A test version of the ML manager. It plays the same way, but also favours players that skilled FPL managers
          own: people with at least two top-100,000 finishes in the last five seasons. If it keeps scoring more, it may
          be merged into the original ML manager later.
        </p>
        {info && (
          <p className="text-data text-fg-subtle">
            It took over a copy of the ML manager&rsquo;s team in GW{info.since}, so both started level.
            {info.managers != null && info.ownership_gameweek != null
              ? ` This gameweek’s plan used ${info.managers} managers’ teams from GW${info.ownership_gameweek}.`
              : ' No skilled managers’ teams were available for this gameweek’s plan, so it used the model alone.'}
          </p>
        )}
      </div>
    </Card>
  );
}

function ManagerPitch({ gw, lineup, phase, name }: { gw: MlManagerGameweek; lineup: Lineup; phase: Phase; name: string }) {
  const dialog = usePlayerDialog();
  // In the shared image: photos through the proxy, no click targets
  const { exporting } = useExport();
  const photoOf = useExportPhoto();
  const bought = new Set(gw.transfers.map((t) => t.in.element));
  const label =
    hasPoints(phase)
      ? `${name}’s team for gameweek ${gw.gameweek}, after automatic substitutions${phase === 'live' ? ', live' : ''}`
      : `${name}’s team for gameweek ${gw.gameweek}, ${phase === 'planned' ? 'as planned' : 'as locked at the deadline'}`;

  return (
    <Pitch label={label}>
      {PITCH_LINES.map((line) => (
        <PitchRow key={line.position} label={line.label}>
          {lineup.xi
            .filter((p) => p.position === line.position)
            .map((p) => {
              const projection = shownProjection(p, gw);
              const replaced = lineup.cameOnFor.get(p.element);
              let value: ReactNode;
              let detail: ReactNode;
              let marker: ReactNode;

              if (hasPoints(phase)) {
                const r = lineup.results.get(p.element);
                const m = Math.max(1, r?.multiplier ?? 1);
                const counted = r?.points != null ? r.points * m : null;
                value = (
                  <>
                    <span aria-hidden="true" className="text-data font-extrabold tabular-nums">
                      {counted ?? '–'}
                    </span>
                    <span className="sr-only">
                      {counted == null || r?.points == null
                        ? 'No points recorded'
                        : `${counted} points${m > 1 ? ` (${r.points} ${multiplierWord(m)})` : ''}`}
                    </span>
                  </>
                );
                detail =
                  projection != null ? (
                    <>
                      <span aria-hidden="true">pred {projection.toFixed(1)}</span>
                      <span className="sr-only">, predicted {projection.toFixed(1)}</span>
                    </>
                  ) : undefined;
                marker = replaced ? (
                  <PhotoMarker icon={ArrowUp} tone="accent" label={`Came off the bench for ${replaced.name}`} />
                ) : undefined;
              } else {
                value = (
                  <>
                    <span aria-hidden="true">{projection != null ? `${projection.toFixed(1)} pts` : '–'}</span>
                    <span className="sr-only">
                      {projection == null
                        ? 'No projection'
                        : `projected ${projection.toFixed(1)} points${p.captain ? ` (${multiplierWord(captainMultiplier(gw))})` : ''}`}
                    </span>
                  </>
                );
                detail =
                  p.skilled_share != null ? (
                    <>
                      <span aria-hidden="true">own {Math.round(p.skilled_share * 100)}%</span>
                      <span className="sr-only">, owned by {Math.round(p.skilled_share * 100)}% of skilled managers</span>
                    </>
                  ) : (
                    <>
                      <span className="sr-only">, price </span>
                      {money(p.now_cost)}
                    </>
                  );
                marker = bought.has(p.element) ? (
                  <PhotoMarker icon={ArrowLeftRight} tone="accent-2" label="Bought this gameweek" />
                ) : undefined;
              }

              return (
                // No availability tint: the payload has none, and the reason line covers team news.
                <PitchPlayer
                  key={p.element}
                  name={p.name}
                  displayName={p.web_name}
                  team={p.team}
                  photo={photoOf(p.photo)}
                  opponents={opponentsOf(p)}
                  captain={p.captain}
                  viceCaptain={p.vice_captain}
                  marker={marker}
                  value={value}
                  detail={detail}
                  onClick={
                    dialog && !exporting
                      ? () => dialog.openPlayer({ name: p.name, team: p.team, position: p.position, photo: p.photo })
                      : undefined
                  }
                  actionLabel={`${p.name}: show stats`}
                />
              );
            })}
        </PitchRow>
      ))}
    </Pitch>
  );
}

function GameweekStats({ gw, phase, maxFreeTransfers, isStart }: { gw: MlManagerGameweek; phase: Phase; maxFreeTransfers: number; isStart: boolean }) {
  const next = nextFreeTransfers(gw, maxFreeTransfers);
  const result = hasPoints(phase) ? gw.result : null;

  let pointsDetail: string;
  if (gw.hit_cost > 0) pointsDetail = `After a −${gw.hit_cost} hit`;
  else if (gw.chip === '3xc') pointsDetail = 'Captain counted three times';
  else if (gw.chip === 'bboost') pointsDetail = 'All 15 players count';
  else pointsDetail = 'Captain counted twice';

  return (
    <div className="grid grid-cols-2 gap-3">
      {result ? (
        <StatCard
          label={phase === 'live' ? 'Points so far' : 'Points'}
          value={result.points}
          detail={
            result.hit_cost > 0
              ? `${result.gross} before a −${result.hit_cost} hit`
              : phase === 'live' && result.gw_average == null
                ? 'Provisional, while matches are on'
                : `Average ${result.gw_average ?? '–'} · highest ${result.gw_highest ?? '–'}`
          }
          highlight
        />
      ) : (
        <StatCard
          label="Projected"
          value={gw.projected_points != null ? gw.projected_points.toFixed(1) : '–'}
          detail={pointsDetail}
          highlight
        />
      )}
      <StatCard
        label="Free transfers"
        value={unlimitedTransfers(gw) ? <span className="text-h3">Unlimited</span> : gw.free_transfers}
        detail={
          isStart
            ? `Free starting squad · ${next} next GW`
            : unlimitedTransfers(gw) && gw.chip
              ? `${CHIP_NAMES[gw.chip]} · ${next} next GW`
              : `${plural(gw.transfers_made, 'transfer')} · ${next} next GW`
        }
      />
      <StatCard
        label="Bank"
        value={money(gw.bank_after)}
        detail={gw.bank_before !== gw.bank_after ? `${money(gw.bank_before)} before transfers` : 'Left to spend'}
      />
      <StatCard label="Team value" value={money(teamValueOf(gw))} detail="Squad at current prices" />
    </div>
  );
}

function SeasonSummary({ view, live }: { view: MlManagerView; live?: { gameweek: number; points: number } | null }) {
  const { totals, history } = view;
  const versus = view.shadow?.versus;
  const league = totals.league;
  const best = history.reduce<MlManagerHistoryRow | null>((b, r) => (b == null || r.points > b.points ? r : b), null);
  const scoredAny = totals.gameweeks > 0;
  const top = topShare(league?.percentile);

  return (
    <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
      <StatCard
        label={versus ? `Points since GW${view.start_gameweek}` : 'Season points'}
        value={scoredAny ? totals.points : '–'}
        detail={
          (scoredAny ? `${plural(totals.gameweeks, 'gameweek')} since GW${view.start_gameweek}` : `First points after GW${view.start_gameweek}`) +
          (live ? ` · ${signed(live.points, 0)} so far in GW${live.gameweek}` : '')
        }
        highlight
      />
      {versus ? (
        <StatCard
          label="vs ML manager"
          value={versus.gameweeks.length > 0 ? signed(versus.difference, 0) : '–'}
          detail={
            versus.gameweeks.length > 0
              ? `${versus.shadow} against ${versus.ml_manager} points`
              : `First comparison after GW${view.start_gameweek}`
          }
        />
      ) : (
        <StatCard
          label={`Rank among GW${view.start_gameweek} starters`}
          value={league ? rankText(league.rank) : '–'}
          detail={league ? `of ${rankText(league.size)}${top ? ` · ${top}` : ''}` : 'Not available yet'}
        />
      )}
      <StatCard
        label="vs average"
        value={totals.vs_average != null ? signed(totals.vs_average, 0) : '–'}
        detail={totals.vs_average != null ? 'Against the average manager, summed' : 'Not available yet'}
      />
      <StatCard label="Best gameweek" value={best ? best.points : '–'} detail={best ? `GW${best.gameweek}` : 'Not available yet'} />
    </div>
  );
}

function HistoryTable({ history, shadow }: { history: MlManagerHistoryRow[]; shadow?: ShadowManagerInfo }) {
  const rows = [...history].reverse(); // newest first
  const original = new Map(shadow?.versus.gameweeks.map((g) => [g.gameweek, g.ml_manager]));

  // The shadow manager isn't ranked by FPL: its rows show the ML manager's points instead.
  const comparison: Column<MlManagerHistoryRow> = shadow
    ? {
        key: 'original',
        header: 'ML mgr',
        description: 'The ML manager’s points in the same gameweek',
        align: 'right',
        render: (r) => <span className="text-fg-muted">{original.get(r.gameweek) ?? '–'}</span>,
      }
    : {
        key: 'rank',
        header: 'Rank',
        description: 'Rank among the managers who started in the same gameweek',
        align: 'right',
        hideBelow: 'md',
        render: (r) =>
          r.league_rank != null ? (
            <span>
              {rankText(r.league_rank)}
              {topShare(r.percentile) && <span className="block text-micro text-fg-subtle">{topShare(r.percentile)}</span>}
            </span>
          ) : (
            <span className="text-fg-subtle">–</span>
          ),
      };

  const columns: Column<MlManagerHistoryRow>[] = [
    {
      key: 'gameweek',
      header: 'GW',
      description: 'Gameweek',
      sticky: true,
      render: (r) => (
        <span className="flex items-center gap-1.5">
          <span className="font-semibold">GW{r.gameweek}</span>
          {r.chip && <Chip tone="info">{CHIP_NAMES[r.chip]}</Chip>}
        </span>
      ),
    },
    {
      key: 'points',
      header: 'Pts',
      description: 'Points, after any hit',
      align: 'right',
      render: (r) => (
        <span className="font-bold">
          {r.points}
          {r.hit_cost > 0 && (
            <span className="ml-1 text-micro font-semibold text-danger">
              <span aria-hidden="true">−{r.hit_cost}</span>
              <span className="sr-only"> (after a {r.hit_cost}-point hit)</span>
            </span>
          )}
        </span>
      ),
    },
    {
      key: 'average',
      header: 'Avg',
      description: 'Average manager’s points',
      align: 'right',
      hideBelow: 'sm',
      render: (r) => <span className="text-fg-muted">{r.gw_average ?? '–'}</span>,
    },
    {
      key: 'diff',
      header: '+/−',
      description: 'Points minus the average',
      align: 'right',
      render: (r) => {
        if (r.gw_average == null) return <span className="text-fg-subtle">–</span>;
        const diff = r.points - r.gw_average;
        return <span className={cn('font-semibold', diff > 0 ? 'text-accent' : diff < 0 ? 'text-danger' : 'text-fg-muted')}>{signed(diff, 0)}</span>;
      },
    },
    {
      key: 'captain',
      header: 'Captain',
      hideBelow: 'md',
      render: (r) => <span className="text-fg-muted">{r.captain ?? '–'}</span>,
    },
    {
      key: 'transfers',
      header: 'TR',
      description: 'Transfers made',
      align: 'right',
      hideBelow: 'sm',
      render: (r) => <span className="text-fg-muted">{r.transfers}</span>,
    },
    {
      key: 'total',
      header: 'Total',
      description: 'Season total',
      align: 'right',
      render: (r) => <span className="font-semibold">{r.total}</span>,
    },
    comparison,
    {
      key: 'value',
      header: 'Value',
      description: 'Team value at current prices, and the bank (£m)',
      align: 'right',
      hideBelow: 'lg',
      render: (r) => (
        <span className="text-fg-muted">
          {money(r.team_value)}
          <span className="block text-micro text-fg-subtle">bank {money(r.bank)}</span>
        </span>
      ),
    },
  ];

  return (
    <DataTable
      caption={`The ${shadow ? 'shadow' : 'ML'} manager’s gameweeks, newest first: points after hits, the average manager’s points, captain, transfers, total, ${shadow ? 'the ML manager’s points' : 'rank'} and team value`}
      columns={columns}
      rows={rows}
      rowKey={(r) => r.gameweek}
      dense
      empty="No scored gameweeks yet"
    />
  );
}

function LoadingState({ name }: { name: string }) {
  return (
    <div role="status" className="space-y-6">
      <span className="sr-only">Loading the {name}…</span>
      <Skeleton className="h-20 w-full rounded-lg" />
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-[minmax(0,2fr)_minmax(18rem,1fr)]">
        <Skeleton className="h-[30rem] w-full rounded-lg sm:h-[38rem]" />
        <div className="space-y-4">
          <div className="grid grid-cols-2 gap-3">
            {Array.from({ length: 4 }, (_, i) => (
              <Skeleton key={i} className="h-24 w-full rounded-lg" />
            ))}
          </div>
          <Skeleton className="h-48 w-full rounded-lg" />
          <Skeleton className="h-60 w-full rounded-lg" />
        </div>
      </div>
    </div>
  );
}

/** "Gameweek 10 · live", "Gameweek 11 · planned", "Gameweek 9 · 57 pts". */
function gameweekOption(g: MlManagerGameweekRef): string {
  if (g.status === 'scored') return `Gameweek ${g.gameweek} · ${g.points != null ? plural(g.points, 'pt') : 'scored'}`;
  if (g.live) return `Gameweek ${g.gameweek} · live`;
  return `Gameweek ${g.gameweek} · ${g.status === 'planned' ? 'planned' : 'locked'}`;
}

interface MlManagerProps {
  /** Undefined while the first load is in flight (skeletons show). */
  view?: MlManagerView;
  /** The query's error, if any: a 404 means the manager hasn't started, or has no team that gameweek. */
  error?: unknown;
  /** Gameweek asked for in the URL (none: the backend's default, the one being played). */
  selectedGameweek?: number;
  /** Shows the gameweek picker and the live/plan switch. */
  onGameweekChange?: (gameweek: number) => void;
  onRetry?: () => void;
  /** Back to the default gameweek; offered when the requested one has no team. */
  onShowLatest?: () => void;
  /** A background refresh is in flight. */
  updating?: boolean;
  /** The beta shadow manager's data (/api/ml-manager/shadow) instead of the ML manager's. */
  shadow?: boolean;
}

/** The ML manager's season: a gameweek's team and moves (live while it's played), chips, points and rank. */
export function MlManager({
  view,
  error,
  selectedGameweek,
  onGameweekChange,
  onRetry,
  onShowLatest,
  updating = false,
  shadow = false,
}: MlManagerProps) {
  const name = shadow ? 'shadow manager' : 'ML manager';
  const chipsHeadingId = useId();
  const seasonHeadingId = useId();
  const historyHeadingId = useId();
  const tableHeadingId = useId();
  const pickerId = useId();
  // A plan whose deadline has passed is final even before the next data update locks it.
  const [now] = useState(() => Date.now());

  if (error) {
    const failed = (
      <Card>
        {isNotFoundError(error) && selectedGameweek ? (
          <EmptyState
            icon={<CalendarClock className="h-8 w-8" aria-hidden="true" />}
            title={`No ${name} team for gameweek ${selectedGameweek}`}
            description={
              shadow
                ? 'The shadow manager has only played the gameweeks since it started, and plans the next one before its deadline.'
                : 'The ML manager has played every gameweek since GW9, and plans the next one before its deadline.'
            }
            action={
              onShowLatest && (
                <Button variant="secondary" size="sm" onClick={onShowLatest}>
                  Show the current gameweek
                </Button>
              )
            }
          />
        ) : isNotFoundError(error) ? (
          <EmptyState
            icon={<CalendarClock className="h-8 w-8" aria-hidden="true" />}
            title={`The ${name} hasn’t started yet`}
            description={
              shadow
                ? 'Its first team appears after the next data update.'
                : 'The ML manager starts in GW9; its first points appear after GW9 finishes.'
            }
          />
        ) : (
          <ErrorState title={`Couldn’t load the ${name}`} description={handleApiError(error)} onRetry={onRetry} />
        )}
      </Card>
    );
    return shadow ? (
      <div className="space-y-6">
        <BetaNote />
        {failed}
      </div>
    ) : (
      failed
    );
  }

  if (!view) return <LoadingState name={name} />;

  const gw = view.current;
  const deadlineMs = gw.deadline ? Date.parse(gw.deadline) : NaN;
  const phase: Phase =
    gw.status === 'scored' && gw.result
      ? 'scored'
      : gw.status !== 'scored' && gw.result && deadlineMs <= now
        ? 'live'
      : gw.status === 'planned' && !(deadlineMs <= now)
        ? 'planned'
        : 'locked';
  // Lay the gameweek out in the phase on show (a plan whose deadline passed reads as locked).
  // A live gameweek is laid out like a scored one (points, auto-subs) from its provisional result.
  const shown: MlManagerGameweek =
    phase === 'live' ? { ...gw, status: 'scored' } : phase === gw.status ? gw : { ...gw, status: phase };
  const lineup = lineupOf(shown);
  const isStart = !shadow && gw.gameweek === view.start_gameweek; // the shadow manager took over a team

  // The live gameweek and the next plan are the two worth jumping between.
  const gameweeks = view.gameweeks ?? [];
  const others = gameweeks.filter((g) => g.gameweek !== gw.gameweek);
  const livePeer = [...others].reverse().find((g) => g.live);
  const planPeer = others.find((g) => g.status === 'planned' && g.gameweek > gw.gameweek);
  let jump: Jump | null = null;
  if (onGameweekChange && phase === 'planned' && livePeer) {
    const target = livePeer.gameweek;
    jump = { gameweek: target, label: `GW${target} live points`, onClick: () => onGameweekChange(target) };
  } else if (onGameweekChange && phase !== 'planned' && planPeer) {
    const target = planPeer.gameweek;
    jump = { gameweek: target, label: `See the GW${target} plan`, onClick: () => onGameweekChange(target) };
  }
  // While a gameweek is played its points aren't in the season total yet.
  const liveSoFar =
    phase === 'live' && gw.result && !view.history.some((h) => h.gameweek === gw.gameweek)
      ? { gameweek: gw.gameweek, points: gw.result.points }
      : null;

  return (
    <div aria-busy={updating} className="space-y-8">
      <h2 className="sr-only">
        {shadow ? 'Shadow manager' : 'ML manager'}, gameweek {gw.gameweek}: {phase === 'planned' ? 'planned team' : phase === 'locked' ? 'locked team' : phase === 'live' ? 'live points' : 'scored team'}
      </h2>

      {shadow && <BetaNote info={view.shadow} />}

      {onGameweekChange && gameweeks.length > 1 && (
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5">
          <label htmlFor={pickerId} className="text-micro font-semibold uppercase text-fg-muted">
            Gameweek
          </label>
          <Select
            id={pickerId}
            className="w-full min-w-0 sm:w-64"
            value={gw.gameweek}
            onChange={(e) => onGameweekChange(Number(e.target.value))}
          >
            {[...gameweeks].reverse().map((g) => (
              <option key={g.gameweek} value={g.gameweek}>
                {gameweekOption(g)}
              </option>
            ))}
          </Select>
        </div>
      )}

      <StatusBanner gw={gw} phase={phase} nextDeadline={view.next_deadline} jump={jump} />
      {gw.rebuilt?.source === 'replanned' && (
        <p className="text-data text-fg-muted">
          The original GW{gw.gameweek} plan was lost when the site moved servers. This team was planned again afterwards
          from FPL&apos;s data as archived on {formatDateTime(gw.rebuilt.captured_at)}, before the deadline, so it may
          differ from the one shown at the time.
        </p>
      )}

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-[minmax(0,2fr)_minmax(18rem,1fr)]">
        <div className="min-w-0">
          <div className="mb-2 flex flex-wrap items-center gap-2 text-data text-fg-muted">
            <span className="font-semibold text-fg">GW{gw.gameweek}</span>
            <span aria-hidden="true">·</span>
            <span>
              <span className="sr-only">Formation </span>
              {formationOf(lineup.xi)}
            </span>
            <div className="ml-auto flex items-center gap-2">
              {gw.chip && (
                <Chip tone="info">
                  <span className="sr-only">Chip: </span>
                  {CHIP_NAMES[gw.chip]}
                  {phase === 'planned' ? ' planned' : ' played'}
                </Chip>
              )}
              <ShareImageButton
                title={`${shadow ? 'Shadow manager (beta)' : 'ML manager'}, GW${gw.gameweek}`}
                eyebrow={`Team of the Week · ${shadow ? 'Shadow manager' : 'ML manager'}`}
                subtitle={[
                  formationOf(lineup.xi),
                  shown.status === 'scored' && shown.result
                    ? `${shown.result.points} points${phase === 'live' ? ' so far' : ''}`
                    : shown.projected_points != null
                      ? `${shown.projected_points.toFixed(1)} projected points`
                      : null,
                  gw.chip ? CHIP_NAMES[gw.chip] : null,
                ]
                  .filter(Boolean)
                  .join(' · ')}
                fileName={`pitch-me-${shadow ? 'shadow' : 'ml'}-manager-gw${gw.gameweek}`}
                shareText={`The team the Pitch Me model${shadow ? '’s test version' : ''} runs in the FPL game, gameweek ${gw.gameweek}.`}
                url={`/team-of-the-week?mode=${shadow ? 'shadow' : 'manager'}`}
              >
                <ManagerPitch gw={shown} lineup={lineup} phase={phase} name={name} />
              </ShareImageButton>
            </div>
          </div>
          <ManagerPitch gw={shown} lineup={lineup} phase={phase} name={name} />
        </div>

        <aside className="space-y-4">
          <GameweekStats gw={shown} phase={phase} maxFreeTransfers={view.rules.max_free_transfers} isStart={isStart} />
          <MovesCard gw={shown} maxFreeTransfers={view.rules.max_free_transfers} isStart={isStart} />
          {lineup.bench.length > 0 && <BenchCard gw={shown} lineup={lineup} />}
        </aside>
      </div>

      {hasPoints(phase) && (
        <section aria-labelledby={tableHeadingId} className="min-w-0">
          <SectionHeading
            as="h2"
            size="md"
            id={tableHeadingId}
            title={phase === 'live' && !gw.result?.finished ? 'Live: predicted vs actual' : 'Predicted vs actual'}
            subtitle={`The XI after automatic substitutions, then the bench. The captain’s points and prediction are ${multiplierWord(captainMultiplier(gw))}${gw.chip === 'bboost' ? '; with Bench Boost the bench counts too' : '; bench points don’t count'}.`}
          />
          <MlManagerTable
            gameweek={gw.gameweek}
            lineup={lineup}
            benchBoost={gw.chip === 'bboost'}
            live={phase === 'live'}
            updating={updating}
          />
        </section>
      )}

      {view.chips.length > 0 && (
        <section aria-labelledby={chipsHeadingId}>
          <SectionHeading
            as="h2"
            size="md"
            id={chipsHeadingId}
            title="Chips"
            subtitle="One of each per half of the season, one per gameweek; first-half chips expire after GW19"
          />
          <ChipsPanel chips={view.chips} gw={shown} />
        </section>
      )}

      <section aria-labelledby={seasonHeadingId} className="space-y-4">
        <SectionHeading
          as="h2"
          size="md"
          id={seasonHeadingId}
          title={shadow ? 'So far' : 'Season so far'}
          subtitle={`Every gameweek since GW${view.start_gameweek}, scored like any manager’s, hits included`}
          className="mb-0"
        />
        <SeasonSummary view={view} live={liveSoFar} />
        <Card>
          <SectionHeading as="h3" title="Points per gameweek" subtitle="After hits, against the average manager’s score" />
          {view.history.length > 0 ? (
            <PointsChart history={view.history} />
          ) : (
            <EmptyState
              title="No scored gameweeks yet"
              description={`The first points appear after GW${view.start_gameweek} finishes.`}
              className="py-6"
            />
          )}
        </Card>
      </section>

      <section aria-labelledby={historyHeadingId}>
        <SectionHeading as="h2" size="md" id={historyHeadingId} title="Gameweek history" subtitle="Newest first" />
        <HistoryTable history={view.history} shadow={view.shadow} />
      </section>

      <p className="text-data text-fg-subtle">
        Picked and managed by the Pitch Me model ({view.model}){shadow && ' and skilled managers’ teams'} under the game’s
        rules since GW{view.start_gameweek}: a{' '}
        {money(view.rules.budget)} budget, at most 3 players per club, up to {view.rules.max_free_transfers} free transfers
        banked, {view.rules.hit_cost} points for each extra transfer, and the usual chips.{' '}
        {shadow
          ? 'One team’s results are noisy, so it takes many gameweeks to tell skill from luck.'
          : `Its rank is among the managers who also started in GW${view.start_gameweek}.`}
      </p>
    </div>
  );
}
