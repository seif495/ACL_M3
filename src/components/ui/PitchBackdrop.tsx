import type { ReactNode } from 'react';
import { cn } from '../../utils/cn';

/** Swaps x and y, so the same markings serve a pitch lying down and one standing up. */
const SWAP_AXES = 'matrix(0 1 1 0 0 0)';

/** Metres on a 68 m wide pitch, goal line at x = 0. */
function PenaltyBox() {
  return (
    <>
      <rect x="-1" y="13.85" width="17.5" height="40.3" />
      <rect x="-1" y="24.85" width="6.5" height="18.3" />
      <path d="M16.5 26.69 A9.15 9.15 0 0 1 16.5 41.31" />
      <circle cx="11" cy="34" r="0.35" fill="currentColor" />
      <path d="M2 0 A2 2 0 0 1 0 2 M2 68 A2 2 0 0 0 0 66" />
    </>
  );
}

function Halfway() {
  return (
    <>
      <path d="M10 0 V68" />
      <circle cx="10" cy="34" r="9.15" />
      <circle cx="10" cy="34" r="0.45" fill="currentColor" />
    </>
  );
}

function Part({ length, upright = false, className, children }: { length: number; upright?: boolean; className: string; children: ReactNode }) {
  return (
    <svg
      viewBox={upright ? `0 0 68 ${length}` : `0 0 ${length} 68`}
      fill="none"
      stroke="currentColor"
      className={cn('absolute [&_*]:[vector-effect:non-scaling-stroke]', className)}
      strokeWidth="1.5"
    >
      {upright ? <g transform={SWAP_AXES}>{children}</g> : children}
    </svg>
  );
}

/**
 * A whole football pitch filling its (positioned) parent: touchlines, both penalty boxes, the
 * halfway line and centre circle over faint mown stripes. The ends are pinned to the edges and
 * scaled by the pitch's width, so nothing is stretched or cut off at any size. Below 1024px, where
 * a tall parent is taller than it is wide, the pitch stands up; `lying` keeps it flat for a banner
 * that is always short. Decorative only.
 */
export function PitchBackdrop({ lying = false, className }: { lying?: boolean; className?: string }) {
  return (
    <div aria-hidden="true" className={cn('pointer-events-none absolute inset-0 overflow-hidden text-white/[0.16]', className)}>
      {!lying && <div className="absolute inset-0 bg-[repeating-linear-gradient(180deg,rgb(255_255_255/0.022)_0_10%,transparent_10%_20%)] lg:hidden" />}
      <div
        className={cn(
          'absolute inset-0 bg-[repeating-linear-gradient(90deg,rgb(255_255_255/0.022)_0_8.333%,transparent_8.333%_16.667%)]',
          !lying && 'hidden lg:block',
        )}
      />
      <div className="absolute inset-2 border-[1.5px] border-current sm:inset-3">
        {!lying && (
          <div className="lg:hidden">
            <Part upright length={21} className="left-0 top-0 h-auto w-full"><PenaltyBox /></Part>
            <Part upright length={20} className="left-0 top-1/2 h-auto w-full -translate-y-1/2"><Halfway /></Part>
            <Part upright length={21} className="bottom-0 left-0 h-auto w-full -scale-y-100"><PenaltyBox /></Part>
          </div>
        )}
        <div className={cn(!lying && 'hidden lg:block')}>
          <Part length={21} className="left-0 top-0 h-full w-auto"><PenaltyBox /></Part>
          <Part length={20} className="left-1/2 top-0 h-full w-auto -translate-x-1/2"><Halfway /></Part>
          <Part length={21} className="right-0 top-0 h-full w-auto -scale-x-100"><PenaltyBox /></Part>
        </div>
      </div>
    </div>
  );
}
