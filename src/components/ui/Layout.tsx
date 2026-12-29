import type { HTMLAttributes, ReactNode } from 'react';
import { cn } from '../../utils/cn';
import { PitchBackdrop } from './PitchBackdrop';

/** Centred page-width container with responsive gutters. */
export function Container({ className, ...rest }: HTMLAttributes<HTMLDivElement>) {
  return <div className={cn('mx-auto w-full max-w-page px-4 sm:px-6', className)} {...rest} />;
}

interface CardProps extends HTMLAttributes<HTMLDivElement> {
  /** Featured panels use the brand purple instead of the neutral surface. */
  tone?: 'default' | 'brand';
  padded?: boolean;
}

export function Card({ tone = 'default', padded = true, className, ...rest }: CardProps) {
  return (
    <div
      className={cn(
        'rounded-lg border shadow-card',
        tone === 'brand' ? 'border-brand-2 bg-brand surface-sheen' : 'border-line bg-surface surface-sheen',
        padded && 'p-4 sm:p-5',
        className,
      )}
      {...rest}
    />
  );
}

interface SectionHeadingProps {
  title: ReactNode;
  subtitle?: ReactNode;
  /** Right-aligned action, e.g. a "See all" link. */
  action?: ReactNode;
  as?: 'h2' | 'h3';
  /** Visual size; defaults to match the tag (h2 large, h3 medium). */
  size?: 'lg' | 'md';
  className?: string;
  id?: string;
}

export function SectionHeading({ title, subtitle, action, as: Tag = 'h2', size, className, id }: SectionHeadingProps) {
  const large = (size ?? (Tag === 'h2' ? 'lg' : 'md')) === 'lg';
  return (
    <div className={cn('mb-3 flex items-end justify-between gap-3', className)}>
      <div className="min-w-0">
        <Tag id={id} className={cn('flex items-center gap-2.5 font-display font-bold text-fg', large ? 'text-h2' : 'text-h3')}>
          {/* Large headings get the signature mint-to-cyan tick */}
          {large && <span aria-hidden="true" className="h-[0.9em] w-1 shrink-0 rounded-full" style={{ backgroundImage: 'var(--grad-accent)' }} />}
          {title}
        </Tag>
        {subtitle && <p className="mt-0.5 text-data text-fg-subtle">{subtitle}</p>}
      </div>
      {action && <div className="shrink-0">{action}</div>}
    </div>
  );
}

interface PageHeaderProps {
  /** Small label above the title, e.g. "Gameweek 7". */
  eyebrow?: ReactNode;
  title: ReactNode;
  description?: ReactNode;
  actions?: ReactNode;
  className?: string;
}

export function PageHeader({ eyebrow, title, description, actions, className }: PageHeaderProps) {
  return (
    <header className={cn('relative isolate mb-6 py-7 sm:py-9', className)}>
      {/*
        Full-width banner behind the title, Pitch Me's own: a little purple at the left, then
        mostly royal blue into cyan (mixed over the brand purple so white text keeps 4.5:1 across
        it, phones included), a faint whole pitch across it, the mint-to-cyan line below.
        It reaches the window edges from inside the page container; .pm-root clips the overhang.
      */}
      <div
        aria-hidden="true"
        className="absolute inset-y-0 left-1/2 -z-10 w-screen -translate-x-1/2 overflow-hidden bg-brand-2"
        style={{
          backgroundImage:
            'linear-gradient(100deg, transparent 0%, rgb(var(--glow-blue) / 0.75) 30%, rgb(var(--glow-blue) / 0.6) 62%, rgb(var(--accent-2) / 0.45) 100%)',
        }}
      >
        <PitchBackdrop lying className="text-white/20" />
        <div className="absolute inset-x-0 bottom-0 h-[3px]" style={{ backgroundImage: 'var(--grad-accent)' }} />
      </div>
      <div className="animate-rise flex flex-col gap-4 sm:flex-row sm:items-end sm:justify-between">
        <div className="min-w-0">
          {eyebrow && <p className="mb-1 text-micro font-semibold uppercase text-accent">{eyebrow}</p>}
          <h1 className="font-display text-h1 font-extrabold text-fg drop-shadow-sm sm:text-display">{title}</h1>
          {description && <p className="mt-2 max-w-2xl text-body text-fg/90">{description}</p>}
        </div>
        {actions && <div className="flex shrink-0 flex-wrap gap-2">{actions}</div>}
      </div>
    </header>
  );
}
