import type { ReactNode } from "react";
import styles from "./StatCard.module.css";

export type StatCardTone = "default" | "accent" | "success" | "warning" | "danger";

export interface StatCardProps {
  label: string;
  value: ReactNode;
  hint?: string;
  icon?: ReactNode;
  tone?: StatCardTone;
  loading?: boolean;
  valueTestId?: string;
  className?: string;
}

export function StatCard({
  label,
  value,
  hint,
  icon,
  tone = "default",
  loading = false,
  valueTestId,
  className = "",
}: StatCardProps) {
  const toneClass = tone !== "default" ? styles[tone] : "";

  return (
    <div className={[styles.card, toneClass, className].filter(Boolean).join(" ")}>
      <div className={styles.topRow}>
        <p className={styles.label}>{label}</p>
        {icon ? (
          <span className={styles.icon} aria-hidden="true">
            {icon}
          </span>
        ) : null}
      </div>
      <p
        className={styles.value}
        data-testid={valueTestId}
        aria-busy={loading || undefined}
      >
        {loading ? "—" : value}
      </p>
      {hint ? <p className={styles.hint}>{hint}</p> : null}
    </div>
  );
}
