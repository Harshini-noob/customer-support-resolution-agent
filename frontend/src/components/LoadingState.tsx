import { Loader2 } from "lucide-react";
import styles from "./LoadingState.module.css";

export interface LoadingStateProps {
  label?: string;
}

export function LoadingState({ label = "Loading..." }: LoadingStateProps) {
  return (
    <div className={styles.container} role="status" aria-live="polite">
      <Loader2 className={styles.spinner} size={18} aria-hidden="true" />
      <span>{label}</span>
    </div>
  );
}
