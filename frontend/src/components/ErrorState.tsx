import { AlertCircle } from "lucide-react";
import { Button } from "./Button";
import styles from "./ErrorState.module.css";

export interface ErrorStateProps {
  title?: string;
  message: string;
  correlationId?: string | null;
  onRetry?: () => void;
}

export function ErrorState({
  title = "Something went wrong",
  message,
  correlationId,
  onRetry,
}: ErrorStateProps) {
  return (
    <div className={styles.container} role="alert">
      <div className={styles.content}>
        <AlertCircle size={18} aria-hidden="true" />
        <div>
          <p className={styles.title}>{title}</p>
          <p className={styles.message}>{message}</p>
          {correlationId ? (
            <p className={styles.meta}>Correlation ID: {correlationId}</p>
          ) : null}
        </div>
      </div>
      {onRetry ? (
        <Button variant="secondary" size="sm" onClick={onRetry}>
          Retry
        </Button>
      ) : null}
    </div>
  );
}
