import type { ReactNode } from "react";
import styles from "./DataTable.module.css";
import { EmptyState } from "./EmptyState";
import { LoadingState } from "./LoadingState";

export type DataTableAlign = "left" | "center" | "right";

export interface DataTableColumn<T> {
  key: string;
  header: ReactNode;
  render: (row: T) => ReactNode;
  align?: DataTableAlign;
  mono?: boolean;
  tabular?: boolean;
  width?: string;
  headerClassName?: string;
  cellClassName?: string;
}

export interface DataTableProps<T> {
  columns: readonly DataTableColumn<T>[];
  rows: readonly T[];
  getRowKey: (row: T, index: number) => string;
  rowActions?: (row: T) => ReactNode;
  rowActionsHeader?: ReactNode;
  getRowClassName?: (row: T) => string | undefined;
  loading?: boolean;
  loadingLabel?: string;
  emptyState?: ReactNode;
  emptyTitle?: string;
  emptyDescription?: string;
  caption?: string;
  ariaLabel?: string;
  className?: string;
}

function getAlignClass(align: DataTableAlign = "left"): string {
  if (align === "center") return styles.alignCenter ?? "";
  if (align === "right") return styles.alignRight ?? "";
  return styles.alignLeft ?? "";
}

export function DataTable<T>({
  columns,
  rows,
  getRowKey,
  rowActions,
  rowActionsHeader = "Actions",
  getRowClassName,
  loading = false,
  loadingLabel = "Loading records...",
  emptyState,
  emptyTitle = "No records found",
  emptyDescription,
  caption,
  ariaLabel,
  className = "",
}: DataTableProps<T>) {
  if (loading) {
    return <LoadingState label={loadingLabel} />;
  }

  if (rows.length === 0) {
    return (
      <>
        {emptyState ?? (
          <EmptyState title={emptyTitle} description={emptyDescription} />
        )}
      </>
    );
  }

  return (
    <div className={[styles.wrapper, className].filter(Boolean).join(" ")}>
      <table className={styles.table} aria-label={ariaLabel}>
        {caption ? <caption className="sr-only">{caption}</caption> : null}
        <thead>
          <tr>
            {columns.map((column) => (
              <th
                key={column.key}
                scope="col"
                style={column.width ? { width: column.width } : undefined}
                className={[getAlignClass(column.align), column.headerClassName]
                  .filter(Boolean)
                  .join(" ")}
              >
                {column.header}
              </th>
            ))}
            {rowActions ? (
              <th scope="col" className={styles.actionsHeader}>
                {rowActionsHeader}
              </th>
            ) : null}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, index) => (
            <tr key={getRowKey(row, index)} className={getRowClassName?.(row)}>
              {columns.map((column) => (
                <td
                  key={column.key}
                  className={[
                    getAlignClass(column.align),
                    column.mono ? styles.mono : "",
                    column.tabular ? styles.tabular : "",
                    column.cellClassName,
                  ]
                    .filter(Boolean)
                    .join(" ")}
                >
                  {column.render(row)}
                </td>
              ))}
              {rowActions ? (
                <td className={styles.actionsCell}>{rowActions(row)}</td>
              ) : null}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
