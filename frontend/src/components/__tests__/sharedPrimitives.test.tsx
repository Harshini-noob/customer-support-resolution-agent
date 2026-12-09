import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import {
  Button,
  DataTable,
  EmptyState,
  PageHeader,
  StatCard,
  type DataTableColumn,
} from "@/components";

interface SampleRow {
  id: string;
  customer: string;
  amount: string;
}

describe("Shared UI Primitives", () => {
  it("renders PageHeader with eyebrow, title, description, breadcrumbs, and actions", () => {
    render(
      <PageHeader
        eyebrow="Operations"
        breadcrumbs={<nav aria-label="Breadcrumb">Home / Queue</nav>}
        title="Approval Queue"
        description="Inspect pending workflows."
        actions={<Button variant="primary">New Request</Button>}
      />,
    );

    expect(screen.getByText("Operations")).toBeInTheDocument();
    expect(screen.getByRole("navigation", { name: "Breadcrumb" })).toBeInTheDocument();
    expect(
      screen.getByRole("heading", { level: 1, name: "Approval Queue" }),
    ).toBeInTheDocument();
    expect(screen.getByText("Inspect pending workflows.")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "New Request" })).toBeInTheDocument();
  });

  it("renders StatCard value, hint, testId, and loading fallback", () => {
    const { rerender } = render(
      <StatCard
        label="Pending"
        value={14}
        hint="Last 50 records"
        valueTestId="stat-pending"
        tone="accent"
      />,
    );

    const valueEl = screen.getByTestId("stat-pending");
    expect(valueEl).toHaveTextContent("14");
    expect(screen.getByText("Pending")).toBeInTheDocument();
    expect(screen.getByText("Last 50 records")).toBeInTheDocument();

    rerender(
      <StatCard
        label="Pending"
        value={14}
        loading
        valueTestId="stat-pending"
      />,
    );
    expect(screen.getByTestId("stat-pending")).toHaveTextContent("—");
    expect(screen.getByTestId("stat-pending")).toHaveAttribute("aria-busy", "true");
  });

  it("renders EmptyState with title, description, and action", async () => {
    const user = userEvent.setup();
    const onAction = vi.fn();

    render(
      <EmptyState
        title="No matching workflows"
        description="Adjust your filters to see results."
        action={
          <Button variant="secondary" onClick={onAction}>
            Reset filters
          </Button>
        }
      />,
    );

    expect(screen.getByText("No matching workflows")).toBeInTheDocument();
    expect(
      screen.getByText("Adjust your filters to see results."),
    ).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Reset filters" }));
    expect(onAction).toHaveBeenCalledTimes(1);
  });

  it("renders DataTable rows, column headers, row actions, loading, and empty states", async () => {
    const user = userEvent.setup();
    const onInspect = vi.fn();
    const columns: DataTableColumn<SampleRow>[] = [
      {
        key: "id",
        header: "Workflow ID",
        render: (row) => row.id,
        mono: true,
      },
      {
        key: "customer",
        header: "Customer",
        render: (row) => row.customer,
      },
      {
        key: "amount",
        header: "Amount",
        render: (row) => row.amount,
        align: "right",
        tabular: true,
      },
    ];
    const rows: SampleRow[] = [
      { id: "wf-101", customer: "Aarav Sharma", amount: "₹1,500.00" },
    ];

    const { rerender } = render(
      <DataTable
        columns={columns}
        rows={rows}
        getRowKey={(row) => row.id}
        ariaLabel="Sample workflows"
        rowActions={(row) => (
          <Button size="sm" variant="secondary" onClick={() => onInspect(row.id)}>
            Inspect
          </Button>
        )}
      />,
    );

    expect(
      screen.getByRole("table", { name: "Sample workflows" }),
    ).toBeInTheDocument();
    const headers = screen.getAllByRole("columnheader");
    expect(headers.map((h) => h.textContent)).toEqual([
      "Workflow ID",
      "Customer",
      "Amount",
      "Actions",
    ]);
    headers.forEach((header) => {
      expect(header).toHaveAttribute("scope", "col");
    });

    expect(screen.getByText("wf-101")).toBeInTheDocument();
    expect(screen.getByText("Aarav Sharma")).toBeInTheDocument();
    expect(screen.getByText("₹1,500.00")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Inspect" }));
    expect(onInspect).toHaveBeenCalledWith("wf-101");

    rerender(
      <DataTable
        columns={columns}
        rows={[]}
        getRowKey={(row) => row.id}
        emptyTitle="No rows available"
        emptyDescription="Create a request to get started."
      />,
    );
    expect(screen.getByText("No rows available")).toBeInTheDocument();
    expect(
      screen.getByText("Create a request to get started."),
    ).toBeInTheDocument();

    rerender(
      <DataTable
        columns={columns}
        rows={[]}
        getRowKey={(row) => row.id}
        loading
        loadingLabel="Fetching table..."
      />,
    );
    expect(screen.getByRole("status")).toHaveTextContent("Fetching table...");
  });
});
