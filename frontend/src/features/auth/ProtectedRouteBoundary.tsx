import { Link, Navigate, useLocation } from "react-router-dom";
import { Button, Card, ErrorState, LoadingState } from "@/components";
import { useAuth } from "@/features/auth/AuthContext";
import type { AccountRole } from "@/types/api";

export interface ProtectedRouteBoundaryProps {
  requiredRole: AccountRole;
  children: React.ReactNode;
}

function getWorkspaceHome(role: AccountRole): string {
  return role === "reviewer" ? "/reviewer" : "/customer";
}

export function ProtectedRouteBoundary({
  requiredRole,
  children,
}: ProtectedRouteBoundaryProps) {
  const { account, isAuthenticated, isInitializing } = useAuth();
  const location = useLocation();

  if (isInitializing) {
    return <LoadingState label="Checking authentication status..." />;
  }

  if (!isAuthenticated || !account) {
    return <Navigate to="/login" replace state={{ from: location }} />;
  }

  if (account.role !== requiredRole) {
    const homePath = getWorkspaceHome(account.role);
    return (
      <div style={{ maxWidth: "40rem", margin: "3rem auto", padding: "0 1rem" }}>
        <Card title="Workspace Access Restricted">
          <div style={{ display: "grid", gap: "1rem" }}>
            <ErrorState
              title="Access denied (403)"
              message={`Your account role (${account.role}) cannot access the ${requiredRole} workspace.`}
            />
            <div>
              <Link to={homePath}>
                <Button variant="primary" size="sm">
                  Go to your workspace
                </Button>
              </Link>
            </div>
          </div>
        </Card>
      </div>
    );
  }

  return <>{children}</>;
}
