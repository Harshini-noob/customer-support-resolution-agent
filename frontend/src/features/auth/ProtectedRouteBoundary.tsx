import { Link, Navigate, useLocation } from "react-router-dom";
import { Button, Card, ErrorState, LoadingState } from "@/components";
import { useAuth } from "@/features/auth/AuthContext";
import type { AccountRole } from "@/types/api";
import styles from "./ProtectedRouteBoundary.module.css";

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
      <div className={styles.restrictedWrap}>
        <Card title="Workspace Access Restricted">
          <div className={styles.restrictedBody}>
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
