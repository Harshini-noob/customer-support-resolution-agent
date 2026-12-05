import { ClipboardCheck, LogOut } from "lucide-react";
import { Link, NavLink, Outlet, useNavigate } from "react-router-dom";
import { Badge, Button } from "@/components";
import { useAuth } from "@/features/auth/AuthContext";
import styles from "./Layout.module.css";

export function ReviewerLayout() {
  const { account, logout } = useAuth();
  const navigate = useNavigate();

  function handleLogout() {
    logout();
    navigate("/login", { replace: true });
  }

  return (
    <div className={styles.shell}>
      <header className={styles.header}>
        <div className={styles.headerInner}>
          <div className={styles.brandGroup}>
            <Link to="/reviewer" className={styles.brand}>
              <ClipboardCheck size={20} aria-hidden="true" />
              <span>ResolveAI</span>
            </Link>
            <Badge variant="warning">Reviewer Operations</Badge>
          </div>
          <nav className={styles.nav} aria-label="Reviewer navigation">
            <NavLink
              to="/reviewer"
              end
              className={({ isActive }) =>
                [styles.navLink, isActive ? styles.navLinkActive : ""]
                  .filter(Boolean)
                  .join(" ")
              }
            >
              Dashboard
            </NavLink>
            <NavLink
              to="/reviewer/queue"
              className={({ isActive }) =>
                [styles.navLink, isActive ? styles.navLinkActive : ""]
                  .filter(Boolean)
                  .join(" ")
              }
            >
              Approval Queue
            </NavLink>
            {account ? (
              <span
                style={{
                  fontSize: "var(--text-xs)",
                  color: "var(--color-text-muted)",
                  padding: "0 var(--space-2)",
                }}
              >
                {account.email}
              </span>
            ) : null}
            <Button variant="ghost" size="sm" onClick={handleLogout}>
              <LogOut size={15} aria-hidden="true" />
              <span>Sign Out</span>
            </Button>
          </nav>
        </div>
      </header>
      <main className={styles.main}>
        <Outlet />
      </main>
    </div>
  );
}
