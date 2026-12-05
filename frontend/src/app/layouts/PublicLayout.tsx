import { ShieldCheck } from "lucide-react";
import { Link, Outlet } from "react-router-dom";
import styles from "./Layout.module.css";

export function PublicLayout() {
  return (
    <div className={styles.shell}>
      <header className={styles.header}>
        <div className={styles.headerInner}>
          <Link to="/login" className={styles.brand}>
            <ShieldCheck size={20} aria-hidden="true" />
            <span>ResolveAI</span>
          </Link>
          <nav className={styles.nav} aria-label="Portal navigation">
            <Link to="/customer/requests" className={styles.navLink}>
              Customer Portal
            </Link>
            <Link to="/reviewer/queue" className={styles.navLink}>
              Reviewer Operations
            </Link>
          </nav>
        </div>
      </header>
      <main className={styles.publicMain}>
        <div className={styles.publicCardWrap}>
          <Outlet />
        </div>
      </main>
    </div>
  );
}
