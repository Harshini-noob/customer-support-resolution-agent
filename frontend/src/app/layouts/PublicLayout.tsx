import { ShieldCheck } from "lucide-react";
import { Link, Outlet } from "react-router-dom";
import styles from "./Layout.module.css";

export function PublicLayout() {
  return (
    <div className={styles.publicShell}>
      <header className={styles.publicHeader}>
        <div className={styles.publicHeaderInner}>
          <Link to="/login" className={styles.brand}>
            <span className={styles.brandMark} aria-hidden="true">
              <ShieldCheck size={18} />
            </span>
            <span>ResolveAI</span>
          </Link>
          <nav className={styles.publicNav} aria-label="Portal navigation">
            <Link to="/customer/requests" className={styles.publicNavLink}>
              Customer Portal
            </Link>
            <Link to="/reviewer/queue" className={styles.publicNavLink}>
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
