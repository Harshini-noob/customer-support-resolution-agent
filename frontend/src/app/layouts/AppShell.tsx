import {
  ChevronRight,
  LogOut,
  Menu,
  PanelLeftClose,
  PanelLeftOpen,
  UserCircle2,
  X,
} from "lucide-react";
import { useEffect, useId, useRef, useState, type ReactNode } from "react";
import { Link, NavLink, Outlet, useLocation } from "react-router-dom";
import { Badge, Button, type BadgeVariant } from "@/components";
import styles from "./Layout.module.css";

export interface AppShellNavItem {
  to: string;
  label: string;
  icon: ReactNode;
  end?: boolean;
}

export interface AppShellBreadcrumb {
  label: string;
  to?: string;
}

export interface AppShellProps {
  brandHomeTo: string;
  brandIcon: ReactNode;
  workspaceLabel: string;
  workspaceBadgeVariant?: BadgeVariant;
  navItems: readonly AppShellNavItem[];
  navAriaLabel: string;
  resolveBreadcrumbs: (pathname: string) => readonly AppShellBreadcrumb[];
  accountEmail?: string | null;
  onSignOut: () => void;
  children?: ReactNode;
}

export function AppShell({
  brandHomeTo,
  brandIcon,
  workspaceLabel,
  workspaceBadgeVariant = "info",
  navItems,
  navAriaLabel,
  resolveBreadcrumbs,
  accountEmail,
  onSignOut,
  children,
}: AppShellProps) {
  const location = useLocation();
  const drawerId = useId();
  const menuButtonRef = useRef<HTMLButtonElement | null>(null);
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [mobileDrawerOpen, setMobileDrawerOpen] = useState(false);

  const breadcrumbs = resolveBreadcrumbs(location.pathname);

  // Close mobile drawer automatically after route changes.
  useEffect(() => {
    setMobileDrawerOpen(false);
  }, [location.pathname]);

  // Dismiss mobile drawer on Escape and return focus to menu trigger.
  useEffect(() => {
    if (!mobileDrawerOpen) return;
    function handleKeyDown(event: KeyboardEvent) {
      if (event.key === "Escape") {
        setMobileDrawerOpen(false);
        menuButtonRef.current?.focus();
      }
    }
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [mobileDrawerOpen]);

  return (
    <div className={styles.shell}>
      {mobileDrawerOpen ? (
        <div
          className={styles.drawerBackdrop}
          aria-hidden="true"
          onClick={() => setMobileDrawerOpen(false)}
        />
      ) : null}

      <aside
        id={drawerId}
        aria-label={`${workspaceLabel} sidebar`}
        className={[
          styles.sidebar,
          sidebarCollapsed ? styles.sidebarCollapsed : "",
          mobileDrawerOpen ? styles.sidebarOpen : "",
        ]
          .filter(Boolean)
          .join(" ")}
      >
        <div className={styles.sidebarHeader}>
          <Link to={brandHomeTo} className={styles.brand}>
            <span className={styles.brandMark} aria-hidden="true">
              {brandIcon}
            </span>
            <span
              className={
                sidebarCollapsed && !mobileDrawerOpen
                  ? "sr-only"
                  : styles.brandText
              }
            >
              ResolveAI
            </span>
          </Link>

          <button
            type="button"
            className={styles.collapseButton}
            onClick={() => setSidebarCollapsed((prev) => !prev)}
            aria-label={sidebarCollapsed ? "Expand sidebar" : "Collapse sidebar"}
            aria-expanded={!sidebarCollapsed}
          >
            {sidebarCollapsed ? (
              <PanelLeftOpen size={16} aria-hidden="true" />
            ) : (
              <PanelLeftClose size={16} aria-hidden="true" />
            )}
          </button>

          <button
            type="button"
            className={styles.drawerCloseButton}
            onClick={() => {
              setMobileDrawerOpen(false);
              menuButtonRef.current?.focus();
            }}
            aria-label="Close navigation menu"
          >
            <X size={16} aria-hidden="true" />
          </button>
        </div>

        {!sidebarCollapsed || mobileDrawerOpen ? (
          <div className={styles.workspaceMeta}>
            <Badge variant={workspaceBadgeVariant}>{workspaceLabel}</Badge>
          </div>
        ) : null}

        <nav className={styles.sidebarNav} aria-label={navAriaLabel}>
          {navItems.map((item) => (
            <NavLink
              key={item.to}
              to={item.to}
              end={item.end}
              title={sidebarCollapsed ? item.label : undefined}
              onClick={() => setMobileDrawerOpen(false)}
              className={({ isActive }) =>
                [styles.navLink, isActive ? styles.navLinkActive : ""]
                  .filter(Boolean)
                  .join(" ")
              }
            >
              <span className={styles.navIcon} aria-hidden="true">
                {item.icon}
              </span>
              <span
                className={
                  sidebarCollapsed && !mobileDrawerOpen
                    ? "sr-only"
                    : styles.navLabel
                }
              >
                {item.label}
              </span>
            </NavLink>
          ))}
        </nav>

        {accountEmail && (!sidebarCollapsed || mobileDrawerOpen) ? (
          <div className={styles.sidebarFooter}>
            Signed in as <span className="mono">{accountEmail}</span>
          </div>
        ) : null}
      </aside>

      <div className={styles.workspace}>
        <header className={styles.topbar}>
          <div className={styles.topbarLeft}>
            <button
              ref={menuButtonRef}
              type="button"
              className={styles.mobileMenuButton}
              aria-label="Open navigation menu"
              aria-expanded={mobileDrawerOpen}
              aria-controls={drawerId}
              onClick={() => setMobileDrawerOpen((prev) => !prev)}
            >
              <Menu size={18} aria-hidden="true" />
            </button>

            <nav aria-label="Breadcrumb" className={styles.breadcrumbs}>
              {breadcrumbs.map((crumb, index) => {
                const isLast = index === breadcrumbs.length - 1;
                return (
                  <span
                    key={`${crumb.label}-${index}`}
                    className={styles.breadcrumbItem}
                  >
                    {index > 0 ? (
                      <ChevronRight
                        size={14}
                        className={styles.breadcrumbSep}
                        aria-hidden="true"
                      />
                    ) : null}
                    {crumb.to && !isLast ? (
                      <Link to={crumb.to} className={styles.breadcrumbLink}>
                        {crumb.label}
                      </Link>
                    ) : (
                      <span
                        className={styles.breadcrumbCurrent}
                        aria-current={isLast ? "page" : undefined}
                      >
                        {crumb.label}
                      </span>
                    )}
                  </span>
                );
              })}
            </nav>
          </div>

          <div className={styles.topbarRight}>
            {accountEmail ? (
              <div className={styles.accountChip} title={accountEmail}>
                <span className={styles.accountIcon} aria-hidden="true">
                  <UserCircle2 size={16} />
                </span>
                <span className={styles.accountEmail}>{accountEmail}</span>
              </div>
            ) : null}
            <Button variant="ghost" size="sm" onClick={onSignOut}>
              <LogOut size={15} aria-hidden="true" />
              <span>Sign Out</span>
            </Button>
          </div>
        </header>

        <main className={styles.main}>{children ?? <Outlet />}</main>
      </div>
    </div>
  );
}
