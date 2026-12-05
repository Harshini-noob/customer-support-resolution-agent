import { Eye, EyeOff } from "lucide-react";
import { useState, type FormEvent } from "react";
import { Navigate, useLocation, useNavigate } from "react-router-dom";
import { Button, Card, ErrorState, Input } from "@/components";
import { useAuth } from "@/features/auth/AuthContext";
import { ApiClientError } from "@/lib/apiClient";
import type { AccountRole } from "@/types/api";

interface LocationState {
  from?: { pathname?: string; search?: string };
}

function resolvePostLoginPath(role: AccountRole, state: LocationState | null): string {
  const requestedPath = state?.from?.pathname;
  const search = state?.from?.search ?? "";

  if (role === "customer") {
    if (requestedPath && requestedPath.startsWith("/customer")) {
      return `${requestedPath}${search}`;
    }
    return "/customer";
  }

  if (requestedPath && requestedPath.startsWith("/reviewer")) {
    return `${requestedPath}${search}`;
  }
  return "/reviewer";
}

export function LoginPage() {
  const { account, isAuthenticated, isAuthenticating, login } = useAuth();
  const navigate = useNavigate();
  const location = useLocation();
  const locationState = (location.state as LocationState | null) ?? null;

  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const [emailError, setEmailError] = useState<string | undefined>();
  const [passwordError, setPasswordError] = useState<string | undefined>();
  const [submitError, setSubmitError] = useState<{
    message: string;
    correlationId: string | null;
    retryable: boolean;
  } | null>(null);

  if (isAuthenticated && account) {
    return (
      <Navigate
        to={resolvePostLoginPath(account.role, locationState)}
        replace
      />
    );
  }

  async function executeLogin() {
    if (isAuthenticating) return;

    const trimmedEmail = email.trim();
    let hasValidationError = false;
    if (!trimmedEmail) {
      setEmailError("Email address is required.");
      hasValidationError = true;
    } else {
      setEmailError(undefined);
    }

    if (!password) {
      setPasswordError("Password is required.");
      hasValidationError = true;
    } else {
      setPasswordError(undefined);
    }

    if (hasValidationError) return;

    setSubmitError(null);
    try {
      const verifiedAccount = await login({
        email: trimmedEmail,
        password,
      });
      navigate(resolvePostLoginPath(verifiedAccount.role, locationState), {
        replace: true,
      });
    } catch (err) {
      if (err instanceof ApiClientError) {
        const isNetwork = err.code === "network_error";
        setSubmitError({
          message:
            err.status === 401
              ? "Invalid email or password."
              : err.message,
          correlationId: err.correlationId,
          retryable: isNetwork,
        });
      } else {
        setSubmitError({
          message: "Unable to sign in right now. Please try again.",
          correlationId: null,
          retryable: true,
        });
      }
    }
  }

  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    void executeLogin();
  }

  return (
    <Card
      title="Sign in to ResolveAI"
      subtitle="Enter your account credentials to access your workspace."
    >
      <form
        onSubmit={handleSubmit}
        noValidate
        style={{ display: "grid", gap: "1rem" }}
      >
        {submitError ? (
          <ErrorState
            title="Authentication failed"
            message={submitError.message}
            correlationId={submitError.correlationId}
            onRetry={submitError.retryable ? () => void executeLogin() : undefined}
          />
        ) : null}

        <Input
          label="Email address"
          type="email"
          name="email"
          autoComplete="email"
          placeholder="you@example.com"
          value={email}
          error={emailError}
          disabled={isAuthenticating}
          onChange={(e) => {
            setEmail(e.target.value);
            if (emailError) setEmailError(undefined);
          }}
        />

        <div style={{ position: "relative" }}>
          <Input
            label="Password"
            type={showPassword ? "text" : "password"}
            name="password"
            autoComplete="current-password"
            placeholder="Enter your password"
            value={password}
            error={passwordError}
            disabled={isAuthenticating}
            style={{ paddingRight: "2.75rem" }}
            onChange={(e) => {
              setPassword(e.target.value);
              if (passwordError) setPasswordError(undefined);
            }}
          />
          <button
            type="button"
            onClick={() => setShowPassword((prev) => !prev)}
            aria-label={showPassword ? "Hide password" : "Show password"}
            aria-pressed={showPassword}
            disabled={isAuthenticating}
            style={{
              position: "absolute",
              right: "0.5rem",
              top: "2.05rem",
              display: "inline-flex",
              alignItems: "center",
              justifyContent: "center",
              width: "2rem",
              height: "2rem",
              border: "none",
              background: "transparent",
              color: "var(--color-text-secondary)",
              cursor: "pointer",
              borderRadius: "var(--radius-sm)",
            }}
          >
            {showPassword ? (
              <EyeOff size={16} aria-hidden="true" />
            ) : (
              <Eye size={16} aria-hidden="true" />
            )}
          </button>
        </div>

        <Button
          type="submit"
          variant="primary"
          loading={isAuthenticating}
          disabled={isAuthenticating}
        >
          {isAuthenticating ? "Signing in..." : "Sign In"}
        </Button>
      </form>
    </Card>
  );
}
