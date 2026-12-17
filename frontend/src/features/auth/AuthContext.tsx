import { useQueryClient } from "@tanstack/react-query";
import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from "react";
import { authApi } from "@/features/auth/authApi";
import { apiClient } from "@/lib/apiClient";
import type {
  AccountRole,
  AuthenticatedAccount,
  LoginRequest,
} from "@/types/api";

export interface AuthState {
  account: AuthenticatedAccount | null;
  role: AccountRole | null;
  isAuthenticated: boolean;
  isInitializing: boolean;
  isAuthenticating: boolean;
}

export interface AuthContextValue extends AuthState {
  login: (credentials: LoginRequest) => Promise<AuthenticatedAccount>;
  logout: () => void;
}

const AuthContext = createContext<AuthContextValue | null>(null);

export interface AuthProviderProps {
  children: ReactNode;
}

export function AuthProvider({ children }: AuthProviderProps) {
  const queryClient = useQueryClient();
  // Access token stays in memory when returned by login; browser refreshes restore
  // the session via the server-set HttpOnly cookie (never localStorage/sessionStorage).
  const accessTokenRef = useRef<string | null>(null);
  const accountRef = useRef<AuthenticatedAccount | null>(null);
  const [account, setAccount] = useState<AuthenticatedAccount | null>(null);
  const [isInitializing, setIsInitializing] = useState<boolean>(true);
  const [isAuthenticating, setIsAuthenticating] = useState<boolean>(false);

  const setAccountState = useCallback((nextAccount: AuthenticatedAccount | null) => {
    accountRef.current = nextAccount;
    setAccount(nextAccount);
  }, []);

  const clearSession = useCallback(() => {
    accessTokenRef.current = null;
    setAccountState(null);
    queryClient.clear();
  }, [queryClient, setAccountState]);

  useEffect(() => {
    let cancelled = false;
    apiClient.setTokenProvider(() => accessTokenRef.current);
    apiClient.setUnauthorizedHandler(() => {
      // Clear active sessions (both bearer-backed and cookie-restored) on 401.
      if (accessTokenRef.current !== null || accountRef.current !== null) {
        clearSession();
      }
    });

    void authApi
      .getMe({ suppressAuthHandlers: true })
      .then((verifiedAccount) => {
        if (cancelled) return;
        // Avoid overwriting a session started manually while bootstrap was in flight.
        if (accountRef.current === null && verifiedAccount) {
          setAccountState(verifiedAccount);
        }
      })
      .catch(() => {
        // Expected 401 when no valid session cookie is present.
      })
      .finally(() => {
        if (!cancelled) {
          setIsInitializing(false);
        }
      });

    return () => {
      cancelled = true;
      apiClient.setTokenProvider(() => null);
      apiClient.setUnauthorizedHandler(undefined);
    };
  }, [clearSession, setAccountState]);

  const login = useCallback(
    async (credentials: LoginRequest): Promise<AuthenticatedAccount> => {
      setIsAuthenticating(true);
      // Ensure any prior user's cached data is cleared before establishing a new session.
      queryClient.clear();
      try {
        const loginResponse = await authApi.login(credentials);
        accessTokenRef.current = loginResponse.access_token;

        const verifiedAccount = await authApi.getMe();
        setAccountState(verifiedAccount);
        return verifiedAccount;
      } catch (err) {
        accessTokenRef.current = null;
        setAccountState(null);
        queryClient.clear();
        throw err;
      } finally {
        setIsAuthenticating(false);
      }
    },
    [queryClient, setAccountState],
  );

  const logout = useCallback(() => {
    void authApi.logout().catch(() => undefined);
    clearSession();
  }, [clearSession]);

  const value = useMemo<AuthContextValue>(
    () => ({
      account,
      role: account?.role ?? null,
      isAuthenticated: account !== null,
      isInitializing,
      isAuthenticating,
      login,
      logout,
    }),
    [account, isInitializing, isAuthenticating, login, logout],
  );

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth(): AuthContextValue {
  const ctx = useContext(AuthContext);
  if (!ctx) {
    throw new Error("useAuth must be used within an AuthProvider.");
  }
  return ctx;
}
