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
  // Access token is kept strictly in memory (never localStorage/sessionStorage/cookies).
  const accessTokenRef = useRef<string | null>(null);
  const [account, setAccount] = useState<AuthenticatedAccount | null>(null);
  const [isInitializing, setIsInitializing] = useState<boolean>(true);
  const [isAuthenticating, setIsAuthenticating] = useState<boolean>(false);

  const clearSession = useCallback(() => {
    accessTokenRef.current = null;
    setAccount(null);
    queryClient.clear();
  }, [queryClient]);

  useEffect(() => {
    apiClient.setTokenProvider(() => accessTokenRef.current);
    apiClient.setUnauthorizedHandler(() => {
      // Only clear if we currently hold a session to avoid redundant state churn.
      if (accessTokenRef.current !== null) {
        clearSession();
      }
    });
    setIsInitializing(false);

    return () => {
      apiClient.setTokenProvider(() => null);
      apiClient.setUnauthorizedHandler(undefined);
    };
  }, [clearSession]);

  const login = useCallback(
    async (credentials: LoginRequest): Promise<AuthenticatedAccount> => {
      setIsAuthenticating(true);
      // Ensure any prior user's cached data is cleared before establishing a new session.
      queryClient.clear();
      try {
        const loginResponse = await authApi.login(credentials);
        accessTokenRef.current = loginResponse.access_token;

        const verifiedAccount = await authApi.getMe();
        setAccount(verifiedAccount);
        return verifiedAccount;
      } catch (err) {
        accessTokenRef.current = null;
        setAccount(null);
        queryClient.clear();
        throw err;
      } finally {
        setIsAuthenticating(false);
      }
    },
    [queryClient],
  );

  const logout = useCallback(() => {
    clearSession();
  }, [clearSession]);

  const value = useMemo<AuthContextValue>(
    () => ({
      account,
      role: account?.role ?? null,
      isAuthenticated: account !== null && accessTokenRef.current !== null,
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
