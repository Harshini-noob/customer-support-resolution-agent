import { apiClient, type RequestOptions } from "@/lib/apiClient";
import type {
  AuthenticatedAccount,
  LoginRequest,
  LoginResponse,
} from "@/types/api";

export const authApi = {
  login(credentials: LoginRequest): Promise<LoginResponse> {
    return apiClient.post<LoginResponse>("/api/v1/auth/login", credentials);
  },

  getMe(options?: Omit<RequestOptions, "method" | "body">): Promise<AuthenticatedAccount> {
    return apiClient.get<AuthenticatedAccount>("/api/v1/auth/me", options);
  },

  logout(): Promise<{ status: string }> {
    return apiClient.post<{ status: string }>("/api/v1/auth/logout", undefined, {
      suppressAuthHandlers: true,
    });
  },
};
