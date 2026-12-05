import { apiClient } from "@/lib/apiClient";
import type {
  AuthenticatedAccount,
  LoginRequest,
  LoginResponse,
} from "@/types/api";

export const authApi = {
  login(credentials: LoginRequest): Promise<LoginResponse> {
    return apiClient.post<LoginResponse>("/api/v1/auth/login", credentials);
  },

  getMe(): Promise<AuthenticatedAccount> {
    return apiClient.get<AuthenticatedAccount>("/api/v1/auth/me");
  },
};
