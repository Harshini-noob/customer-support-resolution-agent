import { createCorrelationId } from "@/lib/correlation";

export type TokenProvider = () => string | null;

export type ApiErrorCode =
  | "unauthorized"
  | "forbidden"
  | "not_found"
  | "conflict"
  | "validation_error"
  | "network_error"
  | "server_error"
  | "unknown_error";

export interface NormalizedApiError {
  status: number;
  code: ApiErrorCode;
  message: string;
  correlationId: string | null;
  workflowReference?: string | null;
}

export class ApiClientError extends Error implements NormalizedApiError {
  public readonly status: number;
  public readonly code: ApiErrorCode;
  public readonly correlationId: string | null;
  public readonly workflowReference: string | null;

  constructor(error: NormalizedApiError) {
    super(error.message);
    this.name = "ApiClientError";
    this.status = error.status;
    this.code = error.code;
    this.correlationId = error.correlationId;
    this.workflowReference = error.workflowReference ?? null;
  }

  get isUnauthorized(): boolean {
    return this.status === 401;
  }

  get isForbidden(): boolean {
    return this.status === 403;
  }
}

function mapStatusToCode(status: number): ApiErrorCode {
  if (status === 401) return "unauthorized";
  if (status === 403) return "forbidden";
  if (status === 404) return "not_found";
  if (status === 409) return "conflict";
  if (status === 422 || status === 400) return "validation_error";
  if (status >= 500) return "server_error";
  return "unknown_error";
}

function extractErrorMessage(payload: unknown, fallback: string): string {
  if (typeof payload === "object" && payload !== null) {
    const record = payload as Record<string, unknown>;
    if (typeof record.detail === "string" && record.detail.trim()) {
      return record.detail;
    }
    if (typeof record.detail === "object" && record.detail !== null && !Array.isArray(record.detail)) {
      const detailObj = record.detail as Record<string, unknown>;
      if (typeof detailObj.message === "string" && detailObj.message.trim()) {
        return detailObj.message;
      }
    }
    if (Array.isArray(record.detail) && record.detail.length > 0) {
      const first = record.detail[0];
      if (
        typeof first === "object" &&
        first !== null &&
        typeof (first as Record<string, unknown>).msg === "string"
      ) {
        return String((first as Record<string, unknown>).msg);
      }
    }
    if (typeof record.message === "string" && record.message.trim()) {
      return record.message;
    }
  }
  return fallback;
}

function extractWorkflowReference(payload: unknown): string | null {
  if (typeof payload !== "object" || payload === null) return null;
  const record = payload as Record<string, unknown>;
  if (typeof record.workflow_reference === "string" && record.workflow_reference.trim()) {
    return record.workflow_reference.trim();
  }
  if (typeof record.detail === "object" && record.detail !== null && !Array.isArray(record.detail)) {
    const detailObj = record.detail as Record<string, unknown>;
    if (typeof detailObj.workflow_reference === "string" && detailObj.workflow_reference.trim()) {
      return detailObj.workflow_reference.trim();
    }
  }
  return null;
}

export interface ApiClientConfig {
  baseUrl?: string;
  getAccessToken?: TokenProvider;
  onUnauthorized?: () => void;
  onForbidden?: () => void;
}

export interface RequestOptions {
  method?: "GET" | "POST" | "PUT" | "PATCH" | "DELETE";
  body?: unknown;
  headers?: Record<string, string>;
  signal?: AbortSignal;
  correlationId?: string;
  suppressAuthHandlers?: boolean;
}

export class ApiClient {
  private readonly baseUrl: string;
  private getAccessToken: TokenProvider;
  private onUnauthorized?: () => void;
  private onForbidden?: () => void;

  constructor(config: ApiClientConfig = {}) {
    const configuredBase =
      config.baseUrl ?? import.meta.env.VITE_API_BASE_URL ?? "";
    this.baseUrl = configuredBase.replace(/\/+$/, "");
    this.getAccessToken = config.getAccessToken ?? (() => null);
    this.onUnauthorized = config.onUnauthorized;
    this.onForbidden = config.onForbidden;
  }

  public setTokenProvider(provider: TokenProvider): void {
    this.getAccessToken = provider;
  }

  public setUnauthorizedHandler(handler: (() => void) | undefined): void {
    this.onUnauthorized = handler;
  }

  public setForbiddenHandler(handler: (() => void) | undefined): void {
    this.onForbidden = handler;
  }

  public async request<T>(path: string, options: RequestOptions = {}): Promise<T> {
    const normalizedPath = path.startsWith("/") ? path : `/${path}`;
    const url = `${this.baseUrl}${normalizedPath}`;
    const correlationId = options.correlationId ?? createCorrelationId();

    const headers = new Headers(options.headers);
    headers.set("Accept", "application/json");
    headers.set("X-Correlation-ID", correlationId);

    if (options.body !== undefined) {
      headers.set("Content-Type", "application/json");
    }

    const token = this.getAccessToken();
    if (token && token.trim()) {
      headers.set("Authorization", `Bearer ${token.trim()}`);
    }

    let response: Response;
    try {
      response = await fetch(url, {
        method: options.method ?? "GET",
        headers,
        body: options.body !== undefined ? JSON.stringify(options.body) : undefined,
        signal: options.signal,
        credentials: this.baseUrl ? "include" : "same-origin",
      });
    } catch {
      throw new ApiClientError({
        status: 0,
        code: "network_error",
        message: "Unable to reach the ResolveAI API server.",
        correlationId,
      });
    }

    const responseCorrelationId =
      response.headers.get("X-Correlation-ID") ?? correlationId;

    let parsedBody: unknown = null;
    const contentType = response.headers.get("content-type") ?? "";
    if (contentType.includes("application/json")) {
      try {
        parsedBody = await response.json();
      } catch {
        parsedBody = null;
      }
    }

    if (!response.ok) {
      if (!options.suppressAuthHandlers) {
        if (response.status === 401) {
          this.onUnauthorized?.();
        } else if (response.status === 403) {
          this.onForbidden?.();
        }
      }

      throw new ApiClientError({
        status: response.status,
        code: mapStatusToCode(response.status),
        message: extractErrorMessage(
          parsedBody,
          `Request failed with status ${response.status}.`,
        ),
        correlationId: responseCorrelationId,
        workflowReference: extractWorkflowReference(parsedBody),
      });
    }

    return parsedBody as T;
  }

  public get<T>(path: string, options?: Omit<RequestOptions, "method" | "body">): Promise<T> {
    return this.request<T>(path, { ...options, method: "GET" });
  }

  public post<T>(
    path: string,
    body?: unknown,
    options?: Omit<RequestOptions, "method" | "body">,
  ): Promise<T> {
    return this.request<T>(path, { ...options, method: "POST", body });
  }
}

export const apiClient = new ApiClient();
