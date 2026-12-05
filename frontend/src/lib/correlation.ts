/**
 * Generate a 32-character hex correlation ID compatible with backend trace_id rules.
 */
export function createCorrelationId(): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID().replaceAll("-", "");
  }
  const bytes = new Array<string>(16);
  for (let i = 0; i < 16; i += 1) {
    bytes[i] = Math.floor(Math.random() * 256)
      .toString(16)
      .padStart(2, "0");
  }
  return bytes.join("");
}
