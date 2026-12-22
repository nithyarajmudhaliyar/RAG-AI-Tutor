const API_BASE = "/api";

export class ApiError extends Error {
  /**
   * @param {string} message
   * @param {number} status
   */
  constructor(message, status) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

async function parseJsonResponse(response) {
  let payload = null;
  const contentType = response.headers.get("content-type") || "";
  if (contentType.includes("application/json")) {
    payload = await response.json();
  } else {
    const text = await response.text();
    payload = text ? { detail: text } : null;
  }

  if (!response.ok) {
    const message =
      (payload && (payload.detail || payload.message)) ||
      `Request failed with status ${response.status}`;
    throw new ApiError(message, response.status);
  }

  return payload;
}

/**
 * Upload a text-based PDF to parse, chunk, and index into FAISS.
 * @param {File} file
 * @param {string} [topicId]
 */
export async function uploadPdf(file, topicId = "") {
  const formData = new FormData();
  formData.append("file", file);
  if (topicId && topicId.trim()) {
    formData.append("topicId", topicId.trim());
  }

  const response = await fetch(`${API_BASE}/upload`, {
    method: "POST",
    body: formData,
  });
  return parseJsonResponse(response);
}

/**
 * Ask the AI Tutor a question grounded in the uploaded topic's PDF.
 * @param {string} topicId
 * @param {string} question
 */
export async function sendChat(topicId, question) {
  const response = await fetch(`${API_BASE}/chat`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify({ topicId, question }),
  });
  return parseJsonResponse(response);
}

/**
 * Fetch available diagrams ranked for a given topicId.
 * @param {string} topicId
 */
export async function fetchImages(topicId) {
  const response = await fetch(
    `${API_BASE}/images/${encodeURIComponent(topicId)}`
  );
  return parseJsonResponse(response);
}
