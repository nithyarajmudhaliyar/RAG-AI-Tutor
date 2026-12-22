const ACTIVE_TOPIC_KEY = "aitutor_active_topic";
const chatHistoryKey = (topicId) => `aitutor_chat_${topicId}`;

/**
 * Read active topic metadata from localStorage safely.
 */
export function loadActiveTopic() {
  try {
    const raw = window.localStorage.getItem(ACTIVE_TOPIC_KEY);
    if (!raw) {
      return null;
    }
    const parsed = JSON.parse(raw);
    if (
      !parsed ||
      typeof parsed !== "object" ||
      typeof parsed.topicId !== "string" ||
      !parsed.topicId.trim() ||
      typeof parsed.filename !== "string"
    ) {
      return null;
    }
    return {
      ...parsed,
      pageCount: parsed.pageCount ?? parsed.pages ?? 0,
      chunkCount: parsed.chunkCount ?? parsed.chunks ?? 0,
      images: parsed.images ?? 0,
    };
  } catch {
    return null;
  }
}

/**
 * Persist active topic metadata to localStorage safely.
 * @param {object} topicInfo
 */
export function saveActiveTopic(topicInfo) {
  try {
    if (!topicInfo || !topicInfo.topicId) {
      window.localStorage.removeItem(ACTIVE_TOPIC_KEY);
      return;
    }
    window.localStorage.setItem(ACTIVE_TOPIC_KEY, JSON.stringify(topicInfo));
  } catch {
    // Ignore storage quota or private-mode errors.
  }
}

/**
 * Remove stored active topic metadata.
 */
export function clearActiveTopic() {
  try {
    window.localStorage.removeItem(ACTIVE_TOPIC_KEY);
  } catch {
    // Ignore storage errors.
  }
}

/**
 * Read saved chat messages for a topicId safely.
 * @param {string} topicId
 */
export function loadChatHistory(topicId) {
  if (!topicId) {
    return [];
  }
  try {
    const raw = window.localStorage.getItem(chatHistoryKey(topicId));
    if (!raw) {
      return [];
    }
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

/**
 * Persist chat messages for a topicId safely.
 * @param {string} topicId
 * @param {Array<object>} messages
 */
export function saveChatHistory(topicId, messages) {
  if (!topicId) {
    return;
  }
  try {
    window.localStorage.setItem(
      chatHistoryKey(topicId),
      JSON.stringify(Array.isArray(messages) ? messages : [])
    );
  } catch {
    // Ignore storage quota or private-mode errors.
  }
}

/**
 * Remove saved chat history for a topicId safely.
 * @param {string} topicId
 */
export function clearChatHistory(topicId) {
  if (!topicId) {
    return;
  }
  try {
    window.localStorage.removeItem(chatHistoryKey(topicId));
  } catch {
    // Ignore storage errors.
  }
}
