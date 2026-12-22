import React, { useEffect, useRef, useState } from "react";
import MessageBubble from "./MessageBubble";

const SUGGESTED_PROMPTS = [
  "Summarize the key concepts covered in this chapter.",
  "Explain the main diagram or experiment from this PDF.",
  "List the important definitions and formulas from these pages.",
];

export default function ChatWindow({
  activeTopic,
  messages,
  isLoading,
  error,
  onSendQuestion,
  onClearChat,
}) {
  const [question, setQuestion] = useState("");
  const endOfMessagesRef = useRef(null);

  const isDisabled = !activeTopic || isLoading;

  useEffect(() => {
    endOfMessagesRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, isLoading]);

  const handleSubmit = async (event) => {
    event.preventDefault();
    const trimmed = question.trim();
    if (!trimmed || isDisabled) {
      return;
    }
    setQuestion("");
    await onSendQuestion(trimmed);
  };

  const handlePromptClick = async (promptText) => {
    if (isDisabled) return;
    await onSendQuestion(promptText);
  };

  return (
    <section className="panel-card chat-card" aria-label="Tutor Chat">
      <div className="panel-header chat-header">
        <div className="panel-title-group">
          <span className="step-badge">2</span>
          <div>
            <h2>AI Study Tutor</h2>
            <p className="muted-text">
              {activeTopic
                ? `Grounded in "${activeTopic.filename}" (${activeTopic.topicId})`
                : "Upload a PDF in the left panel to start asking questions"}
            </p>
          </div>
        </div>
        {activeTopic && messages.length > 0 && (
          <button
            type="button"
            className="secondary-btn"
            onClick={onClearChat}
            disabled={isLoading}
          >
            Clear chat
          </button>
        )}
      </div>

      <div className="message-list">
        {!activeTopic && (
          <div className="empty-state">
            <div className="empty-icon" aria-hidden="true">
              <svg width="28" height="28" viewBox="0 0 24 24" fill="none">
                <path
                  d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20"
                  stroke="currentColor"
                  strokeWidth="1.75"
                  strokeLinecap="round"
                />
                <path
                  d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2Z"
                  stroke="currentColor"
                  strokeWidth="1.75"
                  strokeLinejoin="round"
                />
              </svg>
            </div>
            <h3>No PDF indexed yet</h3>
            <p>
              Upload a textbook chapter or study notes PDF on the left. Answers stay
              strictly grounded in your document with exact page citations and matching
              diagrams.
            </p>
          </div>
        )}

        {activeTopic && messages.length === 0 && (
          <div className="empty-state">
            <div className="empty-icon empty-icon-ready" aria-hidden="true">
              <svg width="26" height="26" viewBox="0 0 24 24" fill="none">
                <path
                  d="M12 3 14.4 8.6 20 11l-5.6 2.4L12 19l-2.4-5.6L4 11l5.6-2.4L12 3Z"
                  stroke="currentColor"
                  strokeWidth="1.8"
                  strokeLinejoin="round"
                />
              </svg>
            </div>
            <h3>Ready to study {activeTopic.filename}</h3>
            <p>
              Ask any question about the indexed pages, or try a quick prompt below:
            </p>
            <div className="prompt-chips">
              {SUGGESTED_PROMPTS.map((promptText) => (
                <button
                  key={promptText}
                  type="button"
                  className="prompt-chip"
                  onClick={() => handlePromptClick(promptText)}
                  disabled={isDisabled}
                >
                  {promptText}
                </button>
              ))}
            </div>
          </div>
        )}

        {messages.map((msg) => (
          <MessageBubble key={msg.id} message={msg} />
        ))}

        {isLoading && (
          <div className="loading-indicator" role="status">
            <span className="typing-dots" aria-hidden="true">
              <span />
              <span />
              <span />
            </span>
            Searching PDF excerpts &amp; matching diagrams...
          </div>
        )}
        <div ref={endOfMessagesRef} />
      </div>

      {error && (
        <div className="alert alert-error chat-error" role="alert">
          {error}
        </div>
      )}

      <form className="chat-form" onSubmit={handleSubmit}>
        <input
          type="text"
          className="text-input chat-input"
          placeholder={
            activeTopic
              ? "Ask a question about your uploaded PDF..."
              : "Upload a PDF to enable chat..."
          }
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          disabled={isDisabled}
          maxLength={2000}
        />
        <button
          type="submit"
          className="primary-btn send-btn"
          disabled={isDisabled || !question.trim()}
        >
          <span>{isLoading ? "Thinking..." : "Ask"}</span>
          {!isLoading && (
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" aria-hidden="true">
              <path
                d="M5 12h14m0 0-6-6m6 6-6 6"
                stroke="currentColor"
                strokeWidth="2"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </svg>
          )}
        </button>
      </form>
    </section>
  );
}
