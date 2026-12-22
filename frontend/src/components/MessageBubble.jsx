import React, { useEffect, useState } from "react";

export default function MessageBubble({ message }) {
  const isUser = message.role === "user";
  const [zoomedImage, setZoomedImage] = useState(null);

  useEffect(() => {
    if (!zoomedImage) {
      return undefined;
    }
    const onKeyDown = (event) => {
      if (event.key === "Escape") {
        setZoomedImage(null);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [zoomedImage]);

  return (
    <article
      className={`message-row ${isUser ? "message-user" : "message-assistant"}`}
    >
      {!isUser && (
        <div className="avatar avatar-tutor" aria-hidden="true">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none">
            <path
              d="M12 3 14.4 8.6 20 11l-5.6 2.4L12 19l-2.4-5.6L4 11l5.6-2.4L12 3Z"
              stroke="currentColor"
              strokeWidth="1.9"
              strokeLinejoin="round"
            />
          </svg>
        </div>
      )}

      <div
        className={`message-bubble ${
          isUser
            ? "bubble-user"
            : message.refused
            ? "bubble-refused"
            : "bubble-assistant"
        }`}
      >
        <div className="message-meta">
          <span className="message-sender">
            {isUser ? "You" : "AI Tutor"}
          </span>
          {!isUser && message.refused && (
            <span className="refusal-badge">Out of Scope / Grounded Refusal</span>
          )}
        </div>

        <div className="message-text">{message.text}</div>

        {!isUser && message.citedPages && message.citedPages.length > 0 && (
          <div className="citations-block">
            <div className="citations-pages">
              <span className="citations-label">Cited Pages</span>
              {message.citedPages.map((page) => (
                <span key={page} className="page-chip">
                  Page {page}
                </span>
              ))}
            </div>
            {message.citations && message.citations.length > 0 && (
              <details className="citations-details">
                <summary>
                  Source excerpts ({message.citations.length})
                </summary>
                <ul className="excerpt-list">
                  {message.citations.map((c) => (
                    <li key={c.chunkId} className="excerpt-item">
                      <div className="excerpt-header">
                        <span className="excerpt-tag">
                          Page {c.page} · {c.chunkId}
                        </span>
                        <span className="excerpt-score">
                          {Math.round(Number(c.score ?? 0) * 100)}% match
                        </span>
                      </div>
                      <p className="excerpt-snippet">{c.snippet}</p>
                    </li>
                  ))}
                </ul>
              </details>
            )}
          </div>
        )}

        {!isUser && message.image && (
          <figure className="diagram-card">
            <button
              type="button"
              className="diagram-zoom-btn"
              onClick={() => setZoomedImage(message.image)}
              title="Click to enlarge diagram"
            >
              <img
                src={message.image.url}
                alt={message.image.title}
                className="diagram-image"
                loading="lazy"
              />
            </button>
            <figcaption className="diagram-caption">
              <strong>{message.image.title}</strong>
              {message.image.reason && <span> — {message.image.reason}</span>}
            </figcaption>
          </figure>
        )}
      </div>

      {isUser && (
        <div className="avatar avatar-user" aria-hidden="true">
          You
        </div>
      )}

      {zoomedImage && (
        <div
          className="lightbox-backdrop"
          role="dialog"
          aria-modal="true"
          aria-label={zoomedImage.title}
          onClick={() => setZoomedImage(null)}
        >
          <div
            className="lightbox-dialog"
            onClick={(event) => event.stopPropagation()}
          >
            <div className="lightbox-header">
              <div>
                <h3 className="lightbox-title">{zoomedImage.title}</h3>
                {zoomedImage.page && (
                  <span className="page-chip">Page {zoomedImage.page}</span>
                )}
              </div>
              <button
                type="button"
                className="lightbox-close"
                onClick={() => setZoomedImage(null)}
                aria-label="Close preview"
              >
                ✕
              </button>
            </div>
            <img
              src={zoomedImage.url}
              alt={zoomedImage.title}
              className="lightbox-image"
            />
            {zoomedImage.description && (
              <p className="lightbox-description">{zoomedImage.description}</p>
            )}
          </div>
        </div>
      )}
    </article>
  );
}
