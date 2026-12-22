import React, { useEffect, useState } from "react";

export default function ExtractedDiagramsStrip({ images, topicId }) {
  const [isOpen, setIsOpen] = useState(true);
  const [selectedImage, setSelectedImage] = useState(null);

  useEffect(() => {
    setIsOpen(true);
    setSelectedImage(null);
  }, [topicId]);

  useEffect(() => {
    if (!selectedImage) {
      return undefined;
    }
    const handleKeyDown = (event) => {
      if (event.key === "Escape") {
        setSelectedImage(null);
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [selectedImage]);

  return (
    <section className="panel-card gallery-card" aria-label="Extracted Diagrams">
      <button
        type="button"
        className="gallery-toggle"
        aria-expanded={isOpen}
        onClick={() => setIsOpen((prev) => !prev)}
      >
        <span className="gallery-toggle-left">
          <span className="step-badge step-badge-soft">
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none">
              <rect
                x="3"
                y="4"
                width="18"
                height="16"
                rx="2"
                stroke="currentColor"
                strokeWidth="2"
              />
              <circle cx="8.5" cy="9.5" r="1.5" fill="currentColor" />
              <path
                d="m21 16-5-5-6 6-2-2-5 5"
                stroke="currentColor"
                strokeWidth="2"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </svg>
          </span>
          <span className="gallery-toggle-title">
            Extracted Diagrams ({images.length})
          </span>
        </span>
        <span className="gallery-toggle-hint">
          {isOpen ? "Hide" : "Show"}
          <svg
            className={`chevron-icon ${isOpen ? "chevron-open" : ""}`}
            width="16"
            height="16"
            viewBox="0 0 24 24"
            fill="none"
          >
            <path
              d="m6 9 6 6 6-6"
              stroke="currentColor"
              strokeWidth="2"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          </svg>
        </span>
      </button>

      {isOpen && (
        <div className="gallery-body">
          {images.length === 0 ? (
            <p className="muted-text gallery-empty">
              No educational diagrams were extracted from this PDF.
            </p>
          ) : (
            <div className="gallery-grid">
              {images.map((img) => (
                <button
                  key={img.id}
                  type="button"
                  className="gallery-thumb-card"
                  onClick={() => setSelectedImage(img)}
                  title={`${img.title}${img.page ? ` (Page ${img.page})` : ""}`}
                >
                  <div className="gallery-thumb-frame">
                    <img
                      src={img.url}
                      alt={img.title}
                      className="gallery-thumb-img"
                      loading="lazy"
                    />
                    {img.page && (
                      <span className="gallery-thumb-page">p.{img.page}</span>
                    )}
                  </div>
                  <div className="gallery-thumb-meta">
                    <span className="gallery-thumb-title">{img.title}</span>
                  </div>
                </button>
              ))}
            </div>
          )}
        </div>
      )}

      {selectedImage && (
        <div
          className="lightbox-backdrop"
          role="dialog"
          aria-modal="true"
          aria-label={selectedImage.title}
          onClick={() => setSelectedImage(null)}
        >
          <div
            className="lightbox-dialog"
            onClick={(event) => event.stopPropagation()}
          >
            <div className="lightbox-header">
              <div>
                <h3 className="lightbox-title">{selectedImage.title}</h3>
                {selectedImage.page && (
                  <span className="page-chip">Page {selectedImage.page}</span>
                )}
              </div>
              <button
                type="button"
                className="lightbox-close"
                onClick={() => setSelectedImage(null)}
                aria-label="Close preview"
              >
                ✕
              </button>
            </div>
            <img
              src={selectedImage.url}
              alt={selectedImage.title}
              className="lightbox-image"
            />
            {selectedImage.description && (
              <p className="lightbox-description">{selectedImage.description}</p>
            )}
          </div>
        </div>
      )}
    </section>
  );
}
