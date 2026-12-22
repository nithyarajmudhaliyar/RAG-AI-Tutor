import React, { useRef, useState } from "react";
import { uploadPdf } from "../api";

function formatFileSize(bytes) {
  if (!bytes || bytes <= 0) return "";
  if (bytes < 1024 * 1024) {
    return `${Math.max(1, Math.round(bytes / 1024))} KB`;
  }
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export default function PdfUploader({ onUploadSuccess, activeTopic }) {
  const fileInputRef = useRef(null);
  const [selectedFile, setSelectedFile] = useState(null);
  const [topicInput, setTopicInput] = useState("");
  const [uploading, setUploading] = useState(false);
  const [isDragging, setIsDragging] = useState(false);
  const [error, setError] = useState("");

  const assignFile = (file) => {
    if (!file) {
      setSelectedFile(null);
      return;
    }
    if (!file.name.toLowerCase().endsWith(".pdf")) {
      setError("Only .pdf files are supported.");
      return;
    }
    setSelectedFile(file);
    setError("");
  };

  const handleFileChange = (event) => {
    assignFile(event.target.files?.[0] || null);
  };

  const handleDragOver = (event) => {
    event.preventDefault();
    if (!uploading) {
      setIsDragging(true);
    }
  };

  const handleDragLeave = (event) => {
    event.preventDefault();
    setIsDragging(false);
  };

  const handleDrop = (event) => {
    event.preventDefault();
    setIsDragging(false);
    if (uploading) return;
    const dropped = event.dataTransfer?.files?.[0] || null;
    assignFile(dropped);
  };

  const handleSubmit = async (event) => {
    event.preventDefault();
    if (!selectedFile) {
      setError("Please select a PDF file first.");
      return;
    }

    setUploading(true);
    setError("");
    try {
      const result = await uploadPdf(selectedFile, topicInput);
      onUploadSuccess(result);
      setSelectedFile(null);
      if (fileInputRef.current) {
        fileInputRef.current.value = "";
      }
    } catch (err) {
      setError(err.message || "Failed to upload and index PDF.");
    } finally {
      setUploading(false);
    }
  };

  return (
    <section className="panel-card uploader-card" aria-label="PDF Upload">
      <div className="panel-header">
        <div className="panel-title-group">
          <span className="step-badge">1</span>
          <div>
            <h2>Study Material</h2>
            <p className="muted-text">
              Text-based PDFs with embedded or vector figures
            </p>
          </div>
        </div>
        {activeTopic && (
          <span className="status-pill status-ready">
            <span className="status-dot" aria-hidden="true" />
            Ready
          </span>
        )}
      </div>

      <form className="uploader-form" onSubmit={handleSubmit}>
        <label
          className={`dropzone ${isDragging ? "dropzone-active" : ""} ${
            selectedFile ? "dropzone-selected" : ""
          } ${uploading ? "dropzone-disabled" : ""}`}
          onDragOver={handleDragOver}
          onDragLeave={handleDragLeave}
          onDrop={handleDrop}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept=".pdf,application/pdf"
            onChange={handleFileChange}
            disabled={uploading}
            className="file-input-hidden"
          />
          <div className="dropzone-icon" aria-hidden="true">
            <svg width="24" height="24" viewBox="0 0 24 24" fill="none">
              <path
                d="M14 2H7a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V7l-5-5Z"
                stroke="currentColor"
                strokeWidth="1.75"
                strokeLinejoin="round"
              />
              <path
                d="M14 2v5h5M12 18v-6m0 0-2.5 2.5M12 12l2.5 2.5"
                stroke="currentColor"
                strokeWidth="1.75"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </svg>
          </div>
          {selectedFile ? (
            <div className="dropzone-file-info">
              <span className="dropzone-filename">{selectedFile.name}</span>
              <span className="dropzone-meta">
                {formatFileSize(selectedFile.size)} · Ready to index
              </span>
            </div>
          ) : (
            <div className="dropzone-copy">
              <span className="dropzone-title">
                Drop a PDF here or <span className="dropzone-link">browse</span>
              </span>
              <span className="dropzone-meta">
                Scanned image-only PDFs are rejected
              </span>
            </div>
          )}
        </label>

        <div className="uploader-controls">
          <label className="field-group">
            <span className="field-label">Topic ID (optional)</span>
            <input
              type="text"
              className="text-input"
              placeholder="Auto from filename (e.g. sound)"
              value={topicInput}
              onChange={(e) => setTopicInput(e.target.value)}
              disabled={uploading}
              maxLength={64}
            />
          </label>

          <button
            type="submit"
            className="primary-btn upload-submit-btn"
            disabled={uploading || !selectedFile}
          >
            {uploading ? (
              <>
                <span className="btn-spinner" aria-hidden="true" />
                Indexing PDF &amp; Figures...
              </>
            ) : (
              "Upload & Index PDF"
            )}
          </button>
        </div>
      </form>

      {error && (
        <div className="alert alert-error" role="alert">
          {error}
        </div>
      )}

      {activeTopic && !error && (
        <div className="indexed-summary" role="status">
          <div className="indexed-file-row">
            <span className="indexed-file-label">Active file</span>
            <code className="indexed-file-name">{activeTopic.filename}</code>
          </div>
          <div className="metrics-grid">
            <div className="metric-tile">
              <span className="metric-value">{activeTopic.pageCount}</span>
              <span className="metric-label">Pages</span>
            </div>
            <div className="metric-tile">
              <span className="metric-value">{activeTopic.chunkCount}</span>
              <span className="metric-label">Chunks</span>
            </div>
            <div className="metric-tile">
              <span className="metric-value">{activeTopic.images ?? 0}</span>
              <span className="metric-label">Diagrams</span>
            </div>
            <div className="metric-tile metric-tile-topic">
              <span className="metric-value" title={activeTopic.topicId}>
                {activeTopic.topicId}
              </span>
              <span className="metric-label">Topic ID</span>
            </div>
          </div>
        </div>
      )}
    </section>
  );
}
