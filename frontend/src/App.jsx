import React, { useEffect, useRef, useState } from "react";
import { fetchImages, sendChat } from "./api";
import ChatWindow from "./components/ChatWindow";
import ExtractedDiagramsStrip from "./components/ExtractedDiagramsStrip";
import PdfUploader from "./components/PdfUploader";
import {
  clearActiveTopic,
  clearChatHistory,
  loadActiveTopic,
  loadChatHistory,
  saveActiveTopic,
  saveChatHistory,
} from "./storage";

export default function App() {
  const [initialTopic] = useState(() => loadActiveTopic());
  const [activeTopic, setActiveTopic] = useState(initialTopic);
  const [topicImages, setTopicImages] = useState([]);
  const [messages, setMessages] = useState(() =>
    initialTopic ? loadChatHistory(initialTopic.topicId) : []
  );
  const [isSending, setIsSending] = useState(false);
  const [chatError, setChatError] = useState("");
  const [sessionNotice, setSessionNotice] = useState(null);

  const currentTopicIdRef = useRef(initialTopic?.topicId || null);
  const uploadSeqRef = useRef(0);

  useEffect(() => {
    currentTopicIdRef.current = activeTopic?.topicId || null;
    if (activeTopic) {
      saveActiveTopic(activeTopic);
      saveChatHistory(activeTopic.topicId, messages);
    }
  }, [activeTopic, messages]);

  useEffect(() => {
    if (!initialTopic?.topicId) {
      return;
    }

    const restoredTopicId = initialTopic.topicId;
    const expectedUploadSeq = uploadSeqRef.current;
    let cancelled = false;

    const validateRestoredTopic = async () => {
      try {
        const imagePayload = await fetchImages(restoredTopicId);
        if (
          cancelled ||
          uploadSeqRef.current !== expectedUploadSeq ||
          currentTopicIdRef.current !== restoredTopicId
        ) {
          return;
        }
        setTopicImages(imagePayload.images || []);
        setSessionNotice(null);
      } catch (err) {
        if (
          cancelled ||
          uploadSeqRef.current !== expectedUploadSeq ||
          currentTopicIdRef.current !== restoredTopicId
        ) {
          return;
        }
        if (err && err.status === 404) {
          clearActiveTopic();
          clearChatHistory(restoredTopicId);
          setActiveTopic(null);
          setTopicImages([]);
          setMessages([]);
          setChatError("");
          setSessionNotice({
            type: "info",
            text: `Previously uploaded topic "${restoredTopicId}" is no longer available on the server. Upload a PDF to start a new session.`,
          });
        } else {
          setSessionNotice({
            type: "warning",
            text: "Backend server is unreachable. Showing your locally saved session; reconnect the backend to send new questions.",
          });
        }
      }
    };

    validateRestoredTopic();
    return () => {
      cancelled = true;
    };
  }, [initialTopic]);

  const handleUploadSuccess = async (uploadResult) => {
    uploadSeqRef.current += 1;
    const thisUploadSeq = uploadSeqRef.current;

    clearChatHistory(uploadResult.topicId);
    saveActiveTopic(uploadResult);
    saveChatHistory(uploadResult.topicId, []);

    currentTopicIdRef.current = uploadResult.topicId;
    setActiveTopic(uploadResult);
    setMessages([]);
    setChatError("");
    setSessionNotice(null);

    try {
      const imagePayload = await fetchImages(uploadResult.topicId);
      if (
        uploadSeqRef.current === thisUploadSeq &&
        currentTopicIdRef.current === uploadResult.topicId
      ) {
        setTopicImages(imagePayload.images || []);
      }
    } catch {
      if (
        uploadSeqRef.current === thisUploadSeq &&
        currentTopicIdRef.current === uploadResult.topicId
      ) {
        setTopicImages([]);
      }
    }
  };

  const handleSendQuestion = async (question) => {
    if (!activeTopic) {
      return;
    }

    const userMsg = {
      id: `user-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
      role: "user",
      text: question,
    };

    setMessages((prev) => [...prev, userMsg]);
    setIsSending(true);
    setChatError("");

    try {
      const response = await sendChat(activeTopic.topicId, question);
      const assistantMsg = {
        id: `assistant-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
        role: "assistant",
        text: response.answer,
        refused: Boolean(response.refused),
        citedPages: response.citedPages || [],
        citations: response.citations || [],
        image: response.image || null,
      };
      setMessages((prev) => [...prev, assistantMsg]);
      setSessionNotice((prev) => (prev?.type === "warning" ? null : prev));
    } catch (err) {
      setChatError(err.message || "Failed to get response from AI Tutor.");
    } finally {
      setIsSending(false);
    }
  };

  const handleClearChat = () => {
    if (!activeTopic) {
      return;
    }
    clearChatHistory(activeTopic.topicId);
    setMessages([]);
    setChatError("");
  };

  return (
    <div className="app-backdrop">
      <div className="app-shell">
        <header className="app-header">
          <div className="brand-block">
            <div className="brand-logo" aria-hidden="true">
              <svg width="24" height="24" viewBox="0 0 24 24" fill="none">
                <path
                  d="M4 6.5A2.5 2.5 0 0 1 6.5 4H19v15H6.5A2.5 2.5 0 0 0 4 21.5v-15Z"
                  stroke="white"
                  strokeWidth="1.9"
                  strokeLinejoin="round"
                />
                <path d="M4 16.5h15" stroke="white" strokeWidth="1.9" />
                <path
                  d="m13 8.5.8 1.7 1.7.8-1.7.8-.8 1.7-.8-1.7-1.7-.8 1.7-.8.8-1.7Z"
                  fill="white"
                />
              </svg>
            </div>
            <div>
              <h1>AI Tutor Studio</h1>
              <p className="subtitle">
                Page-grounded PDF RAG with automatic textbook diagram retrieval
              </p>
            </div>
          </div>

          <div className="header-pills">
            {activeTopic ? (
              <>
                <span className="header-pill header-pill-topic">
                  Topic: <strong>{activeTopic.topicId}</strong>
                </span>
                <span className="header-pill header-pill-diagrams">
                  {topicImages.length} diagram{topicImages.length === 1 ? "" : "s"}
                </span>
              </>
            ) : (
              <span className="header-pill header-pill-muted">
                Local FAISS + Gemini 3.5 Flash Lite
              </span>
            )}
          </div>
        </header>

        {sessionNotice && (
          <div
            className={`alert ${
              sessionNotice.type === "warning" ? "alert-warning" : "alert-info"
            }`}
            role="status"
          >
            {sessionNotice.text}
          </div>
        )}

        <main className="workspace-grid">
          <aside className="study-sidebar">
            <PdfUploader
              onUploadSuccess={handleUploadSuccess}
              activeTopic={activeTopic}
            />

            {activeTopic && (
              <ExtractedDiagramsStrip
                images={topicImages}
                topicId={activeTopic.topicId}
              />
            )}
          </aside>

          <section className="chat-stage">
            <ChatWindow
              activeTopic={activeTopic}
              messages={messages}
              isLoading={isSending}
              error={chatError}
              onSendQuestion={handleSendQuestion}
              onClearChat={handleClearChat}
            />
          </section>
        </main>
      </div>
    </div>
  );
}
