import React, { useState, useRef, useEffect } from "react";
import "./Home.css";

const API_BASE_URL = process.env.REACT_APP_API_BASE_URL || "http://localhost:8000";

function Home() {
  const [file, setFile] = useState(null);
  const [docId, setDocId] = useState("");
  const [summary, setSummary] = useState("");
  const [question, setQuestion] = useState("");
  const [chatHistory, setChatHistory] = useState([]);
  const [loading, setLoading] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [progress, setProgress] = useState(0);

  const chatEndRef = useRef(null);

  const scrollToBottom = () => {
    chatEndRef.current?.scrollIntoView({ behavior: "smooth" });
  };

  useEffect(() => {
    scrollToBottom();
  }, [chatHistory, loading]);

  const handleFileChange = (e) => {
    if (e.target.files && e.target.files[0]) {
      setFile(e.target.files[0]);
    }
  };

  const handleUpload = async () => {
    if (!file) {
      alert("Please select a PDF file first.");
      return;
    }

    setUploading(true);
    setProgress(30);

    const formData = new FormData();
    formData.append("file", file);

    try {
      const response = await fetch(`${API_BASE_URL}/upload-pdf`, {
        method: "POST",
        body: formData,
      });

      setProgress(75);
      const responseText = await response.text();

      if (!response.ok) {
        throw new Error(responseText);
      }

      const data = JSON.parse(responseText);

      if (!data.summary || !data.doc_id) {
        throw new Error("Invalid response received from server.");
      }

      setSummary(data.summary);
      setDocId(data.doc_id);
      setProgress(100);

      setChatHistory([
        {
          sender: "bot",
          text: `Document indexed (${data.total_chunks} chunks). Ask me anything about this PDF!`,
          confidence: null,
          route: null,
          rewriteAttempts: 0,
          time: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
        },
      ]);
    } catch (error) {
      console.error(error);
      alert("Upload Failed: " + error.message);
    } finally {
      setUploading(false);
    }
  };

  const handleQuestion = async (e) => {
    e.preventDefault();
    if (!question.trim() || !docId || loading) return;

    const currentQuery = question.trim();
    const userMsg = {
      sender: "user",
      text: currentQuery,
      time: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
    };

    setChatHistory((prev) => [...prev, userMsg]);
    setQuestion("");
    setLoading(true);

    try {
      const response = await fetch(`${API_BASE_URL}/ask-question`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          doc_id: docId,
          question: currentQuery,
        }),
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Query execution failed.");
      }

      const botMsg = {
        sender: "bot",
        text: data.answer,
        confidence: typeof data.confidence === "number" ? data.confidence : null,
        route: data.route || null,
        rewriteAttempts: data.rewrite_attempts || 0,
        time: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
      };

      setChatHistory((prev) => [...prev, botMsg]);
    } catch (error) {
      setChatHistory((prev) => [
        ...prev,
        {
          sender: "bot",
          text: "Error fetching answer: " + error.message,
          confidence: null,
          route: null,
          rewriteAttempts: 0,
          time: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
        },
      ]);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="modern-layout">
      {/* LEFT PANEL: Upload & Document Overview */}
      <div className="sidebar-panel">
        <div className="card upload-card">
          <div className="card-header">
            <h3>Document Ingestion</h3>
            <span className="badge">{docId ? "Indexed" : "Idle"}</span>
          </div>

          <div className="file-dropzone">
            <input
              type="file"
              id="file-input"
              accept=".pdf"
              onChange={handleFileChange}
              disabled={uploading}
            />
            <label htmlFor="file-input" className="dropzone-label">
              <div className="upload-icon">PDF</div>
              <p className="file-name">
                {file ? file.name : "Click to select or drop a PDF"}
              </p>
              <span className="file-tip">Supports PDF files up to 25MB</span>
            </label>
          </div>

          <button
            className="primary-btn"
            onClick={handleUpload}
            disabled={uploading || !file}
          >
            {uploading ? (
              <span className="loader-text">
                <span className="spinner"></span> Processing Pipeline...
              </span>
            ) : (
              "Extract & Index PDF"
            )}
          </button>

          {uploading && (
            <div className="progress-track">
              <div
                className="progress-fill"
                style={{ width: `${progress}%` }}
              ></div>
            </div>
          )}
        </div>

        {summary && (
          <div className="card summary-card">
            <div className="card-header">
              <h3>Executive Summary</h3>
              <span className="badge-subtle">Llama 3.3 70B · Groq</span>
            </div>
            <div className="summary-content">
              <p>{summary}</p>
            </div>
          </div>
        )}
      </div>

      {/* RIGHT PANEL: Interactive Chat Stream */}
      <div className="main-panel">
        <div className="card chat-card">
          <div className="chat-header">
            <div>
              <h3>Agentic Hybrid-RAG Q&amp;A</h3>
              <p className="subtext">
                {file ? `Active File: ${file.name}` : "Upload a PDF to start Q&A"}
              </p>
            </div>
            {docId && (
              <div className="stats-pill">
                <span>LangGraph Ready</span>
              </div>
            )}
          </div>

          <div className="chat-messages">
            {!docId && (
              <div className="empty-state">
                <div className="empty-icon">Q&amp;A</div>
                <h4>No Document Loaded</h4>
                <p>Upload your research paper, manual, or notes on the left panel to begin grounded questioning.</p>
              </div>
            )}

            {chatHistory.map((msg, index) => (
              <div
                key={index}
                className={`message-row ${msg.sender === "user" ? "user-row" : "bot-row"}`}
              >
                <div className="avatar">
                  {msg.sender === "user" ? "U" : "AI"}
                </div>
                <div className="bubble">
                  <p className="bubble-text">{msg.text}</p>
                  <div className="bubble-meta">
                    <span>{msg.time}</span>
                    {msg.confidence !== null && msg.confidence !== undefined && (
                      <span className="confidence-pill">
                        RRF Match: {msg.confidence.toFixed(1)}%
                      </span>
                    )}
                    {msg.route && (
                      <span className="confidence-pill">
                        Route: {msg.route}
                        {msg.rewriteAttempts > 0 ? ` · Rewrites: ${msg.rewriteAttempts}` : ""}
                      </span>
                    )}
                  </div>
                </div>
              </div>
            ))}

            {loading && (
              <div className="message-row bot-row">
                <div className="avatar">AI</div>
                <div className="bubble typing-bubble">
                  <div className="typing-dots">
                    <span></span>
                    <span></span>
                    <span></span>
                  </div>
                </div>
              </div>
            )}
            <div ref={chatEndRef} />
          </div>

          <form className="chat-input-form" onSubmit={handleQuestion}>
            <input
              type="text"
              placeholder={docId ? "Ask specific questions from the PDF..." : "Please upload a PDF first..."}
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              disabled={!docId || loading}
            />
            <button
              type="submit"
              className="send-btn"
              disabled={!docId || loading || !question.trim()}
            >
              Ask
            </button>
          </form>
        </div>
      </div>
    </div>
  );
}

export default Home;
