import React, { useState, useRef, useEffect } from "react";
import "./Home.css";

function Home() {
  const [file, setFile] = useState(null);
  const [summary, setSummary] = useState("");
  const [pdfText, setPdfText] = useState("");
  const [question, setQuestion] = useState("");
  const [chatHistory, setChatHistory] = useState([]);
  const [loading, setLoading] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [progress, setProgress] = useState(0);
  const [activeTab, setActiveTab] = useState("chat");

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
      const response = await fetch("http://localhost:8000/upload-pdf", {
        method: "POST",
        body: formData,
      });

      setProgress(75);
      const responseText = await response.text();

      if (!response.ok) {
        throw new Error(responseText);
      }

      const data = JSON.parse(responseText);

      if (!data.summary || !data.text) {
        throw new Error("Invalid response received from server.");
      }

      setSummary(data.summary);
      setPdfText(data.text);
      setProgress(100);

      // System greeting message
      setChatHistory([
        {
          sender: "bot",
          text: "Document indexed successfully! Ask me anything about this PDF.",
          confidence: null,
          time: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
        }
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
    if (!question.trim() || !pdfText || loading) return;

    const currentQuery = question.trim();
    const userMsg = {
      sender: "user",
      text: currentQuery,
      time: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
    };

    setChatHistory((prev) => [...prev, userMsg]);
    setQuestion("");
    setLoading(true);

    try {
      const response = await fetch("http://localhost:8000/ask-question", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question: currentQuery,
          pdf_text: pdfText,
        }),
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Query execution failed.");
      }

      const botMsg = {
        sender: "bot",
        text: data.answer,
        confidence: data.confidence,
        time: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
      };

      setChatHistory((prev) => [...prev, botMsg]);
    } catch (error) {
      setChatHistory((prev) => [
        ...prev,
        {
          sender: "bot",
          text: "⚠️ Error fetching answer: " + error.message,
          confidence: null,
          time: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
        }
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
            <span className="badge">{pdfText ? "Indexed" : "Idle"}</span>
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
              <div className="upload-icon">📄</div>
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
              <span className="badge-subtle">BART-CNN</span>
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
              <h3>Neural QA Interface</h3>
              <p className="subtext">
                {file ? `Active File: ${file.name}` : "Upload a PDF to start Q&A"}
              </p>
            </div>
            {pdfText && (
              <div className="stats-pill">
                <span>Tokens Ready</span>
              </div>
            )}
          </div>

          <div className="chat-messages">
            {!pdfText && (
              <div className="empty-state">
                <div className="empty-icon">💡</div>
                <h4>No Document Loaded</h4>
                <p>Upload your research paper, manual, or notes on the left panel to begin semantic questioning.</p>
              </div>
            )}

            {chatHistory.map((msg, index) => (
              <div
                key={index}
                className={`message-row ${msg.sender === "user" ? "user-row" : "bot-row"}`}
              >
                <div className="avatar">
                  {msg.sender === "user" ? "👤" : "⚡"}
                </div>
                <div className="bubble">
                  <p className="bubble-text">{msg.text}</p>
                  <div className="bubble-meta">
                    <span>{msg.time}</span>
                    {msg.confidence !== null && msg.confidence !== undefined && (
                      <span className="confidence-pill">
                        Match Score: {msg.confidence.toFixed(1)}%
                      </span>
                    )}
                  </div>
                </div>
              </div>
            ))}

            {loading && (
              <div className="message-row bot-row">
                <div className="avatar">⚡</div>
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
              placeholder={pdfText ? "Ask specific questions from the PDF..." : "Please upload a PDF first..."}
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              disabled={!pdfText || loading}
            />
            <button
              type="submit"
              className="send-btn"
              disabled={!pdfText || loading || !question.trim()}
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