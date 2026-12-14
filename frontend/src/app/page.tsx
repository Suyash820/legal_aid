"use client";

import { useState, useRef, useEffect } from "react";
import { motion, AnimatePresence } from "framer-motion";
import { Send, Bot, User, FileText, Sparkles, Scale, Download, Check, Loader2 } from "lucide-react";
import axios from "axios";

interface Message {
  id: string;
  role: "user" | "assistant";
  content: string;
}

export default function Home() {
  const [messages, setMessages] = useState<Message[]>([
    {
      id: "init",
      role: "assistant",
      content:
        "Hello! I am your AI Legal Assistant. I can draft comprehensive legal agreements, summarize complex judgments, and search Supreme Court precedents. How can I assist you today?",
    },
  ]);
  const [input, setInput] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  const [downloadingId, setDownloadingId] = useState<string | null>(null);
  const messagesEndRef = useRef<HTMLDivElement>(null);

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages, isLoading]);

  const sendMessage = async (messageText: string) => {
    if (!messageText.trim() || isLoading) return;

    const userMsg: Message = { id: Date.now().toString(), role: "user", content: messageText };
    setMessages((prev) => [...prev, userMsg]);
    setInput("");
    setIsLoading(true);

    try {
      const res = await axios.post("http://localhost:8000/api/chat", {
        message: userMsg.content,
        session_id: "demo_session",
      });

      const botMsg: Message = {
        id: (Date.now() + 1).toString(),
        role: "assistant",
        content: res.data.response,
      };

      setMessages((prev) => [...prev, botMsg]);
    } catch (error) {
      console.error("Chat Error:", error);
      const errorMsg: Message = {
        id: (Date.now() + 1).toString(),
        role: "assistant",
        content:
          "Sorry, I could not connect to the backend server. Please verify the FastAPI server is running on port 8000.",
      };
      setMessages((prev) => [...prev, errorMsg]);
    } finally {
      setIsLoading(false);
    }
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    sendMessage(input);
  };

  const handleDownloadPdf = async (text: string, msgId: string) => {
    try {
      setDownloadingId(msgId);
      // Clean up text if it starts with "Successfully generated ..."
      let docText = text;
      if (text.includes("Successfully generated")) {
        const parts = text.split(":\n\n");
        if (parts.length > 1) {
          docText = parts.slice(1).join(":\n\n");
        }
      }

      const response = await axios.post(
        "http://localhost:8000/api/document/export-pdf",
        {
          text: docText,
          title: "Legal Agreement / Notice",
        },
        { responseType: "blob" }
      );

      // Create download link
      const blob = new Blob([response.data], { type: "application/pdf" });
      const url = window.URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.setAttribute("download", `legal_document_${Date.now()}.pdf`);
      document.body.appendChild(link);
      link.click();
      link.remove();
      window.URL.revokeObjectURL(url);
    } catch (err) {
      console.error("PDF Download failed:", err);
      alert("Failed to export PDF. Please check server logs.");
    } finally {
      setDownloadingId(null);
    }
  };

  const formatContent = (text: string, msgId: string) => {
    const isDocument =
      text.includes("Successfully generated") ||
      text.includes("Rental Agreement") ||
      text.includes("RENTAL AGREEMENT") ||
      text.includes("Non-Disclosure Agreement") ||
      text.includes("NON-DISCLOSURE AGREEMENT") ||
      text.includes("Legal Notice") ||
      text.includes("LEGAL NOTICE") ||
      text.includes("Employment Agreement") ||
      text.includes("EMPLOYMENT AGREEMENT") ||
      text.includes("Affidavit") ||
      text.includes("AFFIDAVIT") ||
      text.includes("AGREEMENT");

    if (isDocument) {
      const isDownloading = downloadingId === msgId;
      return (
        <div className="mt-2 p-5 bg-slate-900/90 rounded-xl border border-slate-700/60 shadow-inner text-sm">
          <div className="flex items-center justify-between mb-4 border-b border-slate-700 pb-2">
            <div className="flex items-center gap-2 text-violet-400">
              <FileText size={16} />
              <span className="font-semibold tracking-wider uppercase text-xs">
                Generated Legal Document
              </span>
            </div>
            <button
              onClick={() => handleDownloadPdf(text, msgId)}
              disabled={isDownloading}
              className="flex items-center gap-1.5 px-3 py-1.5 bg-violet-600 hover:bg-violet-500 disabled:bg-slate-700 text-white rounded-lg text-xs font-medium transition-all shadow-md active:scale-95"
            >
              {isDownloading ? (
                <>
                  <Loader2 size={13} className="animate-spin" />
                  <span>Exporting...</span>
                </>
              ) : (
                <>
                  <Download size={13} />
                  <span>Download PDF</span>
                </>
              )}
            </button>
          </div>
          <pre className="whitespace-pre-wrap font-mono leading-relaxed text-slate-300 text-xs sm:text-sm">
            {text}
          </pre>
        </div>
      );
    }

    return <div className="whitespace-pre-wrap leading-relaxed">{text}</div>;
  };

  const promptSuggestions = [
    { label: "Draft Rental Agreement", prompt: "I want to draft a rental agreement between Ramesh Kumar (Lessor) at 12 MG Road, Bangalore and Anita Roy (Lessee) at 45 Brigade Road, Bangalore starting 01-12-2026 for 11 months." },
    { label: "Draft Mutual NDA", prompt: "Draft a mutual Non-Disclosure Agreement between Acme Technologies Pvt Ltd at Cyber Hub, Gurgaon and Nexus Innovators at Bandra West, Mumbai for evaluating technical collaboration." },
    { label: "Search SC Broker Precedents", prompt: "Can you search past Supreme Court cases regarding broker commission disputes and summarize the key findings?" },
    { label: "Draft Legal Notice", prompt: "Draft a legal notice from Vivek Sharma, Bangalore to Apex Builders, New Delhi demanding refund of 2,00,000 for non-delivery of flat within 15 days." },
  ];

  return (
    <main className="min-h-screen flex items-center justify-center p-3 sm:p-6 bg-slate-950 text-slate-100">
      <div className="w-full max-w-5xl h-[92vh] glass-panel rounded-3xl overflow-hidden flex flex-col shadow-2xl relative border border-white/10">
        
        {/* Header */}
        <header className="px-6 py-4 border-b border-white/10 flex items-center justify-between relative z-10 bg-slate-900/60 backdrop-blur-md">
          <div className="flex items-center gap-3">
            <div className="w-11 h-11 rounded-xl bg-gradient-to-br from-blue-500 to-violet-600 flex items-center justify-center shadow-lg shadow-violet-500/20">
              <Scale className="text-white" size={22} />
            </div>
            <div>
              <h1 className="text-lg font-bold bg-clip-text text-transparent bg-gradient-to-r from-white to-slate-300">
                Nexus Legal AI
              </h1>
              <p className="text-xs text-slate-400 flex items-center gap-1.5">
                <Sparkles size={11} className="text-violet-400" />
                <span>Groq 120B • LangGraph • ChromaDB Precedents</span>
              </p>
            </div>
          </div>
          <div className="flex items-center gap-2 text-xs font-medium px-3 py-1.5 rounded-full bg-emerald-500/10 text-emerald-400 border border-emerald-500/20">
            <div className="w-2 h-2 rounded-full bg-emerald-500 animate-pulse" />
            Active
          </div>
        </header>

        {/* Suggestion Pills */}
        <div className="px-6 py-2.5 bg-slate-900/40 border-b border-white/5 flex gap-2 overflow-x-auto no-scrollbar z-10">
          {promptSuggestions.map((item, idx) => (
            <button
              key={idx}
              onClick={() => sendMessage(item.prompt)}
              disabled={isLoading}
              className="text-xs shrink-0 px-3 py-1.5 rounded-full bg-slate-800/80 hover:bg-slate-700/80 border border-slate-700/60 text-slate-300 hover:text-white transition-all disabled:opacity-50"
            >
              {item.label}
            </button>
          ))}
        </div>

        {/* Chat Area */}
        <div className="flex-1 overflow-y-auto p-4 sm:p-6 space-y-6 relative z-10">
          <AnimatePresence>
            {messages.map((m) => (
              <motion.div
                key={m.id}
                initial={{ opacity: 0, y: 10, scale: 0.98 }}
                animate={{ opacity: 1, y: 0, scale: 1 }}
                transition={{ duration: 0.25 }}
                className={`flex gap-3 sm:gap-4 ${m.role === "user" ? "flex-row-reverse" : "flex-row"}`}
              >
                <div
                  className={`shrink-0 w-9 h-9 sm:w-10 sm:h-10 rounded-full flex items-center justify-center shadow-lg ${
                    m.role === "user"
                      ? "bg-slate-700/60 border border-slate-600"
                      : "bg-gradient-to-br from-blue-500 to-violet-600"
                  }`}
                >
                  {m.role === "user" ? (
                    <User size={16} className="text-slate-300" />
                  ) : (
                    <Bot size={18} className="text-white" />
                  )}
                </div>

                <div
                  className={`max-w-[88%] sm:max-w-[78%] px-4 sm:px-5 py-3.5 rounded-2xl ${
                    m.role === "user"
                      ? "bg-blue-600 text-white rounded-tr-sm"
                      : "bg-slate-800/80 border border-slate-700/50 text-slate-200 rounded-tl-sm shadow-xl"
                  }`}
                >
                  {m.role === "assistant" ? formatContent(m.content, m.id) : m.content}
                </div>
              </motion.div>
            ))}
          </AnimatePresence>

          {isLoading && (
            <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} className="flex gap-4">
              <div className="shrink-0 w-10 h-10 rounded-full bg-gradient-to-br from-blue-500 to-violet-600 flex items-center justify-center">
                <Bot size={18} className="text-white" />
              </div>
              <div className="bg-slate-800/80 border border-slate-700/50 px-5 py-3.5 rounded-2xl rounded-tl-sm flex items-center gap-3">
                <div className="flex gap-1.5">
                  <div className="w-2 h-2 rounded-full bg-blue-500 animate-bounce" style={{ animationDelay: "0ms" }} />
                  <div className="w-2 h-2 rounded-full bg-violet-500 animate-bounce" style={{ animationDelay: "150ms" }} />
                  <div className="w-2 h-2 rounded-full bg-blue-500 animate-bounce" style={{ animationDelay: "300ms" }} />
                </div>
                <span className="text-xs text-slate-400 font-medium">Assistant analyzing & drafting...</span>
              </div>
            </motion.div>
          )}
          <div ref={messagesEndRef} />
        </div>

        {/* Input Area */}
        <div className="p-4 sm:p-5 bg-slate-900/70 border-t border-white/10 relative z-10 backdrop-blur-md">
          <form onSubmit={handleSubmit} className="relative flex items-center">
            <input
              type="text"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              placeholder="Ask to draft a rental agreement, NDA, legal notice, or search precedents..."
              className="w-full bg-slate-800/70 border border-slate-700/70 rounded-2xl py-3.5 pl-5 pr-14 text-sm text-slate-200 placeholder:text-slate-500 focus:outline-none focus:ring-2 focus:ring-violet-500/50 transition-all shadow-inner"
              disabled={isLoading}
            />
            <button
              type="submit"
              disabled={isLoading || !input.trim()}
              className="absolute right-2.5 w-9 h-9 rounded-xl bg-violet-600 hover:bg-violet-500 disabled:bg-slate-700 disabled:cursor-not-allowed flex items-center justify-center text-white transition-colors shadow-md"
            >
              <Send size={16} />
            </button>
          </form>
          <div className="text-center mt-2.5 text-[10px] text-slate-500 uppercase tracking-widest font-semibold">
            Nexus Legal AI • Confidential & Encrypted
          </div>
        </div>

      </div>
    </main>
  );
}
