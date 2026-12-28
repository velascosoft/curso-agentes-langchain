/* global React, ReactDOM, marked, DOMPurify */
const { useState, useEffect, useRef, useMemo, useCallback } = React;

const SUGGESTIONS = [
  { icon: "🗺️", text: "Armá un itinerario de 3 días en La Rioja" },
  { icon: "🍷", text: "¿Qué hacer en Chilecito?" },
  { icon: "🌄", text: "Planes románticos en Villa Unión" },
  { icon: "🎒", text: "Clima y qué llevar este fin de semana" },
];

/* ---------- Helpers ---------- */

function uid() {
  if (window.crypto && typeof window.crypto.randomUUID === "function") {
    return window.crypto.randomUUID();
  }
  return `${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

function toText(value) {
  if (value === null || value === undefined) return "";
  if (typeof value === "string") return value;
  if (Array.isArray(value)) {
    return value
      .map((part) => {
        if (typeof part === "string") return part;
        if (part && typeof part.text === "string") return part.text;
        return JSON.stringify(part);
      })
      .join("");
  }
  try {
    return JSON.stringify(value, null, 2);
  } catch {
    return String(value);
  }
}

function prettyJSON(value) {
  if (value === null || value === undefined) return "";
  if (typeof value === "string") return value;
  try {
    return JSON.stringify(value, null, 2);
  } catch {
    return String(value);
  }
}

/* ---------- SSE sobre fetch (POST) ---------- */

function parseSSEFrame(raw) {
  let event = "message";
  const dataLines = [];

  for (const line of raw.split("\n")) {
    if (!line || line.startsWith(":")) continue;

    const separator = line.indexOf(":");
    const field = separator === -1 ? line : line.slice(0, separator);
    let value = separator === -1 ? "" : line.slice(separator + 1);
    if (value.startsWith(" ")) value = value.slice(1);

    if (field === "event") event = value;
    else if (field === "data") dataLines.push(value);
  }

  if (dataLines.length === 0) return null;

  const rawData = dataLines.join("\n");
  let data = rawData;
  try {
    data = JSON.parse(rawData);
  } catch {
    // El data no era JSON: se deja como texto plano.
  }

  return { event, data };
}

async function* readSSE(response) {
  if (!response.body) {
    throw new Error("El navegador no soporta respuestas en streaming.");
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, "\n");

      let separatorIndex;
      while ((separatorIndex = buffer.indexOf("\n\n")) !== -1) {
        const rawFrame = buffer.slice(0, separatorIndex);
        buffer = buffer.slice(separatorIndex + 2);
        const frame = parseSSEFrame(rawFrame);
        if (frame) yield frame;
      }
    }

    buffer += decoder.decode();
    const tail = parseSSEFrame(buffer.trim());
    if (tail) yield tail;
  } finally {
    if (typeof reader.releaseLock === "function") reader.releaseLock();
  }
}

/* ---------- Icons ---------- */

function Icon({ size = 20, children, ...rest }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      {...rest}
    >
      {children}
    </svg>
  );
}

function LogoMark({ size = 22 }) {
  return (
    <svg width={size} height={size} viewBox="0 0 48 48" fill="none" aria-hidden="true">
      <circle cx="33" cy="15" r="6" fill="currentColor" opacity="0.55" />
      <path d="M6 38 19 17l8 13 5-7 10 15Z" fill="currentColor" />
    </svg>
  );
}

const PlusIcon = () => (
  <Icon size={16}>
    <path d="M12 5v14M5 12h14" />
  </Icon>
);

const SendIcon = () => (
  <Icon size={18}>
    <path d="M22 2 11 13" />
    <path d="M22 2 15 22l-4-9-9-4Z" />
  </Icon>
);

const StopIcon = () => (
  <Icon size={18}>
    <rect x="7" y="7" width="10" height="10" rx="2" fill="currentColor" stroke="none" />
  </Icon>
);

const ToolIcon = () => (
  <Icon size={13}>
    <path d="M14.7 6.3a4 4 0 0 0-5.4 5.4L3 18l3 3 6.3-6.3a4 4 0 0 0 5.4-5.4l-2.5 2.5-2.2-.4-.4-2.2 2.1-2.9Z" />
  </Icon>
);

/* ---------- Componentes ---------- */

function Markdown({ text }) {
  const html = useMemo(() => {
    if (!text) return "";
    if (window.marked && window.DOMPurify) {
      const rendered = window.marked.parse(text, { breaks: true, gfm: true });
      return window.DOMPurify.sanitize(rendered);
    }
    return null;
  }, [text]);

  if (html === null) {
    return <div className="markdown plain">{text}</div>;
  }

  return <div className="markdown" dangerouslySetInnerHTML={{ __html: html }} />;
}

function TypingIndicator() {
  return (
    <div className="typing" role="status" aria-label="El agente está escribiendo">
      <span />
      <span />
      <span />
    </div>
  );
}

function ToolCard({ tool }) {
  const done = Boolean(tool.done);
  return (
    <details className={`tool-card ${done ? "done" : "pending"}`}>
      <summary>
        <span className="tool-dot" />
        <ToolIcon />
        <span className="tool-name">{tool.name || "herramienta"}</span>
        <span className="tool-status">{done ? "listo" : "ejecutando…"}</span>
      </summary>

      {tool.args !== null && tool.args !== undefined && (
        <div className="tool-section">
          <span className="tool-label">Argumentos</span>
          <pre>{prettyJSON(tool.args)}</pre>
        </div>
      )}

      {done && (
        <div className="tool-section">
          <span className="tool-label">Resultado</span>
          <pre>{prettyJSON(tool.result)}</pre>
        </div>
      )}
    </details>
  );
}

function Message({ message, isStreaming }) {
  const isUser = message.role === "user";

  if (isUser) {
    return (
      <div className="message-row user">
        <div className="bubble user-bubble">
          <div className="user-text">{message.content}</div>
        </div>
      </div>
    );
  }

  const hasTools = Array.isArray(message.tools) && message.tools.length > 0;
  const waiting = isStreaming && !message.content && !message.error;
  const isEmpty =
    !isStreaming &&
    !message.content &&
    !message.error &&
    !message.stopped &&
    !hasTools;

  return (
    <div className="message-row assistant">
      <div className="avatar" aria-hidden="true">
        <LogoMark size={18} />
      </div>

      <div className={`bubble assistant-bubble ${message.error ? "error-bubble" : ""}`}>
        {hasTools && (
          <div className="tools">
            {message.tools.map((tool) => (
              <ToolCard key={tool.key} tool={tool} />
            ))}
          </div>
        )}

        {message.content ? <Markdown text={message.content} /> : null}
        {waiting ? <TypingIndicator /> : null}

        {message.stopped && !message.content && (
          <span className="stopped-note">Generación detenida.</span>
        )}

        {message.error && (
          <div className="error-text">
            <strong>No se pudo completar la respuesta.</strong>
            <span>{message.error}</span>
          </div>
        )}

        {isEmpty && <span className="empty-response">Sin respuesta.</span>}
      </div>
    </div>
  );
}

function Welcome({ onPick, disabled }) {
  return (
    <div className="welcome">
      <div className="welcome-logo">
        <LogoMark size={36} />
      </div>
      <h2>¿Armamos tu viaje por La Rioja?</h2>
      <p>
        Contame destino, días, ritmo y presupuesto. Yo me encargo de armar un
        itinerario realista, con clima, traslados y planes bajo techo.
      </p>

      <div className="suggestions">
        {SUGGESTIONS.map((suggestion) => (
          <button
            key={suggestion.text}
            type="button"
            className="suggestion"
            disabled={disabled}
            onClick={() => onPick(suggestion.text)}
          >
            <span aria-hidden="true">{suggestion.icon}</span>
            {suggestion.text}
          </button>
        ))}
      </div>
    </div>
  );
}

/* ---------- App ---------- */

function App() {
  const [messages, setMessages] = useState([]);
  const [sessionId, setSessionId] = useState(null);
  const [input, setInput] = useState("");
  const [isStreaming, setIsStreaming] = useState(false);

  const abortRef = useRef(null);
  const chatRef = useRef(null);
  const textareaRef = useRef(null);

  useEffect(() => {
    const el = chatRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [messages, isStreaming]);

  const resizeTextarea = useCallback((el) => {
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 160)}px`;
  }, []);

  const stopStreaming = useCallback(() => {
    if (abortRef.current) {
      abortRef.current.abort();
    }
  }, []);

  const newChat = useCallback(() => {
    if (abortRef.current) {
      abortRef.current.abort();
      abortRef.current = null;
    }
    setIsStreaming(false);
    setSessionId(null);
    setMessages([]);
    setInput("");
    if (textareaRef.current) {
      textareaRef.current.style.height = "auto";
      textareaRef.current.focus();
    }
  }, []);

  const sendMessage = useCallback(
    async (rawText) => {
      const text = (rawText !== undefined ? rawText : input).trim();
      if (!text || isStreaming) return;

      const userMessage = { id: uid(), role: "user", content: text };
      const assistantId = uid();
      const assistantMessage = {
        id: assistantId,
        role: "assistant",
        content: "",
        tools: [],
      };

      setMessages((prev) => [...prev, userMessage, assistantMessage]);
      setInput("");
      if (textareaRef.current) textareaRef.current.style.height = "auto";
      setIsStreaming(true);

      const controller = new AbortController();
      abortRef.current = controller;

      const updateAssistant = (updater) => {
        setMessages((prev) =>
          prev.map((message) =>
            message.id === assistantId ? updater(message) : message
          )
        );
      };

      try {
        const response = await fetch("/chat/stream", {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            Accept: "text/event-stream",
          },
          body: JSON.stringify(
            sessionId ? { query: text, session_id: sessionId } : { query: text }
          ),
          signal: controller.signal,
        });

        if (!response.ok) {
          let detail = `Error ${response.status}`;
          try {
            const body = await response.json();
            if (typeof body.detail === "string") {
              detail = body.detail;
            } else if (Array.isArray(body.detail)) {
              detail = body.detail
                .map((item) => item.msg || JSON.stringify(item))
                .join(", ");
            } else if (typeof body.message === "string") {
              detail = body.message;
            }
          } catch {
            // La respuesta de error no era JSON.
          }
          throw new Error(detail);
        }

        for await (const { event, data } of readSSE(response)) {
          if (event === "session") {
            if (data && data.session_id) setSessionId(data.session_id);
          } else if (event === "token") {
            const chunk = toText(data && data.content);
            if (chunk) {
              updateAssistant((message) => ({
                ...message,
                content: message.content + chunk,
              }));
            }
          } else if (event === "tool_call") {
            updateAssistant((message) => {
              const tools = [...(message.tools || [])];
              let index = data.id
                ? tools.findIndex((tool) => tool.id === data.id)
                : -1;
              if (index === -1 && !data.id) {
                index = tools.findIndex(
                  (tool) => !tool.done && tool.name === data.name
                );
              }

              if (index >= 0) {
                tools[index] = {
                  ...tools[index],
                  id: data.id !== undefined ? data.id : tools[index].id,
                  name: data.name !== undefined ? data.name : tools[index].name,
                  args: data.args !== undefined ? data.args : tools[index].args,
                  step: data.step !== undefined ? data.step : tools[index].step,
                };
              } else {
                tools.push({
                  key: data.id || uid(),
                  id: data.id ?? null,
                  name: data.name ?? "herramienta",
                  args: data.args ?? null,
                  step: data.step ?? null,
                  result: null,
                  done: false,
                });
              }

              return { ...message, tools };
            });
          } else if (event === "tool_result") {
            updateAssistant((message) => {
              const tools = [...(message.tools || [])];
              let index = data.id
                ? tools.findIndex((tool) => tool.id === data.id)
                : -1;
              if (index === -1) {
                index = tools.findIndex(
                  (tool) => !tool.done && (!data.name || tool.name === data.name)
                );
              }

              if (index >= 0) {
                tools[index] = {
                  ...tools[index],
                  result: data.content !== undefined ? data.content : null,
                  done: true,
                };
              } else {
                tools.push({
                  key: data.id || uid(),
                  id: data.id ?? null,
                  name: data.name ?? "herramienta",
                  args: null,
                  step: data.step ?? null,
                  result: data.content !== undefined ? data.content : null,
                  done: true,
                });
              }

              return { ...message, tools };
            });
          } else if (event === "done") {
            if (data && data.session_id) setSessionId(data.session_id);
          } else if (event === "error") {
            updateAssistant((message) => ({
              ...message,
              error:
                (data && data.message) || "Error desconocido del agente.",
            }));
          }
        }
      } catch (error) {
        if (error && error.name === "AbortError") {
          updateAssistant((message) => ({ ...message, stopped: true }));
        } else {
          updateAssistant((message) => ({
            ...message,
            error: (error && error.message) || "Error de conexión.",
          }));
        }
      } finally {
        if (abortRef.current === controller) abortRef.current = null;
        setIsStreaming(false);
      }
    },
    [input, isStreaming, sessionId]
  );

  const handleSubmit = (event) => {
    event.preventDefault();
    sendMessage();
  };

  const handleInputChange = (event) => {
    setInput(event.target.value);
    resizeTextarea(event.target);
  };

  const handleKeyDown = (event) => {
    if (
      event.key === "Enter" &&
      !event.shiftKey &&
      !event.nativeEvent.isComposing
    ) {
      event.preventDefault();
      sendMessage();
    }
  };

  const shortSession = sessionId
    ? `${sessionId.slice(0, 8)}…`
    : "Se crea al enviar";

  return (
    <div className="app">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-logo">
            <LogoMark size={24} />
          </div>
          <div>
            <h1>LR Tourist Agent</h1>
            <p>La Rioja · Argentina</p>
          </div>
        </div>

        <button type="button" className="new-chat" onClick={newChat}>
          <PlusIcon />
          Nueva conversación
        </button>

        <div className="sidebar-card">
          <span className="sidebar-label">Sesión actual</span>
          <code title={sessionId || ""}>{shortSession}</code>
        </div>

        <div className="sidebar-spacer" />

        <div className="sidebar-footer">
          <span className="stack-badge">React · CDN</span>
          <p>LangChain + OpenRouter · FastAPI</p>
        </div>
      </aside>

      <main className="main">
        <header className="topbar">
          <div className="topbar-title">
            <span className="dot" />
            Chat de viajes
          </div>

          <div className="status-pill">
            <span className="live-dot" />
            {isStreaming ? "El agente está respondiendo…" : "Agente en línea"}
          </div>

          <button
            type="button"
            className="new-chat-mobile"
            onClick={newChat}
            aria-label="Nueva conversación"
          >
            <PlusIcon />
          </button>
        </header>

        <section className="chat" ref={chatRef}>
          {messages.length === 0 ? (
            <Welcome onPick={sendMessage} disabled={isStreaming} />
          ) : (
            <div className="messages">
              {messages.map((message) => (
                <Message
                  key={message.id}
                  message={message}
                  isStreaming={isStreaming}
                />
              ))}
            </div>
          )}
        </section>

        <div className="composer-wrap">
          <form className="composer" onSubmit={handleSubmit}>
            <textarea
              ref={textareaRef}
              rows={1}
              value={input}
              onChange={handleInputChange}
              onKeyDown={handleKeyDown}
              placeholder="Escribí tu consulta sobre La Rioja…"
              aria-label="Mensaje"
            />

            {isStreaming ? (
              <button
                type="button"
                className="send-btn stop"
                onClick={stopStreaming}
                aria-label="Detener respuesta"
                title="Detener respuesta"
              >
                <StopIcon />
              </button>
            ) : (
              <button
                type="submit"
                className="send-btn"
                disabled={!input.trim()}
                aria-label="Enviar mensaje"
                title="Enviar mensaje"
              >
                <SendIcon />
              </button>
            )}
          </form>
          <p className="hint">Enter para enviar · Shift + Enter para nueva línea</p>
        </div>
      </main>
    </div>
  );
}

ReactDOM.createRoot(document.getElementById("root")).render(<App />);
