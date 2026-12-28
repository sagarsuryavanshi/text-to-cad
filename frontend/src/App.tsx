import React, { Suspense, useRef, useState } from "react";
import Editor from "@monaco-editor/react";
import { Canvas } from "@react-three/fiber";
import { Center, Grid, OrbitControls, Stage, useGLTF } from "@react-three/drei";
import {
  Activity,
  BookmarkCheck,
  Box,
  CheckCircle2,
  Code2,
  Download,
  Play,
  Sparkles,
  Square,
  XCircle,
} from "lucide-react";

interface TraceEvent {
  step: string;
  agent: string;
  status: string;
  duration_sec: number;
  summary: string;
  details: string;
}

interface GenerateResult {
  success: boolean;
  final_status: string;
  code: string;
  route: string;
  glb_url: string;
  step_url: string;
  volume: number;
  bbox: number[];
  solids: number;
  faces: number;
  edges: number;
  error: string;
}

const MODEL_CHOICES = [
  "ollama/qwen2.5-coder:7b",
  "gemini-4-hydrogen",
  "gemini-4-neon",
  "gemini-4-carbon",
  "gemini-3.8-flash",
];

function ModelMesh({ url }: { url: string }) {
  const { scene } = useGLTF(url);
  return (
    <Center>
      <primitive object={scene} />
    </Center>
  );
}

export function App() {
  const [prompt, setPrompt] = useState(
    "Create a flanged pipe collar with a 100mm diameter base flange (10mm thick), a 45mm OD central hub (35mm tall), a 32mm through-bore, and 6x 8mm bolt holes on a 75mm bolt circle."
  );
  const [plannerModel, setPlannerModel] = useState(MODEL_CHOICES[0]);
  const [coderModel, setCoderModel] = useState(MODEL_CHOICES[0]);
  const [criticModel, setCriticModel] = useState(MODEL_CHOICES[0]);
  const [forceFullPipeline, setForceFullPipeline] = useState(false);
  const [autoFallbackLocal, setAutoFallbackLocal] = useState(true);
  const [apiKey, setApiKey] = useState("");

  const [running, setRunning] = useState(false);
  const [validating, setValidating] = useState(false);
  const [approving, setApproving] = useState(false);

  const [traceEvents, setTraceEvents] = useState<TraceEvent[]>([]);
  const [code, setCode] = useState("");
  const [statusText, setStatusText] = useState("Ready.");
  const [verifiedPrompt, setVerifiedPrompt] = useState("");

  const [glbUrl, setGlbUrl] = useState("");
  const [stepUrl, setStepUrl] = useState("");
  const [volume, setVolume] = useState(0);
  const [bbox, setBbox] = useState<number[]>([]);
  const [solids, setSolids] = useState(0);
  const [faces, setFaces] = useState(0);
  const [edges, setEdges] = useState(0);

  const abortRef = useRef<AbortController | null>(null);

  const handleGenerate = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!prompt.trim() || running) return;

    abortRef.current = new AbortController();
    setRunning(true);
    setTraceEvents([]);
    setStatusText("Streaming multi-agent CAD pipeline...");
    setGlbUrl("");
    setStepUrl("");
    setVerifiedPrompt("");

    try {
      const response = await fetch("/api/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          prompt: prompt.trim(),
          planner_model: plannerModel,
          coder_model: coderModel,
          critic_model: criticModel,
          force_full_pipeline: forceFullPipeline,
          auto_fallback_local: autoFallbackLocal,
          api_key: apiKey,
        }),
        signal: abortRef.current.signal,
      });

      if (!response.ok || !response.body) {
        throw new Error(`HTTP ${response.status}: Failed to start generation stream.`);
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const chunks = buffer.split("\n\n");
        buffer = chunks.pop() ?? "";

        for (const chunk of chunks) {
          let eventType = "message";
          let dataStr = "";
          for (const line of chunk.split("\n")) {
            if (line.startsWith("event:")) eventType = line.slice(6).trim();
            else if (line.startsWith("data:")) dataStr += line.slice(5).trim();
          }
          if (!dataStr) continue;
          const parsed = JSON.parse(dataStr);

          if (eventType === "trace") {
            setTraceEvents((prev) => [...prev, parsed as TraceEvent]);
          } else if (eventType === "result") {
            const res = parsed as GenerateResult;
            setCode(res.code);
            setStatusText(res.final_status || (res.success ? "Validated." : res.error));
            if (res.success) {
              setGlbUrl(res.glb_url);
              setStepUrl(res.step_url);
              setVolume(res.volume);
              setBbox(res.bbox);
              setSolids(res.solids);
              setFaces(res.faces);
              setEdges(res.edges);
              setVerifiedPrompt(prompt.trim());
            }
          } else if (eventType === "error") {
            setStatusText(`Error: ${parsed.message ?? "Unknown pipeline error"}`);
          }
        }
      }
    } catch (err: unknown) {
      if (err instanceof Error && err.name === "AbortError") {
        setStatusText("Generation cancelled.");
      } else {
        setStatusText(`Request failed: ${err instanceof Error ? err.message : String(err)}`);
      }
    } finally {
      setRunning(false);
    }
  };

  const handleValidate = async () => {
    if (!code.trim() || validating) return;
    setValidating(true);
    setStatusText("Running OpenCASCADE B-Rep validation...");
    try {
      const res = await fetch("/api/validate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ code }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail ?? `HTTP ${res.status}`);
      if (data.success) {
        setGlbUrl(data.glb_url);
        setStepUrl(data.step_url);
        setVolume(data.volume);
        setBbox(data.bbox);
        setSolids(data.solids);
        setFaces(data.faces);
        setEdges(data.edges);
        setStatusText("Direct OCP validation passed.");
      } else {
        setStatusText(`Validation failed: ${data.error}`);
      }
    } catch (err: unknown) {
      setStatusText(`Validation error: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setValidating(false);
    }
  };

  const handleApproveRag = async () => {
    if (!verifiedPrompt || !code.trim() || approving) return;
    setApproving(true);
    try {
      const res = await fetch("/api/rag/approve", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt: verifiedPrompt, code, volume_mm3: volume }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail ?? `HTTP ${res.status}`);
      setStatusText(data.message);
    } catch (err: unknown) {
      setStatusText(`RAG save error: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setApproving(false);
    }
  };

  return (
    <div className="app-shell">
      <header className="topbar">
        <div>
          <h1>Text-to-CAD Studio</h1>
          <p className="subtitle">
            React + Three.js ── FastAPI SSE ── gRPC CAD Core (OpenCASCADE + LangGraph + ChromaDB)
          </p>
        </div>
        <button
          className="btn btn-secondary"
          onClick={handleApproveRag}
          disabled={!verifiedPrompt || !code.trim() || approving}
        >
          <BookmarkCheck size={16} />
          <span>{approving ? "Saving..." : "Approve & Save to RAG"}</span>
        </button>
      </header>

      <form className="prompt-bar" onSubmit={handleGenerate}>
        <textarea
          value={prompt}
          onChange={(e) => setPrompt(e.target.value)}
          placeholder="Describe a parametric CAD part..."
          rows={2}
        />
        <div className="prompt-controls">
          <label>
            Planner
            <select value={plannerModel} onChange={(e) => setPlannerModel(e.target.value)}>
              {MODEL_CHOICES.map((m) => (
                <option key={m} value={m}>
                  {m}
                </option>
              ))}
            </select>
          </label>
          <label>
            Coder
            <select value={coderModel} onChange={(e) => setCoderModel(e.target.value)}>
              {MODEL_CHOICES.map((m) => (
                <option key={m} value={m}>
                  {m}
                </option>
              ))}
            </select>
          </label>
          <label>
            Critic
            <select value={criticModel} onChange={(e) => setCriticModel(e.target.value)}>
              {MODEL_CHOICES.map((m) => (
                <option key={m} value={m}>
                  {m}
                </option>
              ))}
            </select>
          </label>
          <label>
            Gemini API Key
            <input
              type="password"
              value={apiKey}
              onChange={(e) => setApiKey(e.target.value)}
              placeholder="Optional (.env fallback)"
            />
          </label>
          <label className="checkbox-label">
            <input
              type="checkbox"
              checked={forceFullPipeline}
              onChange={(e) => setForceFullPipeline(e.target.checked)}
            />
            <span>Force Full Pipeline</span>
          </label>
          <label className="checkbox-label">
            <input
              type="checkbox"
              checked={autoFallbackLocal}
              onChange={(e) => setAutoFallbackLocal(e.target.checked)}
            />
            <span>Auto Fallback Local</span>
          </label>
          {running ? (
            <button type="button" className="btn btn-danger" onClick={() => abortRef.current?.abort()}>
              <Square size={15} />
              <span>Stop</span>
            </button>
          ) : (
            <button type="submit" className="btn btn-primary" disabled={!prompt.trim()}>
              <Sparkles size={15} />
              <span>Generate CAD</span>
            </button>
          )}
        </div>
      </form>

      <div className="status-strip">{statusText}</div>

      <main className="workspace-grid">
        <div className="panel viewport-panel">
          <div className="panel-header">
            <div className="panel-title">
              <Box size={16} />
              <span>3D B-Rep Viewport (.glb)</span>
            </div>
            {stepUrl && (
              <a className="btn btn-secondary btn-sm" href={stepUrl} download="model.step">
                <Download size={14} />
                <span>Download STEP</span>
              </a>
            )}
          </div>
          <div className="viewport-canvas-wrap">
            {glbUrl ? (
              <Canvas shadows camera={{ position: [120, 90, 120], fov: 42 }}>
                <color attach="background" args={["#0b1120"]} />
                <Suspense fallback={null}>
                  <Stage environment="city" intensity={0.7} adjustCamera>
                    <ModelMesh key={glbUrl} url={glbUrl} />
                  </Stage>
                  <Grid
                    infiniteGrid
                    cellSize={10}
                    sectionSize={50}
                    fadeDistance={400}
                    cellColor="#1e293b"
                    sectionColor="#334155"
                  />
                </Suspense>
                <OrbitControls makeDefault />
              </Canvas>
            ) : (
              <div className="viewport-empty">
                <Box size={40} strokeWidth={1.25} />
                <p>Describe a parametric part above to generate &amp; inspect the 3D solid.</p>
              </div>
            )}
            {glbUrl && (
              <div className="viewport-hud">
                <span>Volume: {volume.toFixed(2)} mm³</span>
                {bbox.length === 3 && (
                  <span>
                    BBox: {bbox[0]} × {bbox[1]} × {bbox[2]} mm
                  </span>
                )}
                <span>
                  Topology: {solids}S / {faces}F / {edges}E
                </span>
              </div>
            )}
          </div>
        </div>

        <div className="panel code-panel">
          <div className="panel-header">
            <div className="panel-title">
              <Code2 size={16} />
              <span>build123d Script</span>
            </div>
            <button
              className="btn btn-secondary btn-sm"
              onClick={handleValidate}
              disabled={validating || !code.trim()}
            >
              <Play size={14} />
              <span>{validating ? "Validating..." : "Validate OCP"}</span>
            </button>
          </div>
          <div className="editor-wrap">
            <Editor
              height="100%"
              defaultLanguage="python"
              theme="vs-dark"
              value={code}
              onChange={(val) => setCode(val ?? "")}
              options={{
                minimap: { enabled: false },
                fontSize: 13,
                lineNumbers: "on",
                scrollBeyondLastLine: false,
                automaticLayout: true,
              }}
            />
          </div>
        </div>

        <div className="panel trace-panel">
          <div className="panel-header">
            <div className="panel-title">
              <Activity size={16} />
              <span>LangGraph Agent Trace (gRPC → SSE)</span>
            </div>
            {running && <span className="badge badge-running">Streaming</span>}
          </div>
          <div className="trace-list">
            {traceEvents.length === 0 ? (
              <div className="trace-empty">
                No agent events yet. Submit a prompt to watch live node execution.
              </div>
            ) : (
              traceEvents.map((ev, idx) => {
                const ok = /pass|ok|done|fast|full/i.test(ev.status);
                return (
                  <div key={`${ev.step}-${idx}`} className="trace-item">
                    <div className="trace-item-head">
                      <span className="trace-agent">
                        {ok ? (
                          <CheckCircle2 size={14} className="icon-ok" />
                        ) : (
                          <XCircle size={14} className="icon-warn" />
                        )}
                        <strong>{ev.agent}</strong>
                        <span className="trace-step">({ev.step})</span>
                      </span>
                      <span className="trace-meta">
                        <span className="badge">{ev.status}</span>
                        <span>{ev.duration_sec.toFixed(2)}s</span>
                      </span>
                    </div>
                    <p className="trace-summary">{ev.summary}</p>
                    {ev.details && <pre className="trace-details">{ev.details}</pre>}
                  </div>
                );
              })
            )}
          </div>
        </div>
      </main>
    </div>
  );
}

export default App;
