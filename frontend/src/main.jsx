import React, { useState } from "react";
import { createRoot } from "react-dom/client";
import { Bot, BrainCircuit, Database, FileSearch, FlaskConical, GraduationCap, Play, Workflow } from "lucide-react";
import "./styles.css";

const API_BASE = import.meta.env.VITE_API_BASE || "http://localhost:8000";

function Card({ icon: Icon, title, text }) {
  return <div className="card"><Icon size={24}/><h3>{title}</h3><p>{text}</p></div>;
}

function App() {
  const [query, setQuery] = useState("请基于知识库说明 MiMo Agent OS 的架构，并给出训练计划");
  const [answer, setAnswer] = useState("");
  const [busy, setBusy] = useState(false);
  async function runAgent() {
    setBusy(true); setAnswer("");
    try {
      const res = await fetch(`${API_BASE}/agent/run`, {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({query, session_id:"web", use_rag:true, use_tools:true})});
      const data = await res.json();
      setAnswer(data.answer || JSON.stringify(data, null, 2));
    } finally { setBusy(false); }
  }
  return <main>
    <section className="hero">
      <div className="eyebrow"><BrainCircuit size={18}/> LangGraph · RAG · LoRA · Continued Pretraining</div>
      <h1>MiMo Agent OS</h1>
      <p>覆盖 Agent 编排、知识库问答、工具调用、评测、微调和续训的复杂完整 Agent 平台原型。</p>
      <button onClick={runAgent} disabled={busy}><Play size={18}/>{busy ? "运行中..." : "运行 Agent"}</button>
    </section>
    <section className="grid">
      <Card icon={Workflow} title="LangGraph Agent" text="Planner → Retriever → Tools → Reflection → Answer 的图式编排。" />
      <Card icon={FileSearch} title="RAG Pipeline" text="文档摄取、切分、embedding、检索、重排和引用溯源。" />
      <Card icon={Database} title="Memory & Tools" text="会话记忆、SQL、计算器、代码仓库分析和人工审批钩子。" />
      <Card icon={GraduationCap} title="Fine-tuning" text="SFT、LoRA/QLoRA、偏好数据构造和训练评测闭环。" />
      <Card icon={FlaskConical} title="Continual Pretraining" text="领域语料续训、数据清洗、block packing 和遗忘监控。" />
      <Card icon={Bot} title="MiMo Ready" text="OpenAI-compatible 适配层，申请通过后可接入 MiMo API。" />
    </section>
    <section className="console"><textarea value={query} onChange={e=>setQuery(e.target.value)} /><pre>{answer || "Agent 输出会显示在这里。"}</pre></section>
  </main>;
}
createRoot(document.getElementById("root")).render(<App/>);
