"use client";

import { ChangeEvent, FormEvent, useEffect, useMemo, useRef, useState } from "react";
import { Background, BaseEdge, Handle, Position, ReactFlow, getBezierPath, type EdgeProps, type EdgeTypes, type NodeProps, type NodeTypes } from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import { API_BASE_URL, api } from "../lib/api";
import { layoutPersonalTree, type LayoutTreeNode } from "../lib/tree-layout";

type TreeNode = LayoutTreeNode & { summary: string; depth: number; node_type: string };
type Conversation = { id: string; title: string; active_tokens: number; profile_summary: string };
type SyncStatus = { conversation_id: string; last_sequence: number; status: string; unsynced_count: number };
type TraceEvent = { event: string; payload: unknown };
type Turn = { role: "user" | "assistant"; text: string; sources?: string; pending?: string[]; traceId?: string };
type NoteData = { label: string; summary: string; kind: string; metric: string; root: boolean; focused: boolean; dimmed: boolean; state?: string; onInspect: () => void };
type TokenStats = { requests: number; input_tokens: number; output_tokens: number; total_tokens: number; cached_input_tokens: number; reasoning_tokens: number };
type UsageSummary = {
  openai_configured: boolean;
  tracking_started_at: string | null;
  last_recorded_at: string | null;
  api: { total: TokenStats; generation: { total: TokenStats; chat_response: TokenStats; tree_processing: TokenStats }; embeddings: TokenStats };
  stored: { tokenizer: string; durable_facts: { tokens: number; records: number }; sources: { tokens: number; records: number }; active_context: { tokens: number; records: number }; archived_context: { tokens: number; records: number } };
};

function NoteCard({ data }: NodeProps) {
  const note = data as NoteData;
  return <div className="note-wrap">
    <Handle id="in" type="target" position={Position.Top} className="note-handle" />
    <button type="button" onClick={note.onInspect} className={`note-card ${note.root ? "root" : ""} ${note.state || ""} ${note.focused ? "focused" : ""} ${note.dimmed ? "dimmed" : ""}`}>
      <span className="note-top"><i>{note.root ? "ACTIVE CONTEXT" : note.kind.replaceAll("_", " ")}</i><em>{note.metric}</em></span>
      <b>{note.label}</b><small>{note.summary}</small><span className="note-rule" />
      <span className="note-footer">{note.root ? "working memory" : "persistent note"}<i /></span>
    </button>
    <Handle id="out" type="source" position={Position.Bottom} className="note-handle" />
  </div>;
}
function DiagramEdge(props: EdgeProps) {
  const [path] = getBezierPath(props); const mode = (props.data as { mode?: string } | undefined)?.mode || "idle";
  return <g className={`diagram-edge ${mode}`}><BaseEdge path={path} className="diagram-edge-base" /><path d={path} className="diagram-edge-pulse" /></g>;
}
const nodeTypes: NodeTypes = { note: NoteCard };
const edgeTypes: EdgeTypes = { energy: DiagramEdge };
const tokenCount = (value?: number) => (value || 0).toLocaleString();

function UsageRow({ label, stats, storage = false }: { label: string; stats: TokenStats | { tokens: number; records: number }; storage?: boolean }) {
  if (storage) {
    const item = stats as { tokens: number; records: number };
    return <article className="usage-row"><span>{label}<small>{item.records.toLocaleString()} record{item.records === 1 ? "" : "s"}</small></span><b>{tokenCount(item.tokens)} <em>tokens</em></b></article>;
  }
  const item = stats as TokenStats;
  return <article className="usage-row"><span>{label}<small>{item.requests.toLocaleString()} API request{item.requests === 1 ? "" : "s"}</small></span><div><b>{tokenCount(item.total_tokens)} <em>total</em></b><small>{tokenCount(item.input_tokens)} in · {tokenCount(item.output_tokens)} out</small></div></article>;
}

export default function TreeMind() {
  const [nodes, setNodes] = useState<TreeNode[]>([]);
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [conversation, setConversation] = useState<Conversation>();
  const [selected, setSelected] = useState<any>();
  const [turns, setTurns] = useState<Turn[]>([]);
  const [routeIds, setRouteIds] = useState<string[]>([]);
  const [updatedIds, setUpdatedIds] = useState<string[]>([]);
  const [focusedId, setFocusedId] = useState<string>();
  const [message, setMessage] = useState("");
  const [sending, setSending] = useState(false);
  const [status, setStatus] = useState("Ready — context and durable notes will both be searched.");
  const [error, setError] = useState("");
  const [windowTokens, setWindowTokens] = useState(100000);
  const [profile, setProfile] = useState("");
  const [verbose, setVerbose] = useState(false);
  const [traceEvents, setTraceEvents] = useState<TraceEvent[]>([]);
  const [traceId, setTraceId] = useState("");
  const [recentTraces, setRecentTraces] = useState<any[]>([]);
  const [assistantOpen, setAssistantOpen] = useState(false);
  const [usageOpen, setUsageOpen] = useState(false);
  const [usage, setUsage] = useState<UsageSummary>();
  const [newChatPrompt, setNewChatPrompt] = useState<{ unsyncedCount: number }>();
  const uploadRef = useRef<HTMLInputElement>(null);

  const refreshTree = async () => setNodes(await api<TreeNode[]>("/personal-tree"));
  const refreshUsage = async () => setUsage(await api<UsageSummary>("/usage"));
  const inspect = async (id: string) => { try { setSelected(await api(`/personal-tree/nodes/${id}`)); } catch (item) { setError(String(item)); } };
  const chooseConversation = async (item: Conversation) => { setConversation(item); setTurns([]); const context = await api<any>(`/conversations/${item.id}/context`); setWindowTokens(context.window_tokens); setProfile(context.conversation.profile_summary); };
  const refreshConversations = async () => { const items = await api<Conversation[]>("/conversations"); if (!items.length) { const created = await api<Conversation>("/conversations", { method: "POST" }); setConversations([created]); await chooseConversation(created); return; } setConversations(items); if (!conversation) await chooseConversation(items[0]); };
  useEffect(() => { setVerbose(localStorage.getItem("treemind-verbose") === "true"); Promise.all([refreshTree(), refreshConversations(), refreshUsage()]).catch(item => setError(String(item))); }, []);

  const ancestors = (id: string) => { const result: string[] = []; let item = nodes.find(node => node.id === id); while (item) { result.push(item.id); item = item.parent_id ? nodes.find(node => node.id === item!.parent_id) : undefined; } return result; };
  const retrievalPath = useMemo(() => new Set(routeIds.flatMap(ancestors)), [nodes, routeIds]);
  const storagePath = useMemo(() => new Set(updatedIds.flatMap(ancestors)), [nodes, updatedIds]);
  const focusedSet = useMemo(() => focusedId ? new Set(ancestors(focusedId)) : new Set<string>(), [focusedId, nodes]);
  const flowNodes = useMemo(() => {
    const positions = layoutPersonalTree(nodes);
    return nodes.map(node => { const root = !node.parent_id; const state = storagePath.has(node.id) ? "stored" : retrievalPath.has(node.id) ? "retrieved" : "";
      return { id: node.id, type: "note", position: positions.get(node.id) || { x: 0, y: 25 }, data: { label: node.label, summary: root ? `${conversation?.active_tokens?.toLocaleString() || 0} / ${windowTokens.toLocaleString()} tokens in this session` : node.summary, kind: node.node_type, metric: root ? "LIVE" : `L${node.depth}`, root, state, focused: focusedId === node.id, dimmed: !!focusedId && !focusedSet.has(node.id) && node.parent_id !== focusedId, onInspect: () => { setFocusedId(node.id); inspect(node.id); } } };
    });
  }, [nodes, retrievalPath, storagePath, conversation, windowTokens, focusedId, focusedSet]);
  const flowEdges = useMemo(() => nodes.filter(node => node.parent_id).map(node => { const retrieved = retrievalPath.has(node.id) && retrievalPath.has(node.parent_id!); const stored = storagePath.has(node.id) && storagePath.has(node.parent_id!); return { id: `${node.parent_id}-${node.id}`, source: node.parent_id!, target: node.id, sourceHandle: "out", targetHandle: "in", type: "energy", data: { mode: stored ? "stored" : retrieved ? "retrieved" : "idle" } }; }), [nodes, retrievalPath, storagePath]);

  const toggleVerbose = () => setVerbose(value => { const next = !value; localStorage.setItem("treemind-verbose", String(next)); return next; });
  const openActivity = async () => { setVerbose(true); localStorage.setItem("treemind-verbose", "true"); setRecentTraces(await api<any[]>("/traces?limit=20")); };
  const openAssistant = () => { setUsageOpen(false); setAssistantOpen(true); };
  const openUsage = async () => { setAssistantOpen(false); setUsageOpen(true); try { await refreshUsage(); } catch (item) { setError(String(item)); } };
  const syncCurrent = async () => { if (!conversation || sending) return false; let completed = false; setSending(true); setUpdatedIds([]); setStatus("Synchronizing current chat with TreeMindDB…"); try { const response = await fetch(`${API_BASE_URL}/conversations/${conversation.id}/sync/stream`, { method: "POST", headers: { Accept: "text/event-stream" } }); const text = await response.text(); for (const block of text.split("\n\n")) { const type = block.match(/^event: (.+)$/m)?.[1], raw = block.match(/^data: (.+)$/m)?.[1]; if (type && raw) { await consumeEvent(type, JSON.parse(raw)); if (type === "memory_sync_complete") completed = true; } } } catch (item) { setError(String(item)); } finally { setSending(false); await refreshUsage().catch(() => undefined); } return completed; };
  const createNewConversation = async () => { const item = await api<Conversation>("/conversations", { method: "POST" }); setConversations(items => [item, ...items]); await chooseConversation(item); openAssistant(); };
  const newConversation = async () => { if (!conversation || sending) { if (!conversation) await createNewConversation(); return; } try { const syncStatus = await api<SyncStatus>(`/conversations/${conversation.id}/sync-status`); if (syncStatus.unsynced_count > 0) { setNewChatPrompt({ unsyncedCount: syncStatus.unsynced_count }); return; } await createNewConversation(); } catch (item) { setError(String(item)); } };
  const startNewWithoutSync = async () => { setNewChatPrompt(undefined); await createNewConversation(); };
  const syncAndStartNew = async () => { setNewChatPrompt(undefined); if (await syncCurrent()) await createNewConversation(); };
  const deleteConversation = async () => { if (!conversation || sending || !window.confirm("Permanently delete this chat, its active and archived history, and documents added to it? Personal-tree facts will be kept.")) return; const removedId = conversation.id; setSending(true); setError(""); setStatus("Permanently deleting this chat history…"); try { await api(`/conversations/${removedId}`, { method: "DELETE" }); const remaining = conversations.filter(item => item.id !== removedId); setTurns([]); setSelected(undefined); if (remaining.length) { setConversations(remaining); await chooseConversation(remaining[0]); } else { const created = await api<Conversation>("/conversations", { method: "POST" }); setConversations([created]); await chooseConversation(created); } setStatus("Chat history permanently deleted; personal-tree facts were kept."); } catch (item) { setError(String(item)); } finally { setSending(false); await refreshUsage().catch(() => undefined); } };
  const resolveUpdate = async (id: string, approved: boolean) => { await api(`/personal-tree/updates/${id}/${approved ? "confirm" : "reject"}`, { method: "POST" }); setStatus(approved ? "Fact replacement approved" : "Current fact retained"); await refreshTree(); await refreshUsage().catch(() => undefined); if (selected) await inspect(selected.node.id); };
  const openTrace = async (id: string) => { const data = await api<any>(`/traces/${id}`); setTraceId(id); setTraceEvents(data.events.map((item: any) => ({ event: item.event, payload: item.payload }))); };
  const consumeEvent = async (type: string, data: any) => {
    if (data.trace_id) { setTraceId(data.trace_id); setTraceEvents(items => [...items, { event: type, payload: data }]); }
    if (data.status) setStatus(data.status);
    if (type === "laya_route_selected") { setRouteIds(data.selected_node_ids || []); setStatus(data.fallback ? "Laya unavailable — visible semantic routing fallback" : "Laya selected note branches for retrieval"); }
    if (type === "storage_route_selected" && data.selected_node_id && data.selected_node_id !== "__create_new__") setUpdatedIds(items => [...new Set([...items, data.selected_node_id])]);
    if (type === "fact_stored" && data.node_id) setUpdatedIds(items => [...new Set([...items, data.node_id])]);
    if (type === "answer_ready") setTurns(items => [...items, { role: "assistant", text: data.answer, sources: data.tool === "store_current_context" ? (data.tree_updated ? "Tree update" : "No tree update") : `${data.used_context ? "Active context" : ""}${data.used_context && data.used_tree ? " + " : ""}${data.used_tree ? "Personal notes" : ""}`, traceId: data.trace_id }]);
    if (type === "branch_created") setStatus(`Created category: ${data.label}`);
    if (type === "fact_update_pending") setTurns(items => items.map((item, index) => index === items.length - 1 && item.role === "assistant" ? { ...item, pending: [...(item.pending || []), data.update_id] } : item));
    if (type === "memory_sync_complete") { setUpdatedIds(data.created_node_ids || []); await refreshTree(); }
    if (type === "tree_store_complete" && data.tree_updated) { setUpdatedIds(items => [...new Set([...items, ...(data.created_node_ids || []), ...(data.changed_node_ids || [])])]); await refreshTree(); }
    if (type === "profile_summarized") setProfile(data.profile_summary);
    if (type === "context_status") setConversation(item => item ? { ...item, active_tokens: data.active_tokens } : item);
  };
  const send = async (event: FormEvent) => { event.preventDefault(); if (!message.trim() || sending || !conversation) return; const user = message.trim(); setMessage(""); setSending(true); setError(""); setStatus("Saving message and searching context + notes…"); setTraceEvents([]); setTraceId(""); setRouteIds([]); setUpdatedIds([]); setTurns(items => [...items, { role: "user", text: user }]); try { const response = await fetch(`${API_BASE_URL}/context-assistant/stream`, { method: "POST", headers: { "Content-Type": "application/json", Accept: "text/event-stream" }, body: JSON.stringify({ message: user, conversation_id: conversation.id }) }); if (!response.ok || !response.body) throw new Error(await response.text()); const reader = response.body.getReader(), decoder = new TextDecoder(); let buffer = ""; while (true) { const { value, done } = await reader.read(); buffer += decoder.decode(value || new Uint8Array(), { stream: !done }); let at: number; while ((at = buffer.indexOf("\n\n")) >= 0) { const block = buffer.slice(0, at); buffer = buffer.slice(at + 2); const type = block.match(/^event: (.+)$/m)?.[1], raw = block.match(/^data: (.+)$/m)?.[1]; if (type && raw) await consumeEvent(type, JSON.parse(raw)); } if (done) break; } } catch (item) { setError(String(item)); } finally { setSending(false); await refreshUsage().catch(() => undefined); } };
  const uploadSource = async (event: ChangeEvent<HTMLInputElement>) => { const file = event.target.files?.[0]; if (!file) return; setSending(true); setError(""); setStatus(`Extracting and classifying ${file.name}…`); setUpdatedIds([]); try { const form = new FormData(); form.append("file", file); if (conversation) form.append("conversation_id", conversation.id); const response = await fetch(`${API_BASE_URL}/personal-tree/sources/upload`, { method: "POST", body: form }); if (!response.ok) throw new Error(await response.text()); const result = await response.json(); setUpdatedIds(result.created_nodes?.map((node: TreeNode) => node.id) || []); setStatus(`Stored ${result.added_item_ids?.length || 0} fact(s) from ${file.name}`); await refreshTree(); } catch (item) { setError(String(item)); } finally { setSending(false); await refreshUsage().catch(() => undefined); if (uploadRef.current) uploadRef.current.value = ""; } };

  return <main className="notes-shell">
    <aside className="side-rail"><button type="button" className="brand-mark" onClick={() => setFocusedId(undefined)}>TM</button><nav><button type="button" title="Overview" onClick={() => setFocusedId(undefined)}>⌂</button><button type="button" className="active" title="Notes">▦</button><button type="button" title="Assistant" onClick={openAssistant}>◌</button><button type="button" title="Usage" aria-label="Usage" onClick={openUsage}>◴</button><button type="button" title="Activity" onClick={openActivity}>⌁</button></nav><button type="button" className={verbose ? "rail-bottom active" : "rail-bottom"} title="Activity settings" onClick={toggleVerbose}>⚙</button></aside>
    <section className="notes-workspace">
      <header className="workspace-toolbar"><div className="workspace-title"><span>TreeMind / private memory</span><b>Notes workspace</b></div><div className="view-switch"><button type="button" onClick={() => setFocusedId(undefined)}>Notes</button><button type="button" className="active">Diagram</button><button type="button" onClick={openActivity}>Activity</button></div><div className="toolbar-actions"><button type="button" title="Activity" onClick={openActivity}>♢</button><button type="button" title="Assistant" onClick={openAssistant}>⌕</button><button type="button" className="add-note" onClick={() => uploadRef.current?.click()}>＋ Add note</button><input ref={uploadRef} className="hidden-input" type="file" accept=".txt,.md,.markdown,.csv,.json,.pdf" onChange={uploadSource} /></div></header>
      {error && <p className="workspace-error">{error}</p>}
      <div className="workspace-meta"><i className={sending ? "status-dot working" : "status-dot"} />{status}<em />{nodes.length} indexed notes<em />{profile || "Session context ready"}</div>
      {verbose && <section className="activity-panel"><button type="button" className="close" onClick={toggleVerbose}>×</button><span>OPERATIONS</span><h2>Activity trace {traceId && <small>· {traceId.slice(0, 8)}</small>}</h2><p>Retrieved paths, Laya choices, fallback reasons, and note-storage actions.</p>{traceEvents.map((item, index) => <details key={index} open={index === traceEvents.length - 1}><summary>{item.event}</summary><pre>{JSON.stringify(item.payload, null, 2)}</pre></details>)}{recentTraces.length > 0 && <div className="recent-traces"><h3>Recent operations</h3>{recentTraces.map(trace => <button type="button" key={trace.id} onClick={() => openTrace(trace.id)}>{trace.operation_type}<small>{trace.status} · {trace.id.slice(0, 8)}</small></button>)}</div>}</section>}
      <section className="diagram-stage"><div className="diagram-legend"><span><i className="retrieve" />Retrieved</span><span><i className="store" />Stored</span></div><button type="button" className="reset-focus" onClick={() => setFocusedId(undefined)}>Reset focus</button><ReactFlow nodes={flowNodes} edges={flowEdges} nodeTypes={nodeTypes} edgeTypes={edgeTypes} fitView minZoom={0.28} maxZoom={1.25} fitViewOptions={{ padding: 0.18 }}><Background color="#294048" gap={28} size={1} /></ReactFlow><aside className={selected ? "note-inspector open" : "note-inspector"}><button type="button" className="close" onClick={() => setSelected(undefined)}>×</button><span>NOTE DETAILS</span><h2>{selected?.node?.label || "Select a note"}</h2>{selected ? <><p>{selected.node.summary}</p><h3>Stored facts</h3>{selected.current_facts?.map((item: any) => <article className="fact" key={item.id}><b>{item.topic}</b><p>{item.content}</p></article>)}<h3>Branches</h3><p>{selected.children?.map((child: any) => child.label).join(" · ") || "No child branches"}</p></> : <p>Choose a card in the diagram to inspect its memory and branches.</p>}</aside></section>
    </section>
    <aside className={assistantOpen ? "assistant-drawer open" : "assistant-drawer"}><header><button type="button" className="close" onClick={() => setAssistantOpen(false)}>×</button><span>TreeMind assistant</span><h2>Ask your notes</h2></header><div className="assistant-controls"><select value={conversation?.id || ""} onChange={event => { const found = conversations.find(item => item.id === event.target.value); if (found) chooseConversation(found); }}>{conversations.map(item => <option key={item.id} value={item.id}>{item.title} · {item.active_tokens} tokens</option>)}</select><div><button type="button" disabled={sending} onClick={syncCurrent}>Sync notes</button><button type="button" disabled={sending} onClick={newConversation}>New chat</button><button type="button" disabled={sending} onClick={deleteConversation}>Delete chat</button></div></div><div className="assistant-status"><i className={sending ? "status-dot working" : "status-dot"} />{sending ? "Searching notes…" : "Context and notes are ready"}</div><div className="messages">{turns.length === 0 && <div className="empty-state"><b>Ask anything about your notes</b><p>TreeMind checks active conversation and durable memory together.</p></div>}{turns.map((turn, index) => <article className={`message ${turn.role}`} key={index}><small>{turn.role === "user" ? "You" : "TreeMind"}{turn.sources && ` · ${turn.sources}`}</small><p>{turn.text}</p>{turn.traceId && <button type="button" className="trace-link" onClick={() => { setAssistantOpen(false); openActivity(); openTrace(turn.traceId!); }}>Inspect activity</button>}{turn.pending?.map(id => <div className="pending" key={id}><b>Conflicting fact detected</b><button type="button" onClick={() => resolveUpdate(id, true)}>Replace</button><button type="button" onClick={() => resolveUpdate(id, false)}>Keep current</button></div>)}</article>)}{sending && <article className="message assistant"><small>TreeMind</small><p>Searching evidence and synchronizing your notes…</p></article>}</div><form className="chat-input" onSubmit={send}><textarea rows={3} value={message} onChange={event => setMessage(event.target.value)} placeholder="Ask about a note, share an update, or paste a memory…" /><button disabled={sending}>{sending ? "Working…" : "Send"}</button></form></aside><aside className={usageOpen ? "usage-drawer open" : "usage-drawer"}><header><button type="button" className="close" onClick={() => setUsageOpen(false)}>×</button><span>OpenAI accounting</span><h2>Token usage</h2><p>Persistent API totals and the current local memory footprint.</p></header>{usage ? <div className="usage-content"><section className="usage-total"><span>ALL-TIME OPENAI TOKENS</span><b>{tokenCount(usage.api.total.total_tokens)}</b><small>{tokenCount(usage.api.total.input_tokens)} input · {tokenCount(usage.api.total.output_tokens)} output</small></section><section><h3>OpenAI API</h3><UsageRow label="Chat responses" stats={usage.api.generation.chat_response} /><UsageRow label="Tree processing" stats={usage.api.generation.tree_processing} /><UsageRow label="Embeddings" stats={usage.api.embeddings} /></section><section><h3>Stored locally</h3><p className="usage-note">Current text volume counted with {usage.stored.tokenizer}; this is separate from billed API usage.</p><UsageRow label="Durable tree facts" stats={usage.stored.durable_facts} storage /><UsageRow label="Source documents" stats={usage.stored.sources} storage /><UsageRow label="Active conversation" stats={usage.stored.active_context} storage /><UsageRow label="Archived conversation" stats={usage.stored.archived_context} storage /></section><footer>{usage.openai_configured ? (usage.tracking_started_at ? `Tracking since ${new Date(usage.tracking_started_at).toLocaleString()}` : "No OpenAI requests recorded yet") : "OpenAI is not configured; local storage totals remain available."}</footer></div> : <div className="usage-loading">Loading token usage…</div>}</aside>{(assistantOpen || usageOpen) && <button type="button" className="drawer-scrim" aria-label="Close drawer" onClick={() => { setAssistantOpen(false); setUsageOpen(false); }} />}
    {newChatPrompt && <div className="sync-dialog-backdrop" role="presentation"><section className="sync-dialog" role="dialog" aria-modal="true" aria-labelledby="new-chat-title"><span>UNSYNCED CHAT</span><h2 id="new-chat-title">Store this chat before starting a new one?</h2><p>{newChatPrompt.unsyncedCount} unsynced message{newChatPrompt.unsyncedCount === 1 ? "" : "s"} remain in this chat. Syncing can add durable facts to your tree.</p><div><button type="button" onClick={() => setNewChatPrompt(undefined)}>Cancel</button><button type="button" onClick={startNewWithoutSync}>Start without syncing</button><button type="button" className="primary" onClick={syncAndStartNew}>Sync and start</button></div></section></div>}
  </main>;
}
