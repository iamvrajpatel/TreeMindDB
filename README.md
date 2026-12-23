# TreeMindDB

TreeMindDB is a personal assistant with an inspectable, hierarchical vector-memory tree. It keeps the active chat context separate from durable knowledge, uses Laya to choose relevant tree branches, and shows retrieval and synchronization paths in the UI.

![TreeMindDB notes workspace showing the personal knowledge graph, assistant chat, and token-usage breakdown](docs/images/treemind-workspace.png)

The Notes workspace makes personal memory inspectable: explore the graph, ask a question in the assistant drawer, and open Usage to see all-time OpenAI generation and embedding tokens alongside the current tokens stored in facts, sources, and conversation context.

## Run locally

```bash
cd /home/vrajpatel/personal/TreeMind
python3 -m venv .venv
.venv/bin/pip install -e './backend[test]'
cp .env.example .env
```

Configure OpenAI in `.env` before starting the backend:

```dotenv
OPENAI_API_KEY=your_api_key
OPENAI_MODEL=your_responses_model
CONTEXT_WINDOW_TOKENS=100000
CONTEXT_RETAIN_TOKENS=10000
```

Then start the backend:

```bash
./scripts/start-backend.sh
```

In another terminal:

```bash
cd /home/vrajpatel/personal/TreeMind/frontend
npm install
npm run dev
```

Open `http://localhost:3000`. TreeMind uses the official OpenAI Python client: replies, summaries, memory curation, and labels use the Responses API; semantic retrieval uses `text-embedding-3-small`. If both OpenAI values are absent, the existing Ollama generation and embedding configuration remains available as a local fallback. On first OpenAI startup, stored local vectors are automatically re-embedded from retained source text.

## How it works

TreeMindDB has two complementary memory layers:

| Layer | Purpose | Retention |
| --- | --- | --- |
| Active context | The current conversation’s working memory, used for recent details and immediate replies. | Up to the configured context window. |
| Personal knowledge tree | Durable, structured descriptions and atomic facts grouped into meaningful categories. | Persistent SQLite metadata plus local vectors. |

Normal messages are added to active context and answered from active context plus a Laya-guided tree search. Laya also distinguishes explicit store-to-tree commands from questions: a command such as “add this information to the tree” extracts durable facts from active user messages and immediately writes them to the relevant branch. Other durable knowledge is synchronized when you click **Sync TreeMindDB**, start a **New conversation**, or the context reaches its rollover threshold. Synchronization is incremental: only turns after the previous sync checkpoint are processed.

The tree has one shared **Current Context** root with exactly one **Profile** branch. Profile stores direct identity facts and an aggregate summary of the durable tree; its children represent Projects, Experience & Skills, Preferences, Relationships, Certifications, and automatically created categories. Every durable node has a concise description that is refreshed when its facts or descendants change, helping Laya make category decisions quickly.

Use **Delete chat** in the assistant drawer to permanently remove the selected conversation's active and archived messages, activity traces, and documents linked to that chat. Personal-tree facts are deliberately retained; source links to a removed chat document are cleared while the stored fact remains available.

## Architecture

![TreeMindDB architecture: Next.js workspace, FastAPI assistant services, OpenAI generation and embeddings, Laya routing, SQLite metadata, vector segments, and token history](docs/images/treemind-architecture.png)

```mermaid
flowchart LR
    V[Next.js view] --> C[FastAPI controllers]
    C --> A[Context assistant service]
    A --> R[Retrieval service]
    A --> S[Checkpointed sync service]
    R --> L[Laya decision router]
    R --> E[Embedding provider]
    S --> G[OpenAI Responses generation/curation]
    S --> L
    E --> VS[Binary vector segments]
    R --> DB[(SQLite metadata)]
    S --> DB
    VS --> DB
```

- **View:** interactive React Flow notes workspace with assistant and token-usage drawers. Cyan paths show retrieval; purple paths show synchronization/storage.
- **Controllers:** validate API input and stream Server-Sent Events (SSE).
- **Services:** answer questions, manage active context, synchronize incremental chat segments, classify facts, refresh node descriptions, and resolve conflicts.
- **Adapters:** OpenAI Responses generation and embeddings, optional Ollama fallback, Laya typed-choice routing, SQLite metadata, and append-only float32 vector segments.

## Chat, retrieval, and sync flow

![TreeMindDB memory lifecycle from active context through parallel retrieval, durable-fact synchronization, embedding and routing, then evidence-backed answers](docs/images/treemind-memory-lifecycle.png)

```mermaid
sequenceDiagram
    participant U as User
    participant UI as Tree UI
    participant A as Assistant
    participant L as Laya
    participant T as Knowledge Tree

    U->>UI: Send message
    UI->>A: context-assistant SSE
    A->>A: Add turn to active context
    A->>L: Select answer or store-current-context tool
    alt Store command
        A->>T: Extract user context and write routed facts
        A-->>UI: Stored-facts confirmation + tree refresh
    else Question
    A->>T: Semantic tree candidates
    A->>L: Choose relevant branches
    L-->>A: Typed branch choice / fallback
    A-->>UI: Cyan retrieval path + answer
    end

    U->>UI: Manual Sync or New Chat
    UI->>A: Sync unsynced turns
    A->>A: Extract and verify durable facts
    A->>L: Select existing or new category paths
    A->>T: Write facts and refresh descriptions
    A-->>UI: Amber storage path + completion state
```

At 90k tokens, TreeMind synchronizes the oldest 80k-token portion, then retains the newest 10k tokens as the active working context. If generation is unavailable or a sync cannot complete, the conversation remains unsynced instead of silently losing information.

## Tree and retrieval design

```mermaid
flowchart TD
    CC[Current Context\nactive chat window]
    CC --> P[Profile]
    P --> PR[Projects]
    P --> ES[Experience & Skills]
    P --> PF[Preferences]
    P --> X[Dynamic category]
    PR --> TM[TreeMindDB]
    ES --> PY[Python / Backend]
```

Laya makes typed branch choices using each node’s label and description; it does not generate vector similarity. If Laya is unavailable, TreeMindDB uses visible semantic-ranking fallback and records the reason in the operation trace.

## Storage model

- SQLite stores collections, conversations, context segments, tree nodes, facts, memberships, traces, and synchronization checkpoints.
- Binary vector segments store normalized embeddings; SQLite stores offsets and model/dimension identity.
- Durable facts are compact structured summaries, not a duplicate raw chat archive. Node descriptions are regenerated from their current facts.
- Conflicting facts become pending updates; the owner chooses whether to replace or retain the current value.

## Diagnostics

- `GET /api/v1/health` — server and embedding state.
- `GET /api/v1/models/status` — active OpenAI or Ollama provider, model, Laya readiness, and embedding mode.
- `GET /api/v1/usage` — persistent OpenAI response and embedding tokens plus the current local storage-token breakdown.
- `GET /api/v1/traces` — persisted operation traces.
- `GET /api/v1/conversations/{id}/sync-status` — synchronization checkpoint state.

Enable **Verbose mode** in the UI to inspect the actual Laya branch choices, fallback reason, retrieval candidates, and synchronization events.

## Tests

```bash
cd /home/vrajpatel/personal/TreeMind/backend
PYTHONPATH=. ../.venv/bin/pytest -q

cd ../frontend
npm run build
```
