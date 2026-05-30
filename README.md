# Data_Agent_analyst

A runnable Python project for analyzing the Bitext Customer Service dataset with a LangGraph-style analyst agent, persistent sessions, distilled user profiles, MCP tools, a CLI, Streamlit UI, and Django UI.

## Project Overview

The agent answers dataset-scoped questions about:

- categories and intents
- row counts and distributions
- filtered examples
- generated plots for distributions and token-length comparisons
- Welch t-tests over instruction/response token lengths
- deterministic semantic-style example search
- response/category/intent summaries
- follow-up questions that rely on prior session context

It politely declines out-of-scope general-world questions.

## Component Map

```text
main.py                         CLI interface
streamlit_app.py                Streamlit chat UI
manage.py                       Django entry point
mcp_server.py                   FastMCP server exposing dataset tools
Data_Agent_analyst_Pipeline.ipynb
                                Incremental testing/demo notebook

service/
  agent.py                      Shared backend facade used by all UIs
  graph.py                      LangGraph workflow, memory state, tool execution
  llm.py                        Nebius LLM config, routing, planning, summaries
  llm_stateless.py              Stateless LLM tool-using agent for notebook Task 1
  memory.py                     SQLite LangGraph checkpoint setup
  profile.py                    Persistent distilled user profile store
  router.py                     Deterministic fallback router
  client.py                     MCP client example

tools/
  schemas.py                    Pydantic tool input schemas
  tools_stats.py                Counts, distributions, percentages
  tools_examples.py             Examples and semantic-style search
  tools_summary.py              Deterministic summaries
  tools_analytics.py            Charts and Welch t-tests

analyst_ui/                     Django views/API app
django_analyst/                 Django project settings/routes
templates/analyst_ui/           Django HTML
static/analyst_ui/              Django CSS/JS and generated chart path
utils/data_utils.py             Dataset loading, validation, filtering, matching
```

## How The Agent Works

The user interfaces all call the same backend:

```text
User query
  -> BitextAnalystAgent
  -> LangGraph router node
  -> Nebius LLM route classification
  -> Nebius LLM tool planning where useful
  -> deterministic pandas/statistics/chart tool execution
  -> grounded final answer
  -> reasoning trace returned to UI
```

The LLM is allowed to classify, plan, recommend, and summarize selected payloads. Exact analytics remain deterministic: counts, examples, percentages, distributions, chart data, and t-tests are computed by Python tools, not invented by the model.

## Dataset Setup

Place the Bitext dataset at `data/bitext.csv`, or pass another local path.

Required columns:

- `flags`
- `instruction`
- `category`
- `intent`
- `response`

Supported formats: CSV, JSON, JSONL, and Parquet.

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

If you are installing from inside Jupyter, use the active kernel interpreter and restart the kernel afterward:

```python
import sys
!{sys.executable} -m pip install -U -r requirements.txt
```

Do not install only `langgraph-checkpoint-sqlite`; it must match the installed `langgraph` and `langgraph-checkpoint` versions.

On macOS/Linux:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Notebook Testing Pipeline

The notebook [Data_Agent_analyst_Pipeline.ipynb](Data_Agent_analyst_Pipeline.ipynb) is the recommended end-to-end test and demo artifact. Run it from the project root.

It covers six incremental tasks:

1. **Agent without persistent memory**  
   Uses the stateless Nebius LLM tool-using agent. The LLM classifies the query, plans a tool call as JSON, the notebook executes the tool, and the LLM or deterministic formatter returns a grounded answer.

2. **Persistent memory**  
   Uses `BitextAnalystAgent` with LangGraph SQLite checkpointing. Demonstrates follow-ups like `Show me 2 more`, count memory, restart persistence, and prints timing/logs.

3. **Persistent user profile**  
   Stores distilled facts under `.state_notebook/profiles/{user_id}.json`, then demonstrates `What do you remember about me?`.

4. **MCP server**  
   Starts `mcp_server.py` as a subprocess through an MCP stdio client, lists exposed tools, and calls tools such as `list_categories` and `count_rows`.

5. **Streamlit UI**  
   Provides notebook cells with the exact commands to start Streamlit and the MCP server without blocking the notebook by default.

6. **Query recommender**  
   Demonstrates `What should I query next?`, waits for confirmation, and executes only after `Yes`.

Important notebook setup:

```python
import sys
!{sys.executable} -m pip install -U -r requirements.txt
```

Then restart the kernel. If `data/bitext.csv` does not exist, the notebook creates a tiny demo CSV at `data/notebook_bitext_demo.csv`; the real project should use the Bitext CSV.

For the MCP notebook cell on Windows/Jupyter, stderr is redirected to a real file handle to avoid `UnsupportedOperation: fileno`.

## Nebius LLM Configuration

The agent uses Nebius through its OpenAI-compatible chat API. Create a local `.env` file:

```bash
copy .env.example .env
```

On macOS/Linux:

```bash
cp .env.example .env
```

Then edit `.env`:

```text
NEBIUS_API_KEY=your_nebius_api_key_here
NEBIUS_BASE_URL=https://api.studio.nebius.com/v1/
NEBIUS_MODEL=meta-llama/Meta-Llama-3.1-70B-Instruct
NEBIUS_TEMPERATURE=0
NEBIUS_TIMEOUT_SECONDS=30
NEBIUS_REQUIRE_LLM=true
```

The LLM is used for:

- router classification
- tool planning
- grounded summary wording from selected tool payloads
- query recommendation wording

Deterministic pandas/statistics tools still produce the counts, distributions, filters, examples, percentages, chart data, and t-test results. If `NEBIUS_API_KEY` is missing and `NEBIUS_REQUIRE_LLM=true`, startup fails with a clear configuration error. For local tool-only development, set:

```text
NEBIUS_REQUIRE_LLM=false
```

## CLI Usage

```bash
python main.py --data-path data/bitext.csv --session my_session --user-id local_user
```

Try:

```text
What categories exist in the dataset?
How many refund requests did we get?
Show me 5 examples of the SHIPPING category.
Summarize how agents respond to complaint intents.
Show me examples of people wanting their money back.
What is the distribution of intents in the ACCOUNT category?
Who is the president of France?
```

The CLI prints router decisions, tool calls, observations, and the final answer:

```text
[router] structured
[llm:router] model: meta-llama/Meta-Llama-3.1-70B-Instruct
[llm:router] reason: The user asks for dataset categories.
[tool:list_categories] observation: 8 categories found
[final] The dataset categories are...
```

Use `exit` or `quit` to stop.

## Streamlit Usage

```bash
streamlit run streamlit_app.py
```

Use the sidebar to set:

- dataset path
- session ID
- user ID

The chat view shows the final answer and expandable reasoning/tool-call sections.

Terminal logs include Streamlit, agent, router, LLM, and tool timing lines to help debug slow LLM calls.

## Django UI Usage

Run the professional web console:

```bash
python manage.py runserver 0.0.0.0:8000
```

Open:

```text
http://localhost:8000
```

If running from WSL and `localhost` does not connect, use the WSL network IP shown by your terminal, for example:

```text
http://172.31.113.80:8000
```

The Django UI includes:

- interactive chat workspace
- dataset path, session ID, and user ID controls
- dataset health check
- quick-query buttons
- live reasoning trace panel for router, LLM planner, graph nodes, tools, arguments, and observations
- generated chart images rendered directly inside the chat

Try analytical prompts like:

```text
Plot the distribution of intents in category CONTACT.
Plot average token length in response per category.
Run a t-test comparing response length for REFUND and CONTACT categories.
```

The JSON endpoints are:

```text
GET  /api/health/?data_path=data/bitext.csv
POST /api/ask/
```

Example `POST /api/ask/` body:

```json
{
  "query": "Show me 2 examples from REFUND.",
  "data_path": "data/bitext.csv",
  "session": "django_session",
  "user_id": "django_user"
}
```

## MCP Server Usage

Run the FastMCP server:

```bash
python mcp_server.py --data-path data/bitext.csv
```

Exposed tools include:

- `list_categories`
- `count_rows`
- `show_examples`
- `intent_distribution`

The MCP server exposes tools, not the whole LangGraph chat agent. External MCP clients can call the dataset tools directly.

Run the local client example:

```bash
python service/client.py --data-path data/bitext.csv
```

In the notebook, the MCP demo starts this server over stdio, calls the tools, prints the returned payloads, and reports elapsed time.

## Analytics Tools

The agent includes richer analysis tools beyond simple counts:

- `category_intent_percentage`: exact percentage of one intent inside one category
- `plot_intent_distribution`: generates a PNG bar chart of intent counts, optionally scoped to a category
- `plot_avg_token_length_by_category`: generates a PNG bar chart of average token length by category or intent
- `compare_token_length_ttest`: runs Welch's t-test over instruction or response token lengths between two categories or intents

Example prompts:

```text
What percentage of category CONTACT has intent cancel_order?
Plot the distribution of intents in category CONTACT.
Plot average token length in response per category.
Run a t-test comparing response length for REFUND and CONTACT categories.
```

Generated Django charts are written to:

```text
static/analyst_ui/generated/
```

Chart PNGs are ignored by Git.

## Memory And Sessions

LangGraph checkpoints are persisted in:

```text
.state/langgraph.sqlite
```

Use the same `--session` value to resume context after restarting:

```bash
python main.py --data-path data/bitext.csv --session refund_session --user-id test_user
```

Example:

```text
Show me 3 examples from REFUND.
Show me 3 more.

How many complaints did we get?
What about refunds?
What is the total count of the last two?
```

## User Profiles

Distilled user profile facts are stored separately from chat logs:

```text
.state/profiles/{user_id}.json
```

The profile may store:

- user name
- preferred output style
- frequently asked topics
- analytical interests

Try:

```text
My name is Alex. I prefer concise answers.
What do you remember about me?
```

## Query Recommender

Ask:

```text
What should I query next?
```

The agent suggests a relevant dataset query using conversation history and profile facts, then waits for confirmation.

Example:

```text
User: What should I query next?
Agent: Based on your recent dataset questions, I suggest: "Show 5 examples about refund." Should I run it?
User: Yes
Agent: [runs the query]
```

## Troubleshooting

- `Dataset not found`: check `--data-path`.
- `Dataset is missing required columns`: verify the Bitext column names.
- `NEBIUS_API_KEY is missing`: create `.env` from `.env.example` or set `NEBIUS_REQUIRE_LLM=false` for deterministic fallback development.
- Nebius model errors: verify `NEBIUS_MODEL` is available in your Nebius Studio account and that `NEBIUS_BASE_URL` is correct.
- Slow first UI response: the first real query lazily initializes the Nebius/OpenAI-compatible client. Use `NEBIUS_TIMEOUT_SECONDS=10` while debugging.
- `DeltaChannelHistory` or SQLite checkpoint import errors: run `python -m pip install -U -r requirements.txt`, then restart the notebook kernel. This means LangGraph packages are version-mismatched.
- Notebook `pip install package>=x` created a file like `2.0.0`: quote version specs, for example `"langgraph-checkpoint-sqlite>=3.1.0,<4.0.0"`.
- `ModuleNotFoundError`: activate the intended virtual environment and reinstall requirements.
- Streamlit cache has old data: change the dataset path or restart Streamlit.
- Django page cannot load static files: run from the project root and keep `DEBUG=true` for local development.
- Django `DisallowedHost`: add the host to `DJANGO_ALLOWED_HOSTS` in `.env`, for example `localhost,127.0.0.1,172.31.113.80`.
- Django `Forbidden (CSRF cookie not set)`: hard refresh the page after restarting Django; the index view sets the CSRF cookie.
- MCP client cannot start server: run it from the project root so `mcp_server.py` is available.

## Validation Commands

```bash
python main.py --data-path data/bitext.csv --session test_session --user-id test_user
streamlit run streamlit_app.py
python manage.py runserver 0.0.0.0:8000
python mcp_server.py --data-path data/bitext.csv
python service/client.py --data-path data/bitext.csv
```

## Manual Smoke-Test Checklist

- Router prints `structured`, `unstructured`, `out_of_scope`, `query_recommendation`, `profile_query`, or `confirmation_or_refinement`.
- Out-of-scope questions are declined.
- Dataset tools return real categories, counts, distributions, examples, and summaries.
- Plot tools generate chart images in the Django chat.
- Statistical tools run Welch t-tests for token-length comparisons.
- Follow-ups like `Show me 3 more` use session memory.
- Restarting with the same `--session` preserves context.
- `What do you remember about me?` reads the persisted user profile.
- MCP server exposes dataset tools.
- Streamlit shows final answers plus expandable reasoning steps.
- Django UI shows chat answers plus live reasoning trace cards.
