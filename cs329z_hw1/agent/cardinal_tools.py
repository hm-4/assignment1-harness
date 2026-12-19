import json
from functools import cache

from cs329z_hw1 import data, sandbox
from cs329z_hw1.cardinal import cardinal_spec
from cs329z_hw1.pipelines.bm25 import BM25Index, build_bm25, search_bm25
from cs329z_hw1.pipelines.email_qa import answer_email_question
from cs329z_hw1.types import AgentConfig, Email, LMCallable, ToolSpec
from cs329z_hw1.pipelines.daily_digest import build_daily_digest
from cs329z_hw1.agent import doc_search


def read_email(email_id: str) -> str:
    for email in data.load_emails():
        if email["id"] == email_id:
            return json.dumps(email, ensure_ascii=False)

    raise ValueError(f"Unknown email ID: {email_id}")


READ_EMAIL_SPEC = cardinal_spec(
    "read_email",
    "Read one complete email when you already know its email_id.",
    read_email,
)


@cache
def get_indexed_emails() -> tuple[list[Email], BM25Index]:
    emails = data.load_emails()

    docs = [data.email_text(email) for email in emails]

    index = build_bm25(docs)

    return emails, index

def search_emails(query: str, k: int = 5) -> str:
    results = []

    for email in find_emails(query, k):
        results.append({
            "email_id": email["id"],
            "subject": email["subject"],
            "from": email["from"],
            "date": email["date"],
        })

    return json.dumps(results, ensure_ascii=False)

SEARCH_EMAILS_SPEC = cardinal_spec(
    "search_emails",
    "Search email subjects and bodies by keyword. Returns up to k matches "
    "with email_id, subject, sender and date. Use read_email for the full text.",
    search_emails,
)

def find_emails(query: str, k: int) -> list[Email]:
    emails, index = get_indexed_emails()

    matches = search_bm25(index, query, k)

    return [emails[doc_id] for doc_id, score in matches]


def make_email_qa_spec(aux_lm: LMCallable) -> ToolSpec:

    def email_qa(question: str) -> str:
        result = answer_email_question(
            question,
            find_emails,
            aux_lm
        )

        return json.dumps(result, ensure_ascii=False)

    return cardinal_spec(
        "email_qa",
        "Answer a question using the email archive. Returns an answer "
        "and supporting email IDs. The answer is null if no answer was found.",
        email_qa,
    )


def make_daily_digest_spec(aux_lm: LMCallable) -> ToolSpec:

    def daily_digest(date: str) -> str:
        emails = data.emails_on(date)

        return build_daily_digest(emails, aux_lm)

    return cardinal_spec(
        "daily_digest",
        "Summarize all emails for one UTC date (YYYY-MM-DD). "
        "Use this for a daily overview with urgent items first.",
        daily_digest,
    )


def make_pending_spec(name: str, description: str) -> ToolSpec:

    def unavailable(**args) -> str:
        raise NotImplementedError(
            f"{name} is not implemented yet."
        )

    return cardinal_spec(
        name,
        description + " Currently unavailable.",
        unavailable,
    )

def make_remember_spec(config: AgentConfig) -> ToolSpec:
    memory_dir = config.memory_dir

    if memory_dir is None:
        return make_pending_spec(
            "remember",
            "No memory folder is configured."
        )

    def remember(fact: str) -> str:
        memory_dir.mkdir(parents=True, exist_ok=True)

        path = memory_dir / "facts.jsonl"

        with path.open("a", encoding="utf-8") as file:
            file.write(
                json.dumps({"fact": fact}, ensure_ascii=False) + "\n"
            )

        return "Fact saved."

    return cardinal_spec(
        "remember",
        "Save one user-provided fact or preference for future conversations. "
        "Use this when the user asks you to remember something.",
        remember,
    )


@cache
def get_doc_index() -> doc_search.DocIndex:
    docs = data.load_docs()

    return doc_search.build_doc_index(docs)

def search_docs(query: str, k: int = 5) -> str:
    index = get_doc_index()
    results = doc_search.search_docs(index, query, k)
    return json.dumps(results, ensure_ascii=False)


def read_doc(doc_id: str, start_line: int = 1) -> str:
    index = get_doc_index()
    window = doc_search.read_doc(index, doc_id, start_line)
    return json.dumps(window, ensure_ascii=False)

def make_terminal_spec(config: AgentConfig) -> ToolSpec:
    def run_terminal(cmd: str) -> str:
        result = sandbox.run_terminal(
            cmd,
            workspace=config.workspace,
            timeout=config.terminal_timeout,
        )

        content = (
            f"Exit code: {result.exit_code}\n"
            f"stdout:\n{result.stdout}\n"
            f"stderr:\n{result.stderr}"
        )

        if result.reason:
            content = result.reason + "\n" + content

        if result.exit_code != 0:
            raise RuntimeError(content)

        return content

    return cardinal_spec(
        "run_terminal",
        "Run a shell command in the workspace. For counts and calculations "
        "over the full archive, use python3 -c with emails.jsonl "
        "(one JSON object per line). Print only the needed results.",
        run_terminal,
    )

def make_ask_user_spec(config: AgentConfig) -> ToolSpec:
    if config.user is None:
        return make_pending_spec("ask_user", "Ask the user a question.")

    return cardinal_spec(
        "ask_user",
        "Ask the user a short question when you need clarification.",
        config.user.ask,
    )


def make_cardinal_tools(
    aux_lm: LMCallable,
    config: AgentConfig
) -> list[ToolSpec]:
    return [
        SEARCH_EMAILS_SPEC,
        READ_EMAIL_SPEC,

        make_email_qa_spec(aux_lm),
        make_daily_digest_spec(aux_lm),

        cardinal_spec(
            "search_docs",
            "Search company policies, announcements, specs and the org chart. "
            "Use a few keywords. Returns document IDs, titles and short excerpts "
            "with line numbers. Check for newer announcements that update policies.",
            search_docs,
        ),

        cardinal_spec(
            "read_doc",
            "Read a section using a doc_id from search_docs. "
            "Use the excerpt's line number as start_line, or 1 for the beginning. "
            "Continue from end_line + 1 if needed.",
            read_doc,
        ),

        make_terminal_spec(config),

        make_remember_spec(config),

        make_recall_spec(config),

        make_ask_user_spec(config),
    ]

def select_tools(
    lm: LMCallable,
    tools: list[ToolSpec] | None,
    config: AgentConfig,
) -> list[ToolSpec]:

    aux_lm = config.aux_lm if config.aux_lm is not None else lm

    if tools is None:
        return make_cardinal_tools(aux_lm, config)

    selected = tools.copy()

    needed = set()

    if config.user is not None:
        needed.add("ask_user")

    if config.memory_dir is not None:
        needed.update(["remember", "recall"])

    for tool in tools:
        needed.discard(tool.name)

    if needed:
        for tool in make_cardinal_tools(aux_lm, config):
            if tool.name in needed:
                selected.append(tool)

    return selected


def make_recall_spec(config: AgentConfig) -> ToolSpec:
    memory_dir = config.memory_dir

    if memory_dir is None:
        return make_pending_spec(
            "recall",
            "No memory folder is configured."
        )

    def recall(query: str) -> str:
        path = memory_dir / "facts.jsonl"

        if not path.exists():
            return "No saved facts yet."

        facts = []

        with path.open("r", encoding="utf-8") as file:
            for line in file:
                if line.strip():
                    facts.append(json.loads(line)["fact"])

        facts.reverse()

        index = build_bm25(facts)

        matches = search_bm25(index, query, k=5)

        if not matches:
            return "No saved facts matched that query."

        return "\n".join(
            facts[doc_id] for doc_id, score in matches
        )

    return cardinal_spec(
        "recall",
        "Search saved facts by keyword. Use this for questions about the "
        "user's preferences, team, or details from previous conversations. "
        "Results are ranked by relevance, with newer facts first on ties.",
        recall,
    )