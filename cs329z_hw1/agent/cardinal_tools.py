import json
from functools import cache

from cs329z_hw1 import data
from cs329z_hw1.cardinal import cardinal_spec
from cs329z_hw1.pipelines.bm25 import BM25Index, build_bm25, search_bm25
from cs329z_hw1.pipelines.email_qa import answer_email_question
from cs329z_hw1.types import AgentConfig, Email, LMCallable, ToolSpec
from cs329z_hw1.pipelines.daily_digest import build_daily_digest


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

def make_cardinal_tools(aux_lm: LMCallable) -> list[ToolSpec]:
    return [
        SEARCH_EMAILS_SPEC,
        READ_EMAIL_SPEC,

        make_email_qa_spec(aux_lm),
        make_daily_digest_spec(aux_lm),

        make_pending_spec(
            "search_docs",
            "Search company documents by keyword."
        ),

        make_pending_spec(
            "read_doc",
            "Read part of a company document."
        ),

        make_pending_spec(
            "run_terminal",
            "Run a command in the sandbox."
        ),

        make_pending_spec(
            "remember",
            "Save a fact for future conversations."
        ),

        make_pending_spec(
            "recall",
            "Find previously saved facts."
        ),

        make_pending_spec(
            "ask_user",
            "Ask the user a question."
        ),
    ]

def select_tools(
    lm: LMCallable,
    tools: list[ToolSpec] | None,
    config: AgentConfig,
) -> list[ToolSpec]:

    aux_lm = config.aux_lm if config.aux_lm is not None else lm

    if tools is None:
        return make_cardinal_tools(aux_lm)

    selected = tools.copy()

    needed = set()

    if config.user is not None:
        needed.add("ask_user")

    if config.memory_dir is not None:
        needed.update(["remember", "recall"])

    for tool in tools:
        needed.discard(tool.name)

    if needed:
        for tool in make_cardinal_tools(aux_lm):
            if tool.name in needed:
                selected.append(tool)

    return selected