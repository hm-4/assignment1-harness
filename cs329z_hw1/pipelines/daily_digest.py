from concurrent.futures import ThreadPoolExecutor

from cs329z_hw1.data import email_text
from cs329z_hw1.pipelines.priority import prioritize_email
from cs329z_hw1.types import Email, LMCallable


DIGEST_PROMPT = """Write a morning email digest for a busy employee.

Use only the supplied emails. Put urgent items first and cover every email
marked urgent. Name the companies, projects, or sites involved in each urgent
item using their original names from the email. Include any action and deadline
given. Summarize each thread once while keeping every distinct urgent item.

Include the most useful normal items if there is room. Aim for fewer than 250
words and use at most 300 words. Shorten or omit normal items before leaving
out any urgent item. Return only the digest text."""


def build_daily_digest(emails: list[Email], lm: LMCallable) -> str:
    if not emails:
        return "No emails to summarize."

    with ThreadPoolExecutor(max_workers=4) as pool:
        priorities = list(pool.map(lambda email: prioritize_email(email, lm), emails))

    classified = sorted(
        zip(emails, priorities),
        key=lambda pair: pair[1]["category"] != "urgent",
    )

    threads: dict[str, list[str]] = {}
    for email, priority in classified:
        if priority["category"] == "ignore":
            continue

        category = "urgent" if priority["category"] == "urgent" else "normal"
        content = (
            f"Priority: {category}\n"
            f"From: {email.get('from', '')}\n"
            f"To: {', '.join(email['to'])}\n"
            f"Date: {email['date']}\n"
            f"Subject and body:\n{email_text(email)}"
        )
        thread_id = email["thread_id"] or email["id"]
        threads.setdefault(thread_id, []).append(content)

    if not threads:
        return "No emails to include in the digest."

    thread_blocks = []
    for number, entries in enumerate(threads.values(), start=1):
        thread_blocks.append(f"Thread {number}\n" + "\n\n".join(entries))

    messages = [
        {"role": "system", "content": DIGEST_PROMPT},
        {"role": "user", "content": "\n\n".join(thread_blocks)},
    ]
    return lm(messages)