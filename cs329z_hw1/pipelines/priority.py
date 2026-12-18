import re

from cs329z_hw1.types import Email, LMCallable


PRIORITY_PROMPT = """Classify one email for its recipient at the time it was sent.

urgent: The recipient is asked to act or is responsible for a live problem,
and the action is needed that day, the next working day, or by a stated
deadline no more than two working days away.
normal: Work or personal mail written to the recipient or a small working group
with no near deadline. Direct FYIs, personal updates, and casual invitations
are normal even when no reply or action is needed.
ignore: Advertising, spam, newsletters, announcements to large mailing lists,
and routine automated notices that require no action from the recipient.

Working days are Monday through Friday. Use the email date to interpret
relative deadlines. Judge what the recipient needs to do, regardless of
whether the sender uses words like "urgent" or "act now."

Reply on one line in the form category: one-sentence reason.
Use exactly one category from urgent, normal, or ignore."""

LABEL_PATTERN = re.compile(r"\b(urgent|normal|ignore)\b")


def prioritize_email(email: Email, lm: LMCallable) -> dict:
    email_content = (
        f"From: {email.get('from', '')}\n"
        f"To: {', '.join(email['to'])}\n"
        f"Date: {email['date']}\n"
        f"Subject: {email['subject']}\n\n"
        f"{email['body']}"
    )
    messages = [
        {"role": "system", "content": PRIORITY_PROMPT},
        {"role": "user", "content": email_content},
    ]
    reply = lm(messages).strip()

    label, _, reason = reply.partition(":")
    category = label.strip().lower()

    if not LABEL_PATTERN.fullmatch(category):
        labels = set(LABEL_PATTERN.findall(reply.lower()))
        if len(labels) != 1:
            return {
                "category": "unknown",
                "reason": "The model reply did not give one clear priority label.",
            }
        category = labels.pop()
        reason = ""

    return {
        "category": category,
        "reason": reason.strip() or f"The model labeled the email as {category}.",
    }

