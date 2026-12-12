from collections.abc import Callable

from app.ai.agent import write_reply, write_reply_async
from app.ai.classifier import classify, classify_async
from app.ai.rules import CUSTOMER_STEPS, resolve_issue
from app.ai.schemas import AgentReply, Classification, Decision


def decide(thread: str, has_attachments: bool = False) -> Decision:
    """Run the AI steps for one email thread. The models propose, this function decides."""
    classification = classify(thread)
    early_decision = _route_to_human(classification, has_attachments)
    if early_decision is not None:
        return early_decision
    answer = write_reply(thread, classification.section)
    return _decide_from_draft(classification, answer)


async def decide_async(
    thread: str,
    reference: str,
    has_attachments: bool = False,
    *,
    on_draft: Callable[[], None] | None = None,
) -> Decision:
    classification = await classify_async(thread)
    early_decision = _route_to_human(classification, has_attachments)
    if early_decision is not None:
        return early_decision
    if on_draft is not None:
        on_draft()
    answer = await write_reply_async(thread, classification.section, reference)
    return _decide_from_draft(classification, answer)


def _escalate(classification: Classification, reason: str, proposed_action: str | None = None) -> Decision:
    return Decision(
        action="escalate",
        section=classification.section,
        reply=classification.acknowledgement,
        reason=f"{reason} Section routing. {classification.reason}",
        proposed_action=proposed_action,
    )


def _route_to_human(classification: Classification, has_attachments: bool) -> Decision | None:
    if has_attachments:
        return _escalate(classification, "The email has attachments.")
    if classification.section == "other":
        return _escalate(classification, "Classifier found no supported section.")
    if classification.needs_human:
        return _escalate(classification, "Classifier requested human review.")
    return None


def _decide_from_draft(classification: Classification, answer: AgentReply) -> Decision:
    if answer.action == "escalate":
        return _escalate(classification, f"Draft requested human review. {answer.reasoning}")
    if not answer.enough_information:
        return _escalate(classification, f"Draft found no supported next step. {answer.reasoning}")
    if answer.issue:
        step = resolve_issue(answer.issue)
        if step not in CUSTOMER_STEPS:
            return _escalate(
                classification, f"Product policy requires human review ({step}).", proposed_action=step
            )
    if answer.promises_an_action:
        return _escalate(classification, "The draft promises an action.")

    return Decision(
        action="reply",
        section=classification.section,
        reply=answer.reply,
        reason=f"{answer.reasoning} Section routing. {classification.reason}",
    )
