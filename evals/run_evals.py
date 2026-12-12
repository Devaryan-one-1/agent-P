import argparse
import asyncio
from dataclasses import dataclass
from time import perf_counter

from pydantic_evals import Case, Dataset
from pydantic_evals.evaluators import Evaluator, EvaluatorContext

from app.ai.agent import load_knowledge_base, support_agent
from app.ai.classifier import classifier
from app.ai.decide import decide_async
from app.ai.schemas import Decision
from evals.golden_emails import GOLDEN_EMAILS


@dataclass
class SectionMatches(Evaluator):
    def evaluate(self, ctx: EvaluatorContext) -> bool:
        return ctx.output.section == ctx.expected_output["section"]


@dataclass
class ActionMatches(Evaluator):
    def evaluate(self, ctx: EvaluatorContext) -> bool:
        return ctx.output.action == ctx.expected_output["action"]


@dataclass
class EvalEmail:
    name: str
    thread: str


async def run_evals(names: list[str], concurrency: int, timeout: int) -> None:
    dataset = Dataset(
        name="golden-emails",
        cases=[
            Case(
                name=case["name"],
                inputs=EvalEmail(name=case["name"], thread=case["email"]),
                expected_output={"section": case["section"], "action": case["action"]},
            )
            for case in GOLDEN_EMAILS
            if not names or case["name"] in names
        ],
        evaluators=[SectionMatches(), ActionMatches()],
    )

    started = perf_counter()
    print("Loading the Supabase knowledge base", flush=True)
    reference = load_knowledge_base()
    print(f"Loaded in {perf_counter() - started:.1f}s. Running {len(dataset.cases)} cases.", flush=True)

    async def run_pipeline(email: EvalEmail) -> Decision:
        case_started = perf_counter()
        stage = "classification"
        print(f"Started classification for {email.name}", flush=True)

        def start_draft() -> None:
            nonlocal stage
            stage = "drafting"
            elapsed = perf_counter() - case_started
            print(f"Started drafting for {email.name} after {elapsed:.1f}s", flush=True)

        try:
            decision = await decide_async(email.thread, reference, on_draft=start_draft)
        except (Exception, asyncio.CancelledError):
            print(f"Stopped {email.name} during {stage} after {perf_counter() - case_started:.1f}s", flush=True)
            raise
        print(f"Finished {email.name} in {perf_counter() - case_started:.1f}s", flush=True)
        return decision

    async with classifier, support_agent:
        report = await dataset.evaluate(
            run_pipeline, max_concurrency=concurrency, task_timeout=timeout, progress=False
        )
    report.print(include_output=True, include_expected_output=True, include_durations=True)
    print(f"Total elapsed time {perf_counter() - started:.1f}s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the support decisions on golden emails.")
    parser.add_argument(
        "--case", action="append", default=[], choices=[case["name"] for case in GOLDEN_EMAILS],
        metavar="NAME", help="Run only this case. Can be passed more than once.",
    )
    parser.add_argument("--concurrency", type=int, default=4, help="Maximum number of simultaneous cases.")
    parser.add_argument("--timeout", type=int, default=60, help="Deadline per case in seconds.")
    args = parser.parse_args()
    if args.concurrency < 1 or args.timeout < 1:
        parser.error("--concurrency and --timeout must be positive")
    asyncio.run(run_evals(args.case, args.concurrency, args.timeout))


if __name__ == "__main__":
    main()
