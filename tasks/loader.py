"""Load the tasks for a config's `dataset`."""

from tasks.dummy_loader import SIBLINGS_ROOT, load_dummy_tasks
from tasks.fresh_intake import load_fresh_tasks
from tasks.models import Task


def load_tasks(dataset: str) -> list[Task]:
    if dataset == "dummy":
        return load_dummy_tasks()
    if dataset == "siblings":
        return load_dummy_tasks(SIBLINGS_ROOT)
    if dataset == "fresh":
        return load_fresh_tasks()
    raise NotImplementedError(f"dataset {dataset!r}: SWE-bench loading is Milestone 3b")


def select_tasks(tasks: list[Task], names: list[str]) -> list[Task]:
    """Filter by instance id or by short name (`slugify_punctuation`)."""
    if not names:
        return tasks
    wanted = set(names)
    chosen = [
        t for t in tasks if t.instance_id in wanted or t.instance_id.split("__")[-1] in wanted
    ]
    found = {t.instance_id for t in chosen} | {t.instance_id.split("__")[-1] for t in chosen}
    missing = wanted - found
    if missing:
        raise ValueError(f"unknown tasks: {sorted(missing)}")
    return chosen
