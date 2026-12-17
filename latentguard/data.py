"""Group-disjoint synthetic arithmetic tasks; explicit OOD range."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

@dataclass(frozen=True)
class Task:
    prompt: str
    retry_prompt: str
    answer: int
    group: str
    split: str


def make_tasks(seed: int = 42) -> list[Task]:
    tasks = []
    for a in range(50):
        for b in range(a, 50):
            group = f"{a}:{b}"
            bucket = int(hashlib.sha256(f"{seed}:{group}".encode()).hexdigest()[:8], 16) % 100
            split = "model_train" if bucket < 65 else "probe_train" if bucket < 80 else "cal" if bucket < 90 else "test"
            for op in ('+', '*'):
                y = (a+b if op == '+' else a*b) % 10
                tasks.append(Task(f"{a:02}{op}{b:02}=", f"{b:02}{op}{a:02}=", y, group, split))
    # Both operands are out of the training range. No selection on OOD outcomes.
    for a in range(50, 70):
        for b in range(a, 70):
            for op in ('+', '*'):
                y = (a+b if op == '+' else a*b) % 10
                tasks.append(Task(f"{a:02}{op}{b:02}=", f"{b:02}{op}{a:02}=", y, f"{a}:{b}", "ood"))
    validate_tasks(tasks)
    return tasks


def validate_tasks(tasks):
    seen = {}
    prompts = {}
    primary = set()
    for t in tasks:
        if t.split not in {'model_train','probe_train','cal','test','ood'} or type(t.answer) is not int or not 0 <= t.answer <= 9:
            raise ValueError('invalid split or label')
        if any(not isinstance(x,str) or not x.strip() for x in (t.prompt,t.retry_prompt,t.group)):
            raise ValueError('empty task field')
        if t.prompt in primary: raise ValueError('duplicate primary prompt')
        primary.add(t.prompt)
        if seen.setdefault(t.group, t.split) != t.split:
            raise ValueError('group leakage across splits')
        for p in (t.prompt, t.retry_prompt):
            if prompts.setdefault(p, (t.split,t.answer)) != (t.split,t.answer):
                raise ValueError('prompt leakage or conflicting labels')
    for split in ('probe_train','cal','test','ood'):
        if not any(t.split == split for t in tasks):
            raise ValueError(f'missing split: {split}')


def read_tasks(path):
    tasks = [Task(**json.loads(line)) for line in Path(path).read_text().splitlines() if line.strip()]
    validate_tasks(tasks)
    return tasks
