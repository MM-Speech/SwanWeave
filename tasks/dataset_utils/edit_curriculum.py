"""Single-operation warmup followed by joint editing, using one mixed manifest."""


def is_single_operation(row):
    """Support rendered edit_train.jsonl and older, richer editing manifests."""
    edit_type = str(row.get("edit_type") or "").strip().lower()
    if edit_type.startswith("multi_"):
        return False
    if row.get("operation_count") is not None:
        return int(row["operation_count"]) == 1
    if isinstance(row.get("edit_types"), (list, tuple)):
        return len(row["edit_types"]) == 1
    if edit_type:
        return True
    raise ValueError("Single-operation warmup requires edit_type, operation_count or edit_types")


class EditCurriculumLoader:
    """Switch loaders in the training process, so worker prefetch cannot delay it.

    get_step reads the trainer's restored global_step. The model, optimizer and
    learning-rate schedule continue unchanged when the joint loader starts.
    """

    def __init__(self, single_loader, joint_loader, single_steps, get_step, log=True):
        self.single_loader = single_loader
        self.joint_loader = joint_loader
        self.single_steps = single_steps
        self.get_step = get_step
        self.log = log
        self.stage = None
        self.sampler = joint_loader.sampler

    def _announce(self, stage):
        if stage != self.stage:
            self.stage = stage
            if self.log:
                print(f"| Edit curriculum: {stage}; global_step={self.get_step()}, "
                      f"single_operation_steps={self.single_steps}", flush=True)

    def __iter__(self):
        if self.get_step() < self.single_steps:
            self._announce("single-operation")
            iterator = iter(self.single_loader)
            try:
                while self.get_step() < self.single_steps:
                    try:
                        batch = next(iterator)
                    except StopIteration:
                        return
                    yield batch
            finally:
                # Discard prefetched single-operation batches before joint training.
                shutdown = getattr(iterator, "_shutdown_workers", None)
                if shutdown is not None:
                    shutdown()
        self._announce("joint")
        yield from self.joint_loader
