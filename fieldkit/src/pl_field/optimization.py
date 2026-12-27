"""Gradient updates shared by physical-field and coefficient objectives."""

import torch


def accumulate(loss_for, indices, micro, n, total=0.):
    """Differentiate a batch mean. Report the sample-weighted contribution to this epoch."""
    for start in range(0, len(indices), micro):
        chunk = indices[start:start + micro]
        loss = loss_for(chunk)
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite training loss")
        (loss * (len(chunk) / len(indices))).backward()
        total += loss.item() * len(chunk) / n
    return total


def gradient_epochs(model, n, backward):
    options = model.options
    epochs = options["epochs"]
    batch = options.get("batch_size", n)
    rng = torch.Generator().manual_seed(torch.initial_seed())
    optimizer = torch.optim.AdamW if options.get("optimizer") == "adamw" else torch.optim.Adam
    opt = optimizer(
        model.parameters(), lr=options.get("lr", 0.003), weight_decay=options.get("weight_decay", 0)
    )
    schedule = None
    if options.get("schedule") == "cosine":
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    updates = 0
    for epoch in range(1, epochs + 1):
        model.train()
        current = 0.
        order = torch.randperm(n, generator=rng).tolist() if batch < n else range(n)
        for start in range(0, n, batch):
            indices = order[start:start + batch]
            opt.zero_grad(set_to_none=True)
            try:
                current = backward(indices, current)
            except FloatingPointError as exc:
                raise FloatingPointError(f"{exc} at epoch {epoch}") from exc
            finite = [torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None]
            if finite and not torch.stack(finite).all():
                raise FloatingPointError(f"nonfinite gradient at epoch {epoch}")
            opt.step()
            updates += 1
        if schedule is not None:
            schedule.step()
        yield dict(epoch=epoch, updates=updates, loss=current)
