"""Turn a Decision into text using only quantities the solver computed."""
from .rollout import Decision


def reasons(d: Decision) -> list[str]:
    """Plain sentences: the choice, its risk, and the margin over the runner-up."""
    label = _labels(d)
    best = d.candidates[0]
    lines = [f"Choose {label(d.action)}: expected penalty {best.expected:.2f} for the rest of the "
             f"round ({best.now:.2f} this turn, {best.later:.2f} later)."]
    if d.kind == "card":
        lines.append(f"Chance of collecting a row this turn: {best.take_risk:.0%}.")
    if len(d.candidates) > 1:
        alt = d.candidates[1]
        why = []
        if alt.now - best.now > 0.05:
            why.append(f"it costs {alt.now - best.now:.2f} more this turn")
        if alt.later - best.later > 0.05:
            why.append(f"it leaves {alt.later - best.later:.2f} more expected penalty later")
        reason = f", because {' and '.join(why)}" if why else ""
        lines.append(f"The closest alternative, {label(alt.action)}, is {alt.behind:.2f} worse{reason}.")
        if alt.behind < 2 * alt.behind_se:
            lines.append("That margin is within sampling error: treat them as near-equal.")
    return lines


def _labels(d: Decision):
    return (lambda a: f"row {a + 1}") if d.kind == "row" else (lambda a: f"card {a}")


def explain(d: Decision) -> str:
    label = _labels(d)
    lines = reasons(d)
    lines += ["", f"{'option':>9} {'expected':>9} {'now':>6} {'later':>6} {'take %':>7} {'behind':>14} {'worlds':>7}"]
    for c in d.candidates:
        lines.append(f"{label(c.action):>9} {c.expected:9.2f} {c.now:6.2f} {c.later:6.2f} "
                     f"{c.take_risk:7.0%} {c.behind:6.2f} ± {1.96 * c.behind_se:5.2f} {c.worlds:7d}")
    return "\n".join(lines)
