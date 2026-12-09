"""Readable console summaries for training and checkpoint evaluation."""


def format_evaluation(metrics, title="Evaluation"):
    """Format aggregate and optional per-task metrics with units."""
    header = (
        f"{'Task':<12} {'Success':>9} {'Failure':>9} "
        f"{'Near target':>12} {'Distance (m)':>13} {'Reward':>10}"
    )
    lines = [f"\n{title}", header, "-" * len(header)]
    rows = [("Overall", metrics), *metrics.get("tasks", {}).items()]
    for name, result in rows:
        lines.append(
            f"{name.capitalize():<12} {result['success_rate']:>9.1%} "
            f"{result['failure_rate']:>9.1%} {result['time_near_target']:>12.1%} "
            f"{result['mean_distance']:>13.3f} {result['episode_reward']:>10.2f}"
        )
    lines.append("")
    return "\n".join(lines)
