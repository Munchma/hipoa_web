import numpy as np


def match_heel_strike_marks(
    selected_times: list[float],
    heel_strike_times: np.ndarray,
    tolerance_seconds: float = 0.12,
) -> tuple[list[float], list[float]]:
    """Match student marks to distinct heel strikes within a time buffer.

    Returns (correct_strike_times, incorrect_selected_times). Correct marks are
    snapped to the true event time so partial-credit feedback can retain them.
    Each true heel strike can only satisfy one student mark.
    """
    available = list(sorted(float(t) for t in heel_strike_times))
    correct = []
    incorrect = []

    for mark in selected_times:
        mark = float(mark)
        if not available:
            incorrect.append(mark)
            continue
        nearest = min(available, key=lambda strike: abs(strike - mark))
        if abs(nearest - mark) <= tolerance_seconds + 1e-9:
            correct.append(nearest)
            available.remove(nearest)
        else:
            incorrect.append(mark)

    return sorted(correct), incorrect


def compute_window_width(heel_strike_frames: np.ndarray) -> int:
    """Median inter-strike interval in frames — one gait cycle width."""
    intervals = np.diff(np.sort(heel_strike_frames))
    return int(np.median(intervals))


def validate_window(
    slider_frame: int,
    window_width_frames: int,
    heel_strike_frames: np.ndarray,
    total_frames: int,
    tolerance: float = 0.05,
) -> tuple:
    """
    Returns (is_valid, hint_message).
    Valid when window start is within tolerance of a heel strike AND
    window end is within tolerance of the following heel strike.
    """
    tol       = tolerance * total_frames
    sorted_hs = np.sort(heel_strike_frames)

    for hs_start in sorted_hs:
        if abs(slider_frame - hs_start) <= tol:
            window_end      = slider_frame + window_width_frames
            next_candidates = sorted_hs[sorted_hs > hs_start]
            if len(next_candidates) == 0:
                continue
            next_hs = next_candidates[0]
            if abs(window_end - next_hs) <= tol:
                return True, ''

    nearest_hs = sorted_hs[np.argmin(np.abs(sorted_hs - slider_frame))]
    dist_pct   = abs(slider_frame - nearest_hs) / total_frames * 100

    if dist_pct <= 8:
        return False, (
            "You're close — try aligning the left edge of the window precisely "
            "with one of the green heel-strike X marks. Dashed timing guides "
            "are now shown as an additional hint."
        )
    return False, (
        "The left edge of your window isn't near a heel strike. "
        "Look for where the waveform pattern starts to repeat — "
        "that repetition marks one full gait cycle."
    )
