"""Nodes that build or reshape SIGMAS schedules."""

import math

import torch


# A boundary step is only a candidate for removal when it is smaller than this
# fraction of the step next to it.
TINY_STEP_RATIO = 0.2


def _mismatch(a, b):
    """How unalike two step sizes are, as |log(a / b)|. 0 means equal."""
    eps = 1e-12
    a, b = max(a, eps), max(b, eps)
    return abs(math.log(a / b))


def _first_step_is_tiny(values):
    """Decide whether the first step of `values` is out of character.

    `values` is a descending list whose first and last entries are fixed.
    The first step is tiny when it is clearly smaller than the step after it
    and removing values[1] (merging the two steps into one) would make the
    start of the series more regular than it is now.
    """
    if len(values) < 3:
        return False  # no interior value to remove

    d0 = values[0] - values[1]
    d1 = values[1] - values[2]

    if d0 >= TINY_STEP_RATIO * d1:
        return False

    if len(values) < 4:
        # Only two steps: removing values[1] leaves one step with nothing to
        # compare it against, so fall back to a fixed threshold.
        return d0 < TINY_STEP_RATIO * d1

    d2 = values[2] - values[3]
    # Keeping: the tiny step sits next to d1.
    # Removing: the merged step (d0 + d1) sits next to d2.
    return _mismatch(d0 + d1, d2) < _mismatch(d0, d1)


def _trim_tiny_start(values):
    while _first_step_is_tiny(values):
        del values[1]
    return values


def crop_sigmas_to_match(sigmas, model):
    """Pure-Python core of the node. Takes and returns lists of floats."""
    if len(model) < 2:
        raise ValueError("Crop Sigmas to Match: 'model' needs at least two sigmas.")

    x, y = model[0], model[-1]
    if not x > y:
        raise ValueError(
            "Crop Sigmas to Match: 'model' must start higher than it ends "
            f"(got first={x}, last={y})."
        )

    # Contiguous run of `sigmas` from the first value below X
    # to the last value above Y.
    start = next((i for i, v in enumerate(sigmas) if v < x), None)
    end = next((i for i in range(len(sigmas) - 1, -1, -1) if sigmas[i] > y), None)
    interior = [] if start is None or end is None or start > end else list(sigmas[start:end + 1])

    values = [x] + interior + [y]

    # Tidy the start, then the end (the end is handled by working on the
    # reversed series, negated so that it is descending again).
    values = _trim_tiny_start(values)
    values = [-v for v in reversed(_trim_tiny_start([-v for v in reversed(values)]))]
    return values


class CropSigmasToMatch:
    """Fit a schedule into another schedule's start and end points.

    The output starts and ends with the first and last sigmas of `model`.
    Everything in between is taken unchanged from `sigmas`: the run from the
    first value below the model's start to the last value above the model's
    end. If that leaves a first or last step that is much smaller than its
    neighbour, the interior value bounding that step is dropped so the tiny
    step merges into the next one.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "sigmas": ("SIGMAS", {"tooltip": "Schedule supplying the in-between values."}),
                "model": ("SIGMAS", {"tooltip": "Schedule supplying the first and last values."}),
            }
        }

    RETURN_TYPES = ("SIGMAS",)
    RETURN_NAMES = ("sigmas",)
    FUNCTION = "crop"
    CATEGORY = "sampling/custom_sampling/sigmas"
    DESCRIPTION = (
        "Output starts and ends with the first and last values of 'model', with "
        "the values of 'sigmas' that lie between them in the middle. A first or "
        "last step that is much smaller than its neighbour is merged into it."
    )

    def crop(self, sigmas, model):
        values = crop_sigmas_to_match(
            [float(v) for v in sigmas.flatten().tolist()],
            [float(v) for v in model.flatten().tolist()],
        )
        return (torch.tensor(values, dtype=sigmas.dtype, device=sigmas.device),)


# Eased Linear Scheduler constants.
EASE_START = 0.23        # how much the first steps are slowed (end slope 1 - EASE_START)
EASE_END_MAX = 0.25      # how much the last steps are slowed, once steps >= 12
TERMINAL_SIGMA = 0.1     # last nonzero sigma, for step counts up to 12
TERMINAL_STEP_RATIO = 1.2  # beyond that, the final jump to 0 is about this many normal steps


def eased_linear_sigmas(steps):
    """Pure-Python core of the node. Returns steps + 1 floats from 1.0 down to 0.0.

    The nonzero sigmas follow g(x) = (1 - x) + x(1 - x)(a(1 - x) - b x) for
    evenly spaced x in [0, 1], scaled from 1.0 down to a terminal value; a final
    0.0 is appended. The cubic term only changes the slope at the two ends:
    1 - a at the start and 1 - b at the end, where 1 would be plain linear.
    b grows from 0 at 9 steps to EASE_END_MAX at 12, since a short schedule
    can't spare steps at the low end. The terminal value shrinks for long
    schedules so the final jump to 0 stays about as big as a normal step.
    """
    if steps < 1:
        raise ValueError("Eased Linear Scheduler: 'steps' must be at least 1.")

    n = steps
    a = EASE_START
    b = min(EASE_END_MAX, max(0.0, (n - 9) / 12))
    low = min(TERMINAL_SIGMA, TERMINAL_STEP_RATIO / n)

    values = []
    for i in range(n):
        x = i / (n - 1) if n > 1 else 0.0
        g = (1 - x) + x * (1 - x) * (a * (1 - x) - b * x)
        values.append(low + (1.0 - low) * g)
    values.append(0.0)
    return values


class EasedLinearScheduler:
    """Near-linear schedule from 1.0 to 0.0 with gently slowed ends.

    Steps are almost evenly spaced in sigma, a little smaller at the start and
    (from about 12 steps up) at the end. Meant for refinement passes, typically
    cropped to a lower starting sigma before sampling.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "steps": ("INT", {
                    "default": 12, "min": 1, "max": 10000,
                    "tooltip": "Number of steps from sigma 1.0 to 0.0, before any cropping.",
                }),
            }
        }

    RETURN_TYPES = ("SIGMAS",)
    RETURN_NAMES = ("sigmas",)
    FUNCTION = "get_sigmas"
    CATEGORY = "sampling/custom_sampling/schedulers"
    DESCRIPTION = (
        "Near-linear sigmas from 1.0 to 0.0, with slightly smaller steps at the "
        "start and end. The last nonzero sigma is 0.1 up to 12 steps and shrinks "
        "beyond that so the final step stays in proportion."
    )

    def get_sigmas(self, steps):
        return (torch.tensor(eased_linear_sigmas(steps), dtype=torch.float32),)


NODE_CLASS_MAPPINGS = {
    "CropSigmasToMatch": CropSigmasToMatch,
    "EasedLinearScheduler": EasedLinearScheduler,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "CropSigmasToMatch": "Crop Sigmas to Match",
    "EasedLinearScheduler": "Eased Linear Scheduler",
}
