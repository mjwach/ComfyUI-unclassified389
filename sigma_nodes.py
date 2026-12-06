"""Nodes that build or reshape SIGMAS schedules."""

import math

import torch


# A boundary step is only a candidate for removal when it is smaller than this
# fraction of the step next to it.
TINY_STEP_RATIO = 0.5

# When the output has only two steps there is no further neighbour to compare
# a merged step against, so a stricter fixed threshold is used instead.
TINY_STEP_RATIO_NO_CONTEXT = 0.25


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
        return d0 < TINY_STEP_RATIO_NO_CONTEXT * d1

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


NODE_CLASS_MAPPINGS = {
    "CropSigmasToMatch": CropSigmasToMatch,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "CropSigmasToMatch": "Crop Sigmas to Match",
}
