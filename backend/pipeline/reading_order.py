from __future__ import annotations

"""
Innovation 1 (Part B): XY-Cut++ Reading Order Recovery.

Implements hierarchical pre-masking for cross-column elements (titles/banners),
adaptive density-ratio axis switching (XY-Cut vs YX-Cut), and geometric anchor
re-insertion so double-column textbook readings, L-shaped image wraps, and
cartoon dialogue panels follow natural human reading order.
"""

from dataclasses import dataclass
from statistics import median
from typing import Sequence, TypeVar

T = TypeVar("T")


@dataclass(frozen=True)
class IndexedBox:
    idx: int
    x1: float
    y1: float
    x2: float
    y2: float
    label: str = ""

    @property
    def w(self) -> float:
        return max(1.0, self.x2 - self.x1)

    @property
    def h(self) -> float:
        return max(1.0, self.y2 - self.y1)

    @property
    def cx(self) -> float:
        return 0.5 * (self.x1 + self.x2)

    @property
    def cy(self) -> float:
        return 0.5 * (self.y1 + self.y2)


def _find_projection_splits(
    boxes: Sequence[IndexedBox],
    axis: str,
    min_gap: float,
) -> list[list[IndexedBox]]:
    """Project boxes onto axis ('x' or 'y') and split on gaps strictly > min_gap."""
    if len(boxes) <= 1:
        return [list(boxes)]

    ordered = sorted(boxes, key=(lambda b: (b.x1, b.x2)) if axis == "x" else (lambda b: (b.y1, b.y2)))
    groups: list[list[IndexedBox]] = []
    current: list[IndexedBox] = [ordered[0]]
    cur_end = ordered[0].x2 if axis == "x" else ordered[0].y2

    for box in ordered[1:]:
        start = box.x1 if axis == "x" else box.y1
        end = box.x2 if axis == "x" else box.y2
        if start - cur_end > min_gap:
            groups.append(current)
            current = [box]
            cur_end = end
        else:
            current.append(box)
            if end > cur_end:
                cur_end = end

    groups.append(current)
    return groups


def _is_cross_column_element(
    box: IndexedBox,
    others: Sequence[IndexedBox],
    width_thresh: float,
) -> bool:
    """Detect elements whose width exceeds adaptive threshold and span >=2 horizontal bands."""
    if box.w <= width_thresh:
        return False

    # Count horizontally disjoint elements below/above that fall under this box's horizontal span
    covered = [
        o
        for o in others
        if o.idx != box.idx
        and o.w < box.w * 0.72
        and min(box.x2, o.x2) - max(box.x1, o.x1) > 0.4 * o.w
    ]
    if len(covered) < 2:
        return False

    x_groups = _find_projection_splits(covered, axis="x", min_gap=max(8.0, box.w * 0.02))
    return len(x_groups) >= 2


def _recursive_xy_cut_plus(
    boxes: Sequence[IndexedBox],
    median_h: float,
    median_w: float,
    density_tau0: float = 0.9,
) -> list[IndexedBox]:
    if len(boxes) <= 1:
        return list(boxes)

    # Adaptive density ratio: sum(h) / sum(w) estimates vertical vs horizontal dominance
    sum_h = sum(b.h for b in boxes)
    sum_w = sum(b.w for b in boxes)
    tau = sum_h / max(sum_w, 1.0)

    # Evaluate both Y (row) and X (column) projection cuts
    min_y_gap = max(2.0, median_h * 0.35)
    min_x_gap = max(12.0, median_h * 0.9)

    y_groups = _find_projection_splits(boxes, axis="y", min_gap=min_y_gap)
    x_groups = _find_projection_splits(boxes, axis="x", min_gap=min_x_gap)

    # Prioritize vertical column split (YX-Cut) when multiple columns exist and
    # density ratio indicates tall narrow column layouts (or when no clean horizontal cut splits columns).
    can_y = len(y_groups) > 1
    can_x = len(x_groups) > 1

    if can_x and can_y:
        # Check if X-split yields clear multi-column vertical stacks (each column has multiple rows)
        multi_row_cols = sum(1 for g in x_groups if len(g) >= 2)
        if multi_row_cols >= 2 and tau <= density_tau0:
            chosen = x_groups
        elif tau > density_tau0:
            chosen = y_groups
        else:
            # Prefer Y-cut when a single header/banner band sits above a multi-column body
            if any(len(g) == 1 and g[0].w > median_w * 1.15 for g in y_groups):
                chosen = y_groups
            else:
                chosen = x_groups
    elif can_y:
        chosen = y_groups
    elif can_x:
        chosen = x_groups
    else:
        # Fallback for overlapping or L-shaped interleaved boxes: try zero-gap cut or row-major sort
        y_tight = _find_projection_splits(boxes, axis="y", min_gap=0.0)
        if len(y_tight) > 1:
            chosen = y_tight
        else:
            x_tight = _find_projection_splits(boxes, axis="x", min_gap=0.0)
            if len(x_tight) > 1:
                chosen = x_tight
            else:
                row_band = max(1.0, median_h * 0.6)
                return sorted(boxes, key=lambda b: (round(b.y1 / row_band), b.x1))

    result: list[IndexedBox] = []
    for group in chosen:
        result.extend(_recursive_xy_cut_plus(group, median_h, median_w, density_tau0))
    return result


def _reinsert_masked_elements(
    ordered: list[IndexedBox],
    masked: Sequence[IndexedBox],
    median_h: float,
) -> list[IndexedBox]:
    """Re-insert cross-column masked headers before their nearest geometrically anchored child."""
    result = list(ordered)
    # Process masked elements top-to-bottom so upper banners precede sub-banners
    for m in sorted(masked, key=lambda b: (b.y1, b.x1)):
        best_pos: int | None = None
        best_score = float("inf")
        for pos, b in enumerate(result):
            # Prefer the first block whose top is at or below the masked banner's top
            # and shares horizontal overlap
            h_overlap = min(m.x2, b.x2) - max(m.x1, b.x1)
            if h_overlap <= 0:
                continue
            dy = b.y1 - m.y2
            if dy >= -median_h * 0.6:
                score = abs(max(0.0, dy)) + 0.05 * max(0.0, b.x1 - m.x1)
                if score < best_score:
                    best_score = score
                    best_pos = pos
        if best_pos is None:
            # Place by vertical position if no block lies underneath
            best_pos = next((i for i, b in enumerate(result) if b.y1 > m.y1), len(result))
        result.insert(best_pos, m)
    return result


def xy_cut_plus_plus_indices(
    boxes: Sequence[Sequence[float]],
    labels: Sequence[str] | None = None,
    beta: float = 1.3,
    density_tau0: float = 0.9,
) -> list[int]:
    """
    Return reading-order permutation indices for a sequence of [x1, y1, x2, y2] boxes.
    """
    n = len(boxes)
    if n <= 1:
        return list(range(n))

    indexed = [
        IndexedBox(
            idx=i,
            x1=float(b[0]),
            y1=float(b[1]),
            x2=float(b[2]),
            y2=float(b[3]),
            label=labels[i] if labels and i < len(labels) else "",
        )
        for i, b in enumerate(boxes)
    ]

    median_w = median(b.w for b in indexed)
    median_h = median(b.h for b in indexed)
    width_thresh = beta * median_w

    masked: list[IndexedBox] = []
    remaining: list[IndexedBox] = []
    for box in indexed:
        if _is_cross_column_element(box, indexed, width_thresh):
            masked.append(box)
        else:
            remaining.append(box)

    if not remaining:
        ordered = sorted(masked, key=lambda b: (b.y1, b.x1))
    else:
        ordered = _recursive_xy_cut_plus(remaining, median_h, median_w, density_tau0=density_tau0)
        if masked:
            ordered = _reinsert_masked_elements(ordered, masked, median_h)

    return [b.idx for b in ordered]


def sort_by_xy_cut_plus_plus(
    items: Sequence[T],
    get_box,
    get_label=None,
    beta: float = 1.3,
    density_tau0: float = 0.9,
) -> list[T]:
    boxes = [get_box(item) for item in items]
    labels = [get_label(item) for item in items] if get_label else None
    order = xy_cut_plus_plus_indices(boxes, labels=labels, beta=beta, density_tau0=density_tau0)
    return [items[i] for i in order]
