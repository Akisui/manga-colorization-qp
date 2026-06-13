#!/usr/bin/env python3.10
"""Reference-based manga colorization by graph matching and quadratic programming.

This is a compact reproduction-oriented implementation of:

    Sato et al., "Reference-based manga colorization by graph correspondence
    using quadratic programming", SIGGRAPH Asia Technical Briefs, 2014.

It follows the paper's main pipeline:

1. Segment the reference image into connected color blocks and the target image
   into closed line-art regions.
2. Represent each region as a graph node with centroid and area.
3. Build the pairwise graph-matching cost Q from length, angle, and area terms.
4. Solve the convexified continuous relaxation of the 0-1 quadratic program.
5. Discretize the relaxed solution into a one-to-one assignment.
6. Propagate the average reference-region color to matched target regions.

The segmentation here is intentionally simple and practical for manga: the
colored reference is split into connected same-color blocks by default, while
the monochrome target uses black/near-black pixels as ink boundaries. This is not a
full replacement for the paper's superpixel preprocessing, but it makes the
graph matching part reproducible.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import Bounds, LinearConstraint, minimize
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh


EPS = 1e-9


@dataclass(frozen=True)
class Region:
    """A segmented region represented as a graph node."""

    label_id: int
    area: float
    centroid: tuple[float, float]
    color: tuple[float, float, float] | None = None
    dummy: bool = False


@dataclass
class SegmentationResult:
    labels: np.ndarray
    regions: list[Region]
    ink_mask: np.ndarray
    kept_component_ids: list[int]


@dataclass
class SolveResult:
    x_continuous: np.ndarray
    x_binary: np.ndarray
    lambda_min: float | None
    objective: float
    success: bool
    message: str
    iterations: int


def read_rgb(path: Path) -> np.ndarray:
    image = Image.open(path).convert("RGBA")
    background = Image.new("RGBA", image.size, (255, 255, 255, 255))
    image = Image.alpha_composite(background, image).convert("RGB")
    return np.asarray(image, dtype=np.uint8)


def save_rgb(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(image, 0, 255).astype(np.uint8), mode="RGB").save(path)


def resolve_max_nodes(max_nodes: int | None) -> int | None:
    if max_nodes is None or max_nodes <= 0:
        return None
    return max_nodes


def detect_ink_mask(image: np.ndarray, line_threshold: int) -> np.ndarray:
    """Treat near-black pixels as ink boundaries.

    Using the maximum channel rather than grayscale avoids classifying saturated
    dark colors as ink too aggressively.
    """

    return np.max(image, axis=2) <= line_threshold


def dominant_region_color(
    image: np.ndarray,
    mask: np.ndarray,
    *,
    exclude_line_threshold: int | None,
    bin_size: int,
) -> tuple[float, float, float]:
    """Return a region's dominant RGB color, optionally ignoring dark line pixels."""

    pixels = image[mask]
    if exclude_line_threshold is not None and exclude_line_threshold >= 0:
        non_line = np.max(pixels, axis=1) > exclude_line_threshold
        if non_line.any():
            pixels = pixels[non_line]

    if len(pixels) == 0:
        pixels = image[mask]

    if bin_size <= 1:
        values, counts = np.unique(pixels.reshape(-1, 3), axis=0, return_counts=True)
        color = values[int(np.argmax(counts))]
        return (float(color[0]), float(color[1]), float(color[2]))

    bins = pixels.astype(np.int32) // bin_size
    codes = (bins[:, 0] << 16) + (bins[:, 1] << 8) + bins[:, 2]
    values, counts = np.unique(codes, return_counts=True)
    dominant_code = int(values[int(np.argmax(counts))])
    dominant_pixels = pixels[codes == dominant_code]
    color = dominant_pixels.mean(axis=0)
    return (float(color[0]), float(color[1]), float(color[2]))


def touches_border(mask: np.ndarray) -> bool:
    return bool(mask[0, :].any() or mask[-1, :].any() or mask[:, 0].any() or mask[:, -1].any())


def detect_border_background_mask(image: np.ndarray, threshold: int | None) -> np.ndarray:
    """Detect near-white background connected to the image border."""

    if threshold is None or threshold < 0:
        return np.zeros(image.shape[:2], dtype=bool)

    near_background = np.min(image, axis=2) >= threshold
    component_count, labels = cv2.connectedComponents(near_background.astype(np.uint8), connectivity=4)
    if component_count <= 1:
        return np.zeros(image.shape[:2], dtype=bool)

    border_ids = np.unique(
        np.concatenate(
            [
                labels[0, :],
                labels[-1, :],
                labels[:, 0],
                labels[:, -1],
            ]
        )
    )
    border_ids = border_ids[border_ids != 0]
    return np.isin(labels, border_ids)


def segment_regions(
    image: np.ndarray,
    *,
    line_threshold: int,
    min_area: int,
    drop_border_regions: bool,
    connectivity: int,
    max_nodes: int | None,
    compute_colors: bool,
    color_statistic: str = "mean",
    dominant_color_line_threshold: int | None = None,
    dominant_color_bin_size: int = 1,
) -> SegmentationResult:
    """Segment closed non-ink components into graph nodes."""

    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")

    ink_mask = detect_ink_mask(image, line_threshold)
    fillable = (~ink_mask).astype(np.uint8)
    component_count, raw_labels, stats, centroids = cv2.connectedComponentsWithStats(
        fillable, connectivity=connectivity
    )
    background_component_id = None
    if drop_border_regions:
        border_component_ids = np.unique(
            np.concatenate(
                [
                    raw_labels[0, :],
                    raw_labels[-1, :],
                    raw_labels[:, 0],
                    raw_labels[:, -1],
                ]
            )
        )
        border_component_ids = border_component_ids[border_component_ids != 0]
        if len(border_component_ids) > 0:
            background_component_id = int(
                border_component_ids[np.argmax(stats[border_component_ids, cv2.CC_STAT_AREA])]
            )

    candidates: list[tuple[int, int]] = []
    for component_id in range(1, component_count):
        area = int(stats[component_id, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        if component_id == background_component_id:
            continue
        candidates.append((component_id, area))

    candidates.sort(key=lambda item: item[1], reverse=True)
    if max_nodes is not None and len(candidates) > max_nodes:
        candidates = candidates[:max_nodes]
    candidates.sort(key=lambda item: item[0])

    labels = np.full(raw_labels.shape, -1, dtype=np.int32)
    regions: list[Region] = []
    kept_component_ids: list[int] = []

    for new_label, (component_id, area) in enumerate(candidates):
        component_mask = raw_labels == component_id
        labels[component_mask] = new_label
        cx, cy = centroids[component_id]
        color = None
        if compute_colors:
            if color_statistic == "dominant":
                color = dominant_region_color(
                    image,
                    component_mask,
                    exclude_line_threshold=dominant_color_line_threshold,
                    bin_size=dominant_color_bin_size,
                )
            else:
                pixels = image[component_mask]
                mean = pixels.mean(axis=0)
                color = (float(mean[0]), float(mean[1]), float(mean[2]))
        regions.append(
            Region(
                label_id=new_label,
                area=float(area),
                centroid=(float(cx), float(cy)),
                color=color,
                dummy=False,
            )
        )
        kept_component_ids.append(component_id)

    return SegmentationResult(labels=labels, regions=regions, ink_mask=ink_mask, kept_component_ids=kept_component_ids)


def quantized_color_codes(image: np.ndarray, bin_size: int, *, centered: bool = False) -> np.ndarray:
    if bin_size <= 0:
        raise ValueError("color bin size must be positive")

    image_i32 = image.astype(np.int32)
    if centered:
        image_i32 = image_i32 + bin_size // 2
    bins = image_i32 // bin_size
    return (bins[:, :, 0] << 16) + (bins[:, :, 1] << 8) + bins[:, :, 2]


def segment_regions_from_codes(
    image: np.ndarray,
    *,
    codes: np.ndarray,
    usable_mask: np.ndarray,
    ink_mask: np.ndarray,
    min_area: int,
    drop_border_regions: bool,
    connectivity: int,
    max_nodes: int | None,
) -> SegmentationResult:
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")

    h, w = codes.shape
    pixel_ids = np.arange(h * w, dtype=np.int32).reshape(h, w)
    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []

    def add_edges(mask: np.ndarray, source: np.ndarray, target: np.ndarray) -> None:
        if mask.any():
            rows.append(source[mask].ravel())
            cols.append(target[mask].ravel())

    right_ok = usable_mask[:, :-1] & usable_mask[:, 1:] & (codes[:, :-1] == codes[:, 1:])
    add_edges(right_ok, pixel_ids[:, :-1], pixel_ids[:, 1:])

    down_ok = usable_mask[:-1, :] & usable_mask[1:, :] & (codes[:-1, :] == codes[1:, :])
    add_edges(down_ok, pixel_ids[:-1, :], pixel_ids[1:, :])

    if connectivity == 8:
        down_right_ok = (
            usable_mask[:-1, :-1]
            & usable_mask[1:, 1:]
            & (codes[:-1, :-1] == codes[1:, 1:])
        )
        add_edges(down_right_ok, pixel_ids[:-1, :-1], pixel_ids[1:, 1:])

        down_left_ok = (
            usable_mask[:-1, 1:]
            & usable_mask[1:, :-1]
            & (codes[:-1, 1:] == codes[1:, :-1])
        )
        add_edges(down_left_ok, pixel_ids[:-1, 1:], pixel_ids[1:, :-1])

    node_count = h * w
    if rows:
        edge_rows = np.concatenate(rows)
        edge_cols = np.concatenate(cols)
        graph = coo_matrix(
            (np.ones(len(edge_rows), dtype=np.uint8), (edge_rows, edge_cols)),
            shape=(node_count, node_count),
        )
    else:
        graph = coo_matrix((node_count, node_count), dtype=np.uint8)

    _component_count, component_labels = connected_components(
        graph,
        directed=False,
        return_labels=True,
    )

    usable_flat = usable_mask.ravel()
    component_labels_usable = component_labels[usable_flat]
    unique_components, inverse = np.unique(component_labels_usable, return_inverse=True)
    component_count = len(unique_components)
    counts = np.bincount(inverse, minlength=component_count)

    ys, xs = np.nonzero(usable_mask)
    pixels = image[usable_mask].astype(np.float64)
    sum_x = np.bincount(inverse, weights=xs.astype(np.float64), minlength=component_count)
    sum_y = np.bincount(inverse, weights=ys.astype(np.float64), minlength=component_count)
    sum_r = np.bincount(inverse, weights=pixels[:, 0], minlength=component_count)
    sum_g = np.bincount(inverse, weights=pixels[:, 1], minlength=component_count)
    sum_b = np.bincount(inverse, weights=pixels[:, 2], minlength=component_count)

    keep = counts >= min_area
    if drop_border_regions:
        border_mask = np.zeros((h, w), dtype=bool)
        border_mask[0, :] = True
        border_mask[-1, :] = True
        border_mask[:, 0] = True
        border_mask[:, -1] = True
        border_components = np.unique(component_labels[np.logical_and(usable_mask, border_mask).ravel()])
        border_positions = np.searchsorted(unique_components, border_components)
        in_range = border_positions < component_count
        border_positions = border_positions[in_range]
        border_components = border_components[in_range]
        valid_positions = border_positions[unique_components[border_positions] == border_components]
        keep[valid_positions] = False

    selected_positions = np.flatnonzero(keep)
    if max_nodes is not None and len(selected_positions) > max_nodes:
        largest_order = np.argsort(counts[selected_positions])[::-1][:max_nodes]
        selected_positions = selected_positions[largest_order]
    selected_positions = selected_positions[np.argsort(unique_components[selected_positions])]

    component_to_new_label = np.full(int(component_labels.max()) + 1, -1, dtype=np.int32)
    regions: list[Region] = []
    selected_component_ids: list[int] = []

    for new_label, position in enumerate(selected_positions):
        original_component = int(unique_components[position])
        component_to_new_label[original_component] = new_label
        area = float(counts[position])
        regions.append(
            Region(
                label_id=new_label,
                area=area,
                centroid=(float(sum_x[position] / area), float(sum_y[position] / area)),
                color=(
                    float(sum_r[position] / area),
                    float(sum_g[position] / area),
                    float(sum_b[position] / area),
                ),
                dummy=False,
            )
        )
        selected_component_ids.append(original_component)

    labels = np.full((h, w), -1, dtype=np.int32)
    labels_flat = labels.ravel()
    labels_flat[usable_flat] = component_to_new_label[component_labels_usable]

    return SegmentationResult(
        labels=labels,
        regions=regions,
        ink_mask=ink_mask,
        kept_component_ids=selected_component_ids,
    )


def segment_color_regions(
    image: np.ndarray,
    *,
    line_threshold: int,
    color_bin_size: int,
    color_tolerance: int,
    background_threshold: int | None,
    min_area: int,
    drop_border_regions: bool,
    connectivity: int,
    max_nodes: int | None,
) -> SegmentationResult:
    """Segment a colored reference into connected same-color blocks.

    When color_bin_size is 1, this is exact RGB equality. Larger values are an
    optional fallback for anti-aliased or compressed images.
    """

    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")
    if color_tolerance < 0:
        raise ValueError("color tolerance must be non-negative")

    ink_mask = detect_ink_mask(image, line_threshold)
    background_mask = detect_border_background_mask(image, background_threshold)
    usable_mask = ~(ink_mask | background_mask)
    if color_tolerance > 0:
        color_codes = quantized_color_codes(image, color_tolerance, centered=True)
    else:
        color_codes = quantized_color_codes(image, color_bin_size)
    return segment_regions_from_codes(
        image,
        codes=color_codes,
        usable_mask=usable_mask,
        ink_mask=ink_mask,
        min_area=min_area,
        drop_border_regions=drop_border_regions,
        connectivity=connectivity,
        max_nodes=max_nodes,
    )

    color_codes = quantized_color_codes(image, color_bin_size)

    raw_labels = np.full(image.shape[:2], -1, dtype=np.int32)
    candidate_regions: list[Region] = []
    kept_component_ids: list[int] = []
    next_component_id = 0

    for color_code in np.unique(color_codes[usable_mask]):
        color_mask = np.logical_and(usable_mask, color_codes == color_code).astype(np.uint8)
        component_count, local_labels, stats, centroids = cv2.connectedComponentsWithStats(
            color_mask,
            connectivity=connectivity,
        )

        for local_component_id in range(1, component_count):
            area = int(stats[local_component_id, cv2.CC_STAT_AREA])
            if area < min_area:
                continue

            component_mask = local_labels == local_component_id
            if drop_border_regions and touches_border(component_mask):
                continue

            raw_labels[component_mask] = next_component_id
            pixels = image[component_mask]
            mean = pixels.mean(axis=0)
            cx, cy = centroids[local_component_id]
            candidate_regions.append(
                Region(
                    label_id=next_component_id,
                    area=float(area),
                    centroid=(float(cx), float(cy)),
                    color=(float(mean[0]), float(mean[1]), float(mean[2])),
                    dummy=False,
                )
            )
            kept_component_ids.append(next_component_id)
            next_component_id += 1

    candidate_regions.sort(key=lambda region: region.area, reverse=True)
    if max_nodes is not None and len(candidate_regions) > max_nodes:
        candidate_regions = candidate_regions[:max_nodes]
    candidate_regions.sort(key=lambda region: region.label_id)

    labels = np.full(image.shape[:2], -1, dtype=np.int32)
    regions: list[Region] = []
    selected_component_ids: list[int] = []

    for new_label, region in enumerate(candidate_regions):
        component_mask = raw_labels == region.label_id
        labels[component_mask] = new_label
        regions.append(
            Region(
                label_id=new_label,
                area=region.area,
                centroid=region.centroid,
                color=region.color,
                dummy=False,
            )
        )
        selected_component_ids.append(region.label_id)

    return SegmentationResult(
        labels=labels,
        regions=regions,
        ink_mask=ink_mask,
        kept_component_ids=selected_component_ids,
    )


def segment_tolerant_color_regions(
    image: np.ndarray,
    *,
    line_threshold: int,
    color_tolerance: int,
    background_threshold: int | None,
    min_area: int,
    drop_border_regions: bool,
    connectivity: int,
    max_nodes: int | None,
) -> SegmentationResult:
    """Segment a colored reference by tolerant connected components.

    Adjacent non-ink pixels are connected when every RGB channel differs by at
    most color_tolerance. This keeps single-pixel regions when min_area is 1,
    but prevents tiny flat-color noise from splitting a whole region.
    """

    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")

    ink_mask = detect_ink_mask(image, line_threshold)
    background_mask = detect_border_background_mask(image, background_threshold)
    h, w = image.shape[:2]
    pixel_ids = np.arange(h * w, dtype=np.int32).reshape(h, w)
    usable = ~(ink_mask | background_mask)
    image_i16 = image.astype(np.int16)
    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []

    def add_edges(mask: np.ndarray, source: np.ndarray, target: np.ndarray) -> None:
        if not mask.any():
            return
        rows.append(source[mask].ravel())
        cols.append(target[mask].ravel())

    right_ok = (
        usable[:, :-1]
        & usable[:, 1:]
        & (np.max(np.abs(image_i16[:, :-1] - image_i16[:, 1:]), axis=2) <= color_tolerance)
    )
    add_edges(right_ok, pixel_ids[:, :-1], pixel_ids[:, 1:])

    down_ok = (
        usable[:-1, :]
        & usable[1:, :]
        & (np.max(np.abs(image_i16[:-1, :] - image_i16[1:, :]), axis=2) <= color_tolerance)
    )
    add_edges(down_ok, pixel_ids[:-1, :], pixel_ids[1:, :])

    if connectivity == 8:
        down_right_ok = (
            usable[:-1, :-1]
            & usable[1:, 1:]
            & (np.max(np.abs(image_i16[:-1, :-1] - image_i16[1:, 1:]), axis=2) <= color_tolerance)
        )
        add_edges(down_right_ok, pixel_ids[:-1, :-1], pixel_ids[1:, 1:])

        down_left_ok = (
            usable[:-1, 1:]
            & usable[1:, :-1]
            & (np.max(np.abs(image_i16[:-1, 1:] - image_i16[1:, :-1]), axis=2) <= color_tolerance)
        )
        add_edges(down_left_ok, pixel_ids[:-1, 1:], pixel_ids[1:, :-1])

    node_count = h * w
    if rows:
        edge_rows = np.concatenate(rows)
        edge_cols = np.concatenate(cols)
        graph = coo_matrix(
            (np.ones(len(edge_rows), dtype=np.uint8), (edge_rows, edge_cols)),
            shape=(node_count, node_count),
        )
    else:
        graph = coo_matrix((node_count, node_count), dtype=np.uint8)

    _component_count, component_labels = connected_components(
        graph,
        directed=False,
        return_labels=True,
    )

    usable_flat = usable.ravel()
    component_labels_usable = component_labels[usable_flat]
    unique_components, inverse = np.unique(component_labels_usable, return_inverse=True)
    component_count = len(unique_components)
    counts = np.bincount(inverse, minlength=component_count)

    ys, xs = np.nonzero(usable)
    pixels = image[usable].astype(np.float64)
    sum_x = np.bincount(inverse, weights=xs.astype(np.float64), minlength=component_count)
    sum_y = np.bincount(inverse, weights=ys.astype(np.float64), minlength=component_count)
    sum_r = np.bincount(inverse, weights=pixels[:, 0], minlength=component_count)
    sum_g = np.bincount(inverse, weights=pixels[:, 1], minlength=component_count)
    sum_b = np.bincount(inverse, weights=pixels[:, 2], minlength=component_count)

    keep = counts >= min_area
    if drop_border_regions:
        border_mask = np.zeros((h, w), dtype=bool)
        border_mask[0, :] = True
        border_mask[-1, :] = True
        border_mask[:, 0] = True
        border_mask[:, -1] = True
        border_components = np.unique(component_labels[np.logical_and(usable, border_mask).ravel()])
        border_positions = np.searchsorted(unique_components, border_components)
        in_range = border_positions < component_count
        border_positions = border_positions[in_range]
        border_components = border_components[in_range]
        valid_positions = border_positions[unique_components[border_positions] == border_components]
        keep[valid_positions] = False

    selected_positions = np.flatnonzero(keep)
    if max_nodes is not None and len(selected_positions) > max_nodes:
        largest_order = np.argsort(counts[selected_positions])[::-1][:max_nodes]
        selected_positions = selected_positions[largest_order]
    selected_positions = selected_positions[np.argsort(unique_components[selected_positions])]

    component_to_new_label = np.full(int(component_labels.max()) + 1, -1, dtype=np.int32)
    regions: list[Region] = []
    selected_component_ids: list[int] = []

    for new_label, position in enumerate(selected_positions):
        original_component = int(unique_components[position])
        component_to_new_label[original_component] = new_label
        area = float(counts[position])
        regions.append(
            Region(
                label_id=new_label,
                area=area,
                centroid=(float(sum_x[position] / area), float(sum_y[position] / area)),
                color=(
                    float(sum_r[position] / area),
                    float(sum_g[position] / area),
                    float(sum_b[position] / area),
                ),
                dummy=False,
            )
        )
        selected_component_ids.append(original_component)

    labels = np.full((h, w), -1, dtype=np.int32)
    labels_flat = labels.ravel()
    labels_flat[usable_flat] = component_to_new_label[component_labels_usable]

    return SegmentationResult(
        labels=labels,
        regions=regions,
        ink_mask=ink_mask,
        kept_component_ids=selected_component_ids,
    )


def segment_clustered_color_regions(
    image: np.ndarray,
    *,
    line_threshold: int,
    color_tolerance: int,
    background_threshold: int | None,
    min_area: int,
    drop_border_regions: bool,
    connectivity: int,
    max_nodes: int | None,
) -> SegmentationResult:
    """Segment by global RGB tolerance clusters, then spatial connectivity."""

    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")

    ink_mask = detect_ink_mask(image, line_threshold)
    background_mask = detect_border_background_mask(image, background_threshold)
    usable = ~(ink_mask | background_mask)
    h, w = usable.shape
    labels = np.full((h, w), -1, dtype=np.int32)

    if not usable.any():
        return SegmentationResult(labels=labels, regions=[], ink_mask=ink_mask, kept_component_ids=[])

    usable_pixels = image[usable]
    unique_colors, inverse, counts = np.unique(
        usable_pixels.reshape(-1, 3),
        axis=0,
        return_inverse=True,
        return_counts=True,
    )

    order = np.argsort(counts)[::-1]
    representatives: list[np.ndarray] = []
    color_to_cluster = np.full(len(unique_colors), -1, dtype=np.int32)

    for color_index in order:
        color = unique_colors[color_index].astype(np.int16)
        if not representatives:
            representatives.append(color)
            color_to_cluster[color_index] = 0
            continue

        reps = np.stack(representatives).astype(np.int16)
        distances = np.max(np.abs(reps - color), axis=1)
        close = np.flatnonzero(distances <= color_tolerance)
        if len(close) == 0:
            representatives.append(color)
            color_to_cluster[color_index] = len(representatives) - 1
        else:
            color_to_cluster[color_index] = int(close[np.argmin(distances[close])])

    cluster_labels = np.full((h, w), -1, dtype=np.int32)
    cluster_labels.ravel()[usable.ravel()] = color_to_cluster[inverse]

    raw_labels = np.full((h, w), -1, dtype=np.int32)
    candidate_regions: list[Region] = []
    next_component_id = 0

    for cluster_id in range(len(representatives)):
        cluster_mask = cluster_labels == cluster_id
        if not cluster_mask.any():
            continue

        component_count, local_labels, stats, centroids = cv2.connectedComponentsWithStats(
            cluster_mask.astype(np.uint8),
            connectivity=connectivity,
        )
        for local_component_id in range(1, component_count):
            area = int(stats[local_component_id, cv2.CC_STAT_AREA])
            if area < min_area:
                continue
            component_mask = local_labels == local_component_id
            if drop_border_regions and touches_border(component_mask):
                continue

            raw_labels[component_mask] = next_component_id
            pixels = image[component_mask]
            mean = pixels.mean(axis=0)
            cx, cy = centroids[local_component_id]
            candidate_regions.append(
                Region(
                    label_id=next_component_id,
                    area=float(area),
                    centroid=(float(cx), float(cy)),
                    color=(float(mean[0]), float(mean[1]), float(mean[2])),
                    dummy=False,
                )
            )
            next_component_id += 1

    candidate_regions.sort(key=lambda region: region.area, reverse=True)
    if max_nodes is not None and len(candidate_regions) > max_nodes:
        candidate_regions = candidate_regions[:max_nodes]
    candidate_regions.sort(key=lambda region: region.label_id)

    output_labels = np.full((h, w), -1, dtype=np.int32)
    regions: list[Region] = []
    selected_component_ids: list[int] = []

    for new_label, region in enumerate(candidate_regions):
        component_mask = raw_labels == region.label_id
        output_labels[component_mask] = new_label
        regions.append(
            Region(
                label_id=new_label,
                area=region.area,
                centroid=region.centroid,
                color=region.color,
                dummy=False,
            )
        )
        selected_component_ids.append(region.label_id)

    return SegmentationResult(
        labels=output_labels,
        regions=regions,
        ink_mask=ink_mask,
        kept_component_ids=selected_component_ids,
    )


def pad_regions(reference_regions: list[Region], target_regions: list[Region]) -> tuple[list[Region], list[Region]]:
    n = max(len(reference_regions), len(target_regions))

    def pad(items: list[Region]) -> list[Region]:
        padded = list(items)
        while len(padded) < n:
            padded.append(
                Region(
                    label_id=len(padded),
                    area=1.0,
                    centroid=(0.0, 0.0),
                    color=None,
                    dummy=True,
                )
            )
        return padded

    return pad(reference_regions), pad(target_regions)


def length_angle_area_cost(r1: Region, t1: Region, r2: Region, t2: Region) -> float:
    if r1.dummy or r2.dummy or t1.dummy or t2.dummy:
        return 1.0

    if r1.label_id == r2.label_id or t1.label_id == t2.label_id:
        return 0.0

    vr = np.array(r2.centroid, dtype=np.float64) - np.array(r1.centroid, dtype=np.float64)
    vt = np.array(t2.centroid, dtype=np.float64) - np.array(t1.centroid, dtype=np.float64)
    lr = float(np.linalg.norm(vr))
    lt = float(np.linalg.norm(vt))
    if lr < EPS or lt < EPS:
        return 0.0

    d_length = abs(lr - lt) / max(lr, lt, EPS)
    cosine = float(np.dot(vr, vt) / max(lr * lt, EPS))
    cosine = max(-1.0, min(1.0, cosine))
    d_angle = 0.5 * (1.0 - cosine)

    area_a = r1.area * t2.area
    area_b = r2.area * t1.area
    d_area = abs(area_a - area_b) / max(area_a, area_b, EPS)

    return float(d_length * d_angle * d_area)


def build_q_matrix(reference_regions: list[Region], target_regions: list[Region]) -> np.ndarray:
    n = len(reference_regions)
    variable_count = n * n
    q_matrix = np.zeros((variable_count, variable_count), dtype=np.float64)

    for i1 in range(n):
        for j1 in range(n):
            p = i1 * n + j1
            r1 = reference_regions[i1]
            t1 = target_regions[j1]
            for i2 in range(n):
                for j2 in range(n):
                    q = i2 * n + j2
                    q_matrix[p, q] = length_angle_area_cost(r1, t1, reference_regions[i2], target_regions[j2])

    return 0.5 * (q_matrix + q_matrix.T)


def build_assignment_constraint(n: int) -> LinearConstraint:
    """Build independent one-to-one constraints.

    The full row-and-column set has one redundant equation because the sum of
    all row sums equals the sum of all column sums. Dropping the last column
    constraint avoids numerical singularities while enforcing the same feasible
    set together with row sums and the other column sums.
    """

    variable_count = n * n
    rows: list[np.ndarray] = []

    for i in range(n):
        row = np.zeros(variable_count, dtype=np.float64)
        for j in range(n):
            row[i * n + j] = 1.0
        rows.append(row)

    for j in range(n - 1):
        row = np.zeros(variable_count, dtype=np.float64)
        for i in range(n):
            row[i * n + j] = 1.0
        rows.append(row)

    c_matrix = np.vstack(rows)
    ones = np.ones(c_matrix.shape[0], dtype=np.float64)
    return LinearConstraint(c_matrix, ones, ones)


def estimate_smallest_eigenvalue(matrix: np.ndarray, exact_limit: int) -> float:
    if matrix.shape[0] <= exact_limit:
        return float(np.linalg.eigvalsh(matrix)[0])
    value = eigsh(matrix, k=1, which="SA", return_eigenvectors=False, tol=1e-5)[0]
    return float(value)


def solve_relaxed_qp(
    q_matrix: np.ndarray,
    n: int,
    *,
    exact_eig_limit: int,
    maxiter: int,
    ftol: float,
) -> SolveResult:
    lambda_min = estimate_smallest_eigenvalue(q_matrix, exact_eig_limit)
    h_matrix = q_matrix - lambda_min * np.eye(q_matrix.shape[0], dtype=np.float64)
    h_matrix = 0.5 * (h_matrix + h_matrix.T)
    linear = np.full(q_matrix.shape[0], lambda_min, dtype=np.float64)

    def objective(x: np.ndarray) -> float:
        return float(x @ h_matrix @ x + linear @ x)

    def gradient(x: np.ndarray) -> np.ndarray:
        return 2.0 * (h_matrix @ x) + linear

    x0 = np.full(n * n, 1.0 / n, dtype=np.float64)
    bounds = Bounds(np.zeros(n * n), np.ones(n * n))
    constraints = [build_assignment_constraint(n)]

    result = minimize(
        objective,
        x0,
        method="SLSQP",
        jac=gradient,
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": maxiter, "ftol": ftol, "disp": False},
    )

    x_cont = np.clip(result.x.reshape(n, n), 0.0, 1.0)
    row_ind, col_ind = linear_sum_assignment(-x_cont)
    x_bin = np.zeros_like(x_cont)
    x_bin[row_ind, col_ind] = 1.0

    return SolveResult(
        x_continuous=x_cont,
        x_binary=x_bin,
        lambda_min=lambda_min,
        objective=float(result.fun),
        success=bool(result.success),
        message=str(result.message),
        iterations=int(getattr(result, "nit", -1)),
    )


def solve_linear_assignment(
    reference_regions: list[Region],
    target_regions: list[Region],
    reference_shape: tuple[int, int],
    target_shape: tuple[int, int],
) -> SolveResult:
    """Fast one-to-one matching for many small regions.

    This is not the paper's quadratic objective. It is a practical fallback for
    inspecting fine regions when the dense QP is too large.
    """

    n = len(reference_regions)
    ref_h, ref_w = reference_shape
    target_h, target_w = target_shape
    ref_total_area = sum(region.area for region in reference_regions if not region.dummy)
    target_total_area = sum(region.area for region in target_regions if not region.dummy)
    cost = np.zeros((n, n), dtype=np.float64)

    for i, reference_region in enumerate(reference_regions):
        for j, target_region in enumerate(target_regions):
            if reference_region.dummy and target_region.dummy:
                cost[i, j] = 0.0
                continue
            if reference_region.dummy or target_region.dummy:
                cost[i, j] = 2.0
                continue

            rx = reference_region.centroid[0] / max(ref_w, 1)
            ry = reference_region.centroid[1] / max(ref_h, 1)
            tx = target_region.centroid[0] / max(target_w, 1)
            ty = target_region.centroid[1] / max(target_h, 1)
            spatial_cost = float(np.linalg.norm(np.array([rx - tx, ry - ty])) / np.sqrt(2.0))

            ref_area = reference_region.area / max(ref_total_area, EPS)
            target_area = target_region.area / max(target_total_area, EPS)
            area_cost = min(abs(np.log(max(ref_area, EPS) / max(target_area, EPS))) / 4.0, 1.0)

            cost[i, j] = 0.8 * spatial_cost + 0.2 * area_cost

    row_ind, col_ind = linear_sum_assignment(cost)
    x_bin = np.zeros_like(cost)
    x_bin[row_ind, col_ind] = 1.0

    return SolveResult(
        x_continuous=x_bin.copy(),
        x_binary=x_bin,
        lambda_min=None,
        objective=float(cost[row_ind, col_ind].sum()),
        success=True,
        message="Linear Hungarian assignment",
        iterations=0,
    )


def import_torch():
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "The GPU solver requires PyTorch. Install it in the active "
            "environment before using --solver qp-gpu-fw."
        ) from exc
    return torch


def build_q_matrix_torch(
    reference_regions: list[Region],
    target_regions: list[Region],
    *,
    device: str,
    dtype_name: str,
    block_size: int,
) -> object:
    torch = import_torch()
    dtype = torch.float32 if dtype_name == "float32" else torch.float64
    n = len(reference_regions)
    variable_count = n * n

    ref_centroids = torch.tensor(
        [region.centroid for region in reference_regions],
        device=device,
        dtype=dtype,
    )
    target_centroids = torch.tensor(
        [region.centroid for region in target_regions],
        device=device,
        dtype=dtype,
    )
    ref_areas = torch.tensor(
        [region.area for region in reference_regions],
        device=device,
        dtype=dtype,
    )
    target_areas = torch.tensor(
        [region.area for region in target_regions],
        device=device,
        dtype=dtype,
    )
    ref_dummy = torch.tensor(
        [region.dummy for region in reference_regions],
        device=device,
        dtype=torch.bool,
    )
    target_dummy = torch.tensor(
        [region.dummy for region in target_regions],
        device=device,
        dtype=torch.bool,
    )

    assignment_ref = torch.arange(n, device=device).repeat_interleave(n)
    assignment_target = torch.arange(n, device=device).repeat(n)
    q_ref = assignment_ref
    q_target = assignment_target

    q_matrix = torch.empty(
        (variable_count, variable_count),
        device=device,
        dtype=dtype,
    )
    eps = torch.tensor(EPS, device=device, dtype=dtype)
    bytes_per_value = torch.empty((), dtype=dtype).element_size()
    q_gib = variable_count * variable_count * bytes_per_value / (1024**3)
    total_blocks = (variable_count + block_size - 1) // block_size
    progress_stride = max(1, total_blocks // 10)
    print(
        f"Building dense Q on {device}: {variable_count} x {variable_count} "
        f"({q_gib:.2f} GiB, {total_blocks} blocks)",
        flush=True,
    )

    for block_index, start in enumerate(range(0, variable_count, block_size), start=1):
        end = min(start + block_size, variable_count)
        p_ref = assignment_ref[start:end]
        p_target = assignment_target[start:end]

        vr = ref_centroids[q_ref].unsqueeze(0) - ref_centroids[p_ref].unsqueeze(1)
        vt = target_centroids[q_target].unsqueeze(0) - target_centroids[p_target].unsqueeze(1)
        lr = torch.linalg.norm(vr, dim=2)
        lt = torch.linalg.norm(vt, dim=2)

        d_length = torch.abs(lr - lt) / torch.maximum(torch.maximum(lr, lt), eps)
        cosine = (vr * vt).sum(dim=2) / torch.maximum(lr * lt, eps)
        cosine = torch.clamp(cosine, -1.0, 1.0)
        d_angle = 0.5 * (1.0 - cosine)

        area_a = ref_areas[p_ref].unsqueeze(1) * target_areas[q_target].unsqueeze(0)
        area_b = ref_areas[q_ref].unsqueeze(0) * target_areas[p_target].unsqueeze(1)
        d_area = torch.abs(area_a - area_b) / torch.maximum(
            torch.maximum(area_a, area_b),
            eps,
        )

        cost = d_length * d_angle * d_area
        same_region = (p_ref.unsqueeze(1) == q_ref.unsqueeze(0)) | (
            p_target.unsqueeze(1) == q_target.unsqueeze(0)
        )
        dummy_region = (
            ref_dummy[p_ref].unsqueeze(1)
            | target_dummy[p_target].unsqueeze(1)
            | ref_dummy[q_ref].unsqueeze(0)
            | target_dummy[q_target].unsqueeze(0)
        )
        cost = torch.where(same_region, torch.zeros_like(cost), cost)
        cost = torch.where(dummy_region, torch.ones_like(cost), cost)
        q_matrix[start:end] = torch.nan_to_num(cost, nan=0.0, posinf=1.0, neginf=0.0)
        if block_index == 1 or block_index == total_blocks or block_index % progress_stride == 0:
            print(f"Built Q block {block_index}/{total_blocks}", flush=True)

    return q_matrix


def estimate_smallest_eigenvalue_torch(
    q_matrix: object,
    *,
    niter: int,
    tol: float,
) -> float:
    torch = import_torch()
    initial = torch.randn(
        q_matrix.shape[0],
        1,
        device=q_matrix.device,
        dtype=q_matrix.dtype,
    )
    values, _vectors = torch.lobpcg(
        q_matrix,
        k=1,
        B=None,
        X=initial,
        niter=niter,
        tol=tol,
        largest=False,
    )
    return float(values[0].detach().cpu().item())


def solve_gpu_frank_wolfe_qp(
    q_matrix: object,
    n: int,
    *,
    convexify: bool,
    eig_iters: int,
    eig_tol: float,
    fw_iters: int,
    fw_tol: float,
    log_every: int,
) -> SolveResult:
    torch = import_torch()
    variable_count = n * n
    lambda_min = 0.0

    if convexify:
        print("Estimating smallest eigenvalue on GPU...", flush=True)
        lambda_min = estimate_smallest_eigenvalue_torch(
            q_matrix,
            niter=eig_iters,
            tol=eig_tol,
        )
        print(f"Estimated lambda_min: {lambda_min:.6g}", flush=True)

    x = torch.full(
        (variable_count,),
        1.0 / n,
        device=q_matrix.device,
        dtype=q_matrix.dtype,
    )
    qx = q_matrix @ x
    objective = float((x @ qx).detach().cpu().item())
    last_gap = float("inf")
    completed_iterations = 0

    for iteration in range(1, fw_iters + 1):
        hx = qx - lambda_min * x
        grad = 2.0 * hx
        grad_cpu = grad.reshape(n, n).detach().cpu().numpy()
        row_ind, col_ind = linear_sum_assignment(grad_cpu)

        s = torch.zeros_like(x)
        s_indices = torch.as_tensor(
            row_ind * n + col_ind,
            device=q_matrix.device,
            dtype=torch.long,
        )
        s[s_indices] = 1.0
        d = s - x
        gap = float((grad @ (x - s)).detach().cpu().item())
        last_gap = gap
        completed_iterations = iteration

        if gap <= fw_tol:
            break

        qd = q_matrix @ d
        hd = qd - lambda_min * d
        d_ad = float((d @ hd).detach().cpu().item())
        d_ax = float((d @ hx).detach().cpu().item())

        if d_ad > EPS:
            alpha = max(0.0, min(1.0, -d_ax / d_ad))
        else:
            alpha = 1.0

        if alpha <= 0.0:
            break

        x = x + alpha * d
        qx = qx + alpha * qd
        objective = float((x @ qx).detach().cpu().item())

        if log_every > 0 and (iteration == 1 or iteration % log_every == 0):
            print(
                f"FW iter {iteration}: objective={objective:.6g}, "
                f"gap={gap:.6g}, alpha={alpha:.4g}",
                flush=True,
            )

    x_cont = x.reshape(n, n).detach().cpu().numpy()
    row_ind, col_ind = linear_sum_assignment(-x_cont)
    x_bin = np.zeros_like(x_cont)
    x_bin[row_ind, col_ind] = 1.0

    return SolveResult(
        x_continuous=x_cont,
        x_binary=x_bin,
        lambda_min=lambda_min if convexify else None,
        objective=objective,
        success=True,
        message=f"GPU Frank-Wolfe QP, final gap={last_gap:.6g}",
        iterations=completed_iterations,
    )


def apply_color_transfer(
    target: np.ndarray,
    target_segmentation: SegmentationResult,
    reference_regions: list[Region],
    target_regions: list[Region],
    assignment: np.ndarray,
    *,
    alpha: float,
) -> tuple[np.ndarray, list[dict[str, object]]]:
    output = target.astype(np.float64).copy()
    matches: list[dict[str, object]] = []

    for target_index, target_region in enumerate(target_regions):
        if target_region.dummy:
            continue
        source_candidates = np.where(assignment[:, target_index] > 0.5)[0]
        if len(source_candidates) == 0:
            continue
        source_index = int(source_candidates[0])
        source_region = reference_regions[source_index]
        target_mask = target_segmentation.labels == target_region.label_id

        match: dict[str, object] = {
            "target_region": target_region.label_id,
            "target_area": target_region.area,
            "target_centroid": target_region.centroid,
            "reference_region": None,
            "reference_area": None,
            "reference_centroid": None,
            "color": None,
            "colored": False,
        }

        if not source_region.dummy and source_region.color is not None:
            color = np.array(source_region.color, dtype=np.float64)
            output[target_mask] = (1.0 - alpha) * output[target_mask] + alpha * color
            match.update(
                {
                    "reference_region": source_region.label_id,
                    "reference_area": source_region.area,
                    "reference_centroid": source_region.centroid,
                    "color": [round(float(c), 3) for c in source_region.color],
                    "colored": True,
                }
            )
        matches.append(match)

    return np.clip(output, 0, 255).astype(np.uint8), matches


def label_visualization(labels: np.ndarray) -> np.ndarray:
    h, w = labels.shape
    output = np.zeros((h, w, 3), dtype=np.uint8)
    output[:] = (25, 25, 25)
    max_label = int(labels.max())
    if max_label < 0:
        return output
    rng = np.random.default_rng(12345)
    colors = rng.integers(45, 235, size=(max_label + 1, 3), dtype=np.uint8)
    for label_id in range(max_label + 1):
        output[labels == label_id] = colors[label_id]
    return output


def write_debug_outputs(
    debug_dir: Path,
    reference_segmentation: SegmentationResult,
    target_segmentation: SegmentationResult,
    solve: SolveResult,
    metadata: dict[str, object],
) -> None:
    debug_dir.mkdir(parents=True, exist_ok=True)
    save_rgb(debug_dir / "reference_labels.png", label_visualization(reference_segmentation.labels))
    save_rgb(debug_dir / "target_labels.png", label_visualization(target_segmentation.labels))

    x_cont_image = np.clip(solve.x_continuous * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(x_cont_image, mode="L").save(debug_dir / "relaxed_assignment.png")
    x_bin_image = np.clip(solve.x_binary * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(x_bin_image, mode="L").save(debug_dir / "binary_assignment.png")

    with (debug_dir / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)


def run_colorization(args: argparse.Namespace) -> int:
    reference_path = Path(args.reference)
    target_path = Path(args.target)
    output_path = Path(args.output)

    reference = read_rgb(reference_path)
    target = read_rgb(target_path)
    max_nodes = resolve_max_nodes(args.max_nodes)
    reference_min_area = args.reference_min_area if args.reference_min_area is not None else args.min_area
    target_min_area = args.target_min_area if args.target_min_area is not None else args.min_area

    if args.reference_region_mode == "color":
        reference_segmentation = segment_color_regions(
            reference,
            line_threshold=args.reference_line_threshold,
            color_bin_size=args.reference_color_bin_size,
            color_tolerance=args.reference_color_tolerance,
            background_threshold=args.reference_background_threshold,
            min_area=reference_min_area,
            drop_border_regions=not args.keep_border_regions,
            connectivity=args.connectivity,
            max_nodes=max_nodes,
        )
    else:
        reference_segmentation = segment_regions(
            reference,
            line_threshold=args.reference_line_threshold,
            min_area=reference_min_area,
            drop_border_regions=not args.keep_border_regions,
            connectivity=args.connectivity,
            max_nodes=max_nodes,
            compute_colors=True,
            color_statistic=args.reference_color_statistic,
            dominant_color_line_threshold=args.dominant_color_line_threshold,
            dominant_color_bin_size=args.dominant_color_bin_size,
        )
    target_segmentation = segment_regions(
        target,
        line_threshold=args.target_line_threshold,
        min_area=target_min_area,
        drop_border_regions=not args.keep_border_regions,
        connectivity=args.connectivity,
        max_nodes=max_nodes,
        compute_colors=False,
    )

    if not reference_segmentation.regions:
        raise RuntimeError("No reference regions found. Try lowering --min-area or using --keep-border-regions.")
    if not target_segmentation.regions:
        raise RuntimeError("No target regions found. Try lowering --min-area or using --keep-border-regions.")

    reference_regions, target_regions = pad_regions(reference_segmentation.regions, target_segmentation.regions)
    n = len(reference_regions)

    if args.solver == "qp":
        if n > args.max_qp_nodes:
            raise RuntimeError(
                f"QP node count {n} is too large for dense Q construction. "
                f"Use --solver linear, increase --min-area, set --max-nodes, "
                f"or raise --max-qp-nodes if you really want to try it."
            )
        q_matrix = build_q_matrix(reference_regions, target_regions)
        solve = solve_relaxed_qp(
            q_matrix,
            n,
            exact_eig_limit=args.exact_eig_limit,
            maxiter=args.maxiter,
            ftol=args.ftol,
        )
    elif args.solver == "qp-gpu-fw":
        q_matrix_gpu = build_q_matrix_torch(
            reference_regions,
            target_regions,
            device=args.gpu_device,
            dtype_name=args.gpu_dtype,
            block_size=args.gpu_q_block_size,
        )
        solve = solve_gpu_frank_wolfe_qp(
            q_matrix_gpu,
            n,
            convexify=args.gpu_convexify,
            eig_iters=args.gpu_eig_iters,
            eig_tol=args.gpu_eig_tol,
            fw_iters=args.fw_iters,
            fw_tol=args.fw_tol,
            log_every=args.fw_log_every,
        )
    else:
        solve = solve_linear_assignment(
            reference_regions,
            target_regions,
            reference.shape[:2],
            target.shape[:2],
        )

    output, matches = apply_color_transfer(
        target,
        target_segmentation,
        reference_regions,
        target_regions,
        solve.x_binary,
        alpha=args.alpha,
    )
    save_rgb(output_path, output)

    metadata: dict[str, object] = {
        "paper": "Sato et al. 2014, Reference-based manga colorization by graph correspondence using quadratic programming",
        "reference": str(reference_path),
        "target": str(target_path),
        "output": str(output_path),
        "reference_region_count": len(reference_segmentation.regions),
        "target_region_count": len(target_segmentation.regions),
        "reference_region_mode": args.reference_region_mode,
        "reference_color_bin_size": args.reference_color_bin_size,
        "reference_color_tolerance": args.reference_color_tolerance,
        "reference_background_threshold": args.reference_background_threshold,
        "reference_color_statistic": args.reference_color_statistic,
        "dominant_color_line_threshold": args.dominant_color_line_threshold,
        "dominant_color_bin_size": args.dominant_color_bin_size,
        "min_area": args.min_area,
        "reference_min_area": reference_min_area,
        "target_min_area": target_min_area,
        "padded_node_count": n,
        "solver": args.solver,
        "gpu_device": args.gpu_device if args.solver == "qp-gpu-fw" else None,
        "gpu_dtype": args.gpu_dtype if args.solver == "qp-gpu-fw" else None,
        "gpu_convexify": args.gpu_convexify if args.solver == "qp-gpu-fw" else None,
        "lambda_min": solve.lambda_min,
        "objective": solve.objective,
        "solver_success": solve.success,
        "solver_message": solve.message,
        "solver_iterations": solve.iterations,
        "matches": matches,
    }

    if args.debug_dir:
        write_debug_outputs(
            Path(args.debug_dir),
            reference_segmentation,
            target_segmentation,
            solve,
            metadata,
        )

    print(f"Saved colorized image: {output_path}")
    print(f"Reference regions: {len(reference_segmentation.regions)}")
    print(f"Target regions: {len(target_segmentation.regions)}")
    print(f"Padded nodes: {n}")
    print(f"Solver: {args.solver}")
    print(f"Solver success: {solve.success} ({solve.message})")
    if args.debug_dir:
        print(f"Saved debug outputs: {args.debug_dir}")

    return 0 if solve.success else 2


def draw_shape(
    draw: ImageDraw.ImageDraw,
    shape: str,
    box: tuple[int, int, int, int],
    fill: tuple[int, int, int] | str,
) -> None:
    if shape == "ellipse":
        draw.ellipse(box, fill=fill, outline=(0, 0, 0), width=4)
    elif shape == "rectangle":
        draw.rectangle(box, fill=fill, outline=(0, 0, 0), width=4)
    else:
        raise ValueError(f"Unknown shape: {shape}")


def make_demo_images(directory: Path) -> tuple[Path, Path, Path, Path]:
    directory.mkdir(parents=True, exist_ok=True)

    reference = Image.new("RGB", (180, 180), "white")
    ref_draw = ImageDraw.Draw(reference)
    draw_shape(ref_draw, "ellipse", (62, 24, 118, 80), (102, 63, 40))
    draw_shape(ref_draw, "ellipse", (68, 48, 112, 92), (242, 196, 158))
    draw_shape(ref_draw, "rectangle", (56, 94, 124, 150), (63, 120, 203))
    draw_shape(ref_draw, "rectangle", (34, 96, 54, 142), (242, 196, 158))
    draw_shape(ref_draw, "rectangle", (126, 96, 146, 142), (242, 196, 158))

    target = Image.new("RGB", (180, 180), "white")
    target_draw = ImageDraw.Draw(target)
    draw_shape(target_draw, "ellipse", (72, 20, 128, 76), "white")
    draw_shape(target_draw, "ellipse", (78, 44, 122, 88), "white")
    draw_shape(target_draw, "rectangle", (66, 94, 134, 150), "white")
    draw_shape(target_draw, "rectangle", (42, 100, 62, 146), "white")
    draw_shape(target_draw, "rectangle", (136, 90, 156, 136), "white")

    reference_path = directory / "demo_reference.png"
    target_path = directory / "demo_target.png"
    output_path = directory / "demo_output.png"
    debug_dir = directory / "debug"
    reference.save(reference_path)
    target.save(target_path)
    return reference_path, target_path, output_path, debug_dir


def run_demo(args: argparse.Namespace) -> int:
    reference_path, target_path, output_path, debug_dir = make_demo_images(Path(args.make_demo))
    demo_args = argparse.Namespace(
        reference=str(reference_path),
        target=str(target_path),
        output=str(output_path),
        debug_dir=str(debug_dir),
        reference_line_threshold=args.reference_line_threshold,
        target_line_threshold=args.target_line_threshold,
        min_area=args.min_area,
        reference_min_area=args.reference_min_area,
        target_min_area=args.target_min_area,
        keep_border_regions=args.keep_border_regions,
        connectivity=args.connectivity,
        max_nodes=args.max_nodes,
        solver=args.solver,
        max_qp_nodes=args.max_qp_nodes,
        gpu_device=args.gpu_device,
        gpu_dtype=args.gpu_dtype,
        gpu_q_block_size=args.gpu_q_block_size,
        gpu_convexify=args.gpu_convexify,
        gpu_eig_iters=args.gpu_eig_iters,
        gpu_eig_tol=args.gpu_eig_tol,
        fw_iters=args.fw_iters,
        fw_tol=args.fw_tol,
        fw_log_every=args.fw_log_every,
        exact_eig_limit=args.exact_eig_limit,
        maxiter=args.maxiter,
        ftol=args.ftol,
        alpha=args.alpha,
        reference_region_mode=args.reference_region_mode,
        reference_color_bin_size=args.reference_color_bin_size,
        reference_color_tolerance=args.reference_color_tolerance,
        reference_background_threshold=args.reference_background_threshold,
        reference_color_statistic=args.reference_color_statistic,
        dominant_color_line_threshold=args.dominant_color_line_threshold,
        dominant_color_bin_size=args.dominant_color_bin_size,
    )
    return run_colorization(demo_args)


def parse_args(argv: Iterable[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reproduce the graph-correspondence quadratic-programming manga colorization pipeline."
    )
    parser.add_argument("--reference", help="Colored reference manga image.")
    parser.add_argument("--target", help="Monochrome target manga image.")
    parser.add_argument("--output", help="Path for the colorized target image.")
    parser.add_argument("--debug-dir", help="Optional directory for labels, assignment matrices, and metadata.")
    parser.add_argument("--make-demo", help="Create and colorize a synthetic demo in this directory.")
    parser.add_argument("--reference-line-threshold", type=int, default=50, help="Near-black threshold for reference ink.")
    parser.add_argument("--target-line-threshold", type=int, default=80, help="Near-black threshold for target ink.")
    parser.add_argument(
        "--reference-region-mode",
        choices=("color", "line"),
        default="line",
        help="Use connected color blocks for the reference, or old line-bounded regions.",
    )
    parser.add_argument(
        "--reference-color-bin-size",
        type=int,
        default=1,
        help="RGB bin size for reference color blocks. 1 means exact RGB equality.",
    )
    parser.add_argument(
        "--reference-color-tolerance",
        type=int,
        default=0,
        help="Per-channel flood-fill tolerance for reference color blocks. 0 means exact/quantized mode.",
    )
    parser.add_argument(
        "--reference-background-threshold",
        type=int,
        default=245,
        help="Remove near-white reference background connected to the image border. Use -1 to disable.",
    )
    parser.add_argument(
        "--reference-color-statistic",
        choices=("mean", "dominant"),
        default="dominant",
        help="Color transferred from each reference region.",
    )
    parser.add_argument(
        "--dominant-color-line-threshold",
        type=int,
        default=120,
        help="Ignore pixels at or below this near-black threshold when computing dominant region colors. Use -1 to disable.",
    )
    parser.add_argument(
        "--dominant-color-bin-size",
        type=int,
        default=8,
        help="RGB bin size for robust dominant color extraction.",
    )
    parser.add_argument(
        "--min-area",
        type=int,
        default=1,
        help="Discard segmented regions smaller than this many pixels. 1 keeps even single-pixel regions.",
    )
    parser.add_argument(
        "--reference-min-area",
        type=int,
        default=None,
        help="Reference-only minimum region area. Defaults to --min-area.",
    )
    parser.add_argument(
        "--target-min-area",
        type=int,
        default=None,
        help="Target-only minimum region area. Defaults to --min-area.",
    )
    parser.add_argument(
        "--keep-border-regions",
        action="store_true",
        help="Keep connected components touching the image border. Default drops them as background.",
    )
    parser.add_argument("--connectivity", type=int, choices=(4, 8), default=4, help="Connected-component connectivity.")
    parser.add_argument(
        "--max-nodes",
        type=int,
        default=60,
        help="Keep at most this many largest regions per image. Use 0 for no cap.",
    )
    parser.add_argument(
        "--solver",
        choices=("qp", "linear", "qp-gpu-fw"),
        default="qp",
        help="Use CPU relaxed QP, fast linear matching, or GPU Frank-Wolfe full-Q matching.",
    )
    parser.add_argument(
        "--max-qp-nodes",
        type=int,
        default=35,
        help="Refuse dense QP above this padded node count.",
    )
    parser.add_argument("--gpu-device", default="cuda:0", help="PyTorch device for --solver qp-gpu-fw.")
    parser.add_argument(
        "--gpu-dtype",
        choices=("float32", "float64"),
        default="float32",
        help="Dense Q dtype for --solver qp-gpu-fw.",
    )
    parser.add_argument(
        "--gpu-q-block-size",
        type=int,
        default=256,
        help="Rows per block when building dense Q on GPU.",
    )
    parser.add_argument(
        "--gpu-convexify",
        action="store_true",
        help="Estimate the smallest eigenvalue and apply the paper's diagonal shift.",
    )
    parser.add_argument(
        "--gpu-eig-iters",
        type=int,
        default=80,
        help="LOBPCG iterations for --gpu-convexify.",
    )
    parser.add_argument(
        "--gpu-eig-tol",
        type=float,
        default=1e-4,
        help="LOBPCG tolerance for --gpu-convexify.",
    )
    parser.add_argument(
        "--fw-iters",
        type=int,
        default=200,
        help="Frank-Wolfe iterations for --solver qp-gpu-fw.",
    )
    parser.add_argument(
        "--fw-tol",
        type=float,
        default=1e-4,
        help="Frank-Wolfe dual-gap stopping tolerance.",
    )
    parser.add_argument(
        "--fw-log-every",
        type=int,
        default=10,
        help="Print GPU Frank-Wolfe progress every this many iterations. Use 0 to disable.",
    )
    parser.add_argument(
        "--exact-eig-limit",
        type=int,
        default=900,
        help="Use exact eigendecomposition up to this variable count; estimate above it.",
    )
    parser.add_argument("--maxiter", type=int, default=500, help="Maximum SLSQP iterations for the relaxed QP.")
    parser.add_argument("--ftol", type=float, default=1e-8, help="SLSQP objective tolerance.")
    parser.add_argument("--alpha", type=float, default=1.0, help="Color transfer alpha in [0, 1].")

    args = parser.parse_args(list(argv))
    if not 0.0 <= args.alpha <= 1.0:
        parser.error("--alpha must be in [0, 1]")
    if args.reference_color_bin_size <= 0:
        parser.error("--reference-color-bin-size must be positive")
    if args.reference_color_tolerance < 0:
        parser.error("--reference-color-tolerance must be non-negative")
    if args.reference_background_threshold > 255:
        parser.error("--reference-background-threshold must be <= 255, or -1 to disable")
    if args.dominant_color_line_threshold > 255:
        parser.error("--dominant-color-line-threshold must be <= 255, or -1 to disable")
    if args.dominant_color_bin_size <= 0:
        parser.error("--dominant-color-bin-size must be positive")
    if args.min_area <= 0:
        parser.error("--min-area must be positive")
    if args.reference_min_area is not None and args.reference_min_area <= 0:
        parser.error("--reference-min-area must be positive")
    if args.target_min_area is not None and args.target_min_area <= 0:
        parser.error("--target-min-area must be positive")
    if args.max_qp_nodes <= 0:
        parser.error("--max-qp-nodes must be positive")
    if args.gpu_q_block_size <= 0:
        parser.error("--gpu-q-block-size must be positive")
    if args.gpu_eig_iters <= 0:
        parser.error("--gpu-eig-iters must be positive")
    if args.fw_iters <= 0:
        parser.error("--fw-iters must be positive")

    if args.make_demo:
        return args

    missing = [name for name in ("reference", "target", "output") if getattr(args, name) is None]
    if missing:
        parser.error("Either pass --make-demo, or pass --reference, --target, and --output.")
    return args


def main(argv: Iterable[str] = sys.argv[1:]) -> int:
    args = parse_args(argv)
    if args.make_demo:
        return run_demo(args)
    return run_colorization(args)


if __name__ == "__main__":
    raise SystemExit(main())
