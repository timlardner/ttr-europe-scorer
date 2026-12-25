"""Digital representation, registration, and scoring graph for Ticket to Ride: Europe."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import json
import os
from typing import Dict, Iterable, List, Optional, Set, Tuple
import cv2
import numpy as np

DEFAULT_ASSETS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")


@dataclass(frozen=True)
class SlotGeometry:
    index: int
    x: float
    y: float
    u: float
    v: float
    angle_deg: float
    length_px: float
    width_px: float
    ref_rgb: Tuple[float, float, float]
    ref_lab: Tuple[float, float, float]
    ref_edge_density: float


@dataclass(frozen=True)
class RouteSpec:
    id: str
    city_a: str
    city_b: str
    length: int
    points: int
    color: str
    type: str
    is_tunnel: bool
    locomotives: int
    double_route_group: Optional[str]
    slots: Tuple[SlotGeometry, ...]


class EuropeBoardModel:
    """Canonical 1510x1000 digital representation of Ticket to Ride: Europe."""

    def __init__(self, assets_dir: str = DEFAULT_ASSETS_DIR):
        self.assets_dir = assets_dir
        with open(os.path.join(assets_dir, "europe_board.json"), "r", encoding="utf-8") as f:
            self.data = json.load(f)

        self.width: int = self.data["canonical_resolution"]["width"]
        self.height: int = self.data["canonical_resolution"]["height"]
        self.cities: Dict[str, dict] = {c["id"]: c for c in self.data["cities"]}
        self.tickets: List[dict] = self.data["destination_tickets"]
        self.track_color_profiles: Dict[str, dict] = self.data["track_color_profiles"]
        self.calibration_anchors: List[dict] = self.data["calibration_anchors"]

        self.routes: Dict[str, RouteSpec] = {}
        self.adj: Dict[str, List[RouteSpec]] = {cid: [] for cid in self.cities}
        for r in self.data["routes"]:
            slots = tuple(
                SlotGeometry(
                    index=s["index"],
                    x=s["x"],
                    y=s["y"],
                    u=s["u"],
                    v=s["v"],
                    angle_deg=s["angle_deg"],
                    length_px=s["length_px"],
                    width_px=s["width_px"],
                    ref_rgb=tuple(s["ref_rgb"]),
                    ref_lab=tuple(s["ref_lab"]),
                    ref_edge_density=s["ref_edge_density"],
                )
                for s in r["slots"]
            )
            spec = RouteSpec(
                id=r["id"],
                city_a=r["city_a"],
                city_b=r["city_b"],
                length=r["length"],
                points=r["points"],
                color=r["color"],
                type=r["type"],
                is_tunnel=r["is_tunnel"],
                locomotives=r["locomotives"],
                double_route_group=r["double_route_group"],
                slots=slots,
            )
            self.routes[spec.id] = spec
            self.adj[spec.city_a].append(spec)
            self.adj[spec.city_b].append(spec)

        self.canonical_bgr = cv2.imread(os.path.join(assets_dir, "canonical_board_graded.png"))
        self.deglared_bgr = cv2.imread(os.path.join(assets_dir, "canonical_board_deglared.png"))
        params_path = os.path.join(assets_dir, "color_grading_params.npz")
        self.W_poly = np.load(params_path)["W_poly"] if os.path.exists(params_path) else None
        self._sift = None
        self._tilt_bank = None

    def _ensure_registration_bank(self) -> None:
        if self._tilt_bank is not None:
            return
        self._sift = cv2.SIFT_create(nfeatures=6000)
        # Match against ungraded de-glared reference (closer to raw indoor camera contrast)
        ref_gray = cv2.cvtColor(self.deglared_bgr, cv2.COLOR_BGR2GRAY)
        h, w = ref_gray.shape
        self._tilt_bank = []
        for tilt in (1.0, 1.7, 2.4):
            t_img = cv2.resize(ref_gray, (w, int(h / tilt)), interpolation=cv2.INTER_AREA)
            kp, des = self._sift.detectAndCompute(t_img, None)
            pts = np.array([[p.pt[0], p.pt[1] * tilt] for p in kp], dtype=np.float32)
            self._tilt_bank.append((tilt, pts, des))

    def register_frame(self, frame_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, int]:
        """Register an arbitrary camera frame onto the 1510x1000 canonical board via Affine-SIFT."""
        self._ensure_registration_bank()
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        kp, des = self._sift.detectAndCompute(gray, None)
        flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=80))

        best_inliers = 0
        best_H = None
        for _, ref_pts, ref_des in self._tilt_bank:
            matches = flann.knnMatch(des, ref_des, k=2)
            good = [m for m, n in matches if m.distance < 0.76 * n.distance]
            if len(good) < 12:
                continue
            src = np.float32([kp[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
            dst = np.float32([ref_pts[m.trainIdx] for m in good]).reshape(-1, 1, 2)
            H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
            inliers = int(mask.sum()) if mask is not None else 0
            if inliers > best_inliers:
                best_inliers = inliers
                best_H = H

        if best_H is None:
            raise RuntimeError("Failed to register board in frame")
        warped = cv2.warpPerspective(frame_bgr, best_H, (self.width, self.height), flags=cv2.INTER_CUBIC)
        return warped, best_H, best_inliers

    def color_grade_warped(self, warped_bgr: np.ndarray) -> np.ndarray:
        """Apply board-calibrated white-balance + polynomial studio color grading."""
        # First normalize exposure against uncovered ocean/parchment calibration anchors
        f_bgr = warped_bgr.astype(np.float32)
        ref_deglared = self.deglared_bgr.astype(np.float32)
        ratios = []
        for anc in self.calibration_anchors:
            x, y, w, h = anc["x"], anc["y"], anc["width"], anc["height"]
            patch_cur = f_bgr[y - h // 2 : y + h // 2, x - w // 2 : x + w // 2]
            patch_ref = ref_deglared[y - h // 2 : y + h // 2, x - w // 2 : x + w // 2]
            if patch_cur.mean() > 20:
                ratios.append(np.median(patch_ref, axis=(0, 1)) / np.maximum(np.median(patch_cur, axis=(0, 1)), 1.0))
        if ratios:
            wb_gain = np.clip(np.median(np.array(ratios), axis=0), 0.7, 1.45)
            f_bgr = np.clip(f_bgr * wb_gain, 0.0, 255.0)

        if self.W_poly is None:
            return f_bgr.astype(np.uint8)
        norm = f_bgr / 255.0
        b, g, r = norm[..., 0], norm[..., 1], norm[..., 2]
        phi = np.stack([np.ones_like(b), b, g, r, b * b, g * g, r * r, b * g, b * r, g * r], axis=-1)
        graded = np.clip(phi @ self.W_poly, 0.0, 1.0)
        return (graded * 255.0).astype(np.uint8)

    @staticmethod
    def extract_slot_patch(
        canonical_img: np.ndarray, slot: SlotGeometry, length: int = 38, width: int = 11
    ) -> np.ndarray:
        M = cv2.getRotationMatrix2D((slot.x, slot.y), slot.angle_deg, 1.0)
        M[0, 2] += length / 2.0 - slot.x
        M[1, 2] += width / 2.0 - slot.y
        return cv2.warpAffine(canonical_img, M, (length, width), flags=cv2.INTER_LINEAR)

    def longest_continuous_path(self, claimed_route_ids: Iterable[str]) -> Tuple[int, List[str]]:
        """Compute exact European Express longest continuous path (edges cannot repeat; cities may)."""
        owned: Set[str] = set(claimed_route_ids)
        if not owned:
            return 0, []

        sub_adj: Dict[str, List[Tuple[str, RouteSpec]]] = {}
        for rid in owned:
            r = self.routes[rid]
            sub_adj.setdefault(r.city_a, []).append((r.city_b, r))
            sub_adj.setdefault(r.city_b, []).append((r.city_a, r))

        best_len = 0
        best_edges: List[str] = []

        def dfs(city: str, cur_len: int, used: Set[str], path: List[str]) -> None:
            nonlocal best_len, best_edges
            if cur_len > best_len:
                best_len = cur_len
                best_edges = list(path)
            for nxt, r in sub_adj.get(city, ()):
                if r.id not in used:
                    used.add(r.id)
                    path.append(r.id)
                    dfs(nxt, cur_len + r.length, used, path)
                    path.pop()
                    used.remove(r.id)

        for start_city in sub_adj:
            dfs(start_city, 0, set(), [])

        return best_len, best_edges

    def is_connected(self, city_a: str, city_b: str, route_ids: Iterable[str]) -> bool:
        """Check if two cities are connected by the given set of route IDs."""
        if city_a == city_b:
            return True
        sub: Dict[str, List[str]] = {}
        for rid in route_ids:
            r = self.routes[rid]
            sub.setdefault(r.city_a, []).append(r.city_b)
            sub.setdefault(r.city_b, []).append(r.city_a)
        if city_a not in sub or city_b not in sub:
            return False
        seen = {city_a}
        q = deque([city_a])
        while q:
            cur = q.popleft()
            for nxt in sub.get(cur, ()):
                if nxt == city_b:
                    return True
                if nxt not in seen:
                    seen.add(nxt)
                    q.append(nxt)
        return False
