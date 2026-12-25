"""Multi-view 3D piece & station classifier for Ticket to Ride: Europe."""

from __future__ import annotations

import json
import math
import os
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np

from board_model import EuropeBoardModel, RouteSpec, SlotGeometry

PLAYER_COLORS = ("blue", "green", "yellow", "red", "black")

INITIAL_PLASTIC_LAB = {
    "blue":   np.array([102.0, 114.0,  92.0], dtype=np.float32),
    "green":  np.array([106.0,  92.0, 144.0], dtype=np.float32),
    "yellow": np.array([196.0, 122.0, 202.0], dtype=np.float32),
    "red":    np.array([104.0, 186.0, 162.0], dtype=np.float32),
    "black":  np.array([ 46.0, 128.0, 127.0], dtype=np.float32),
}


class MultiViewGameClassifier:
    """Calibrates 3D camera poses from planar board homographies and classifies stations + routes."""

    def __init__(self, board: Optional[EuropeBoardModel] = None):
        self.board = board or EuropeBoardModel()
        self.px_per_cm = self.board.width / 79.0
        self.ref_bgr = self.board.canonical_bgr
        self.ref_lab = cv2.cvtColor(self.ref_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        self.ref_gray = cv2.cvtColor(self.ref_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)

    def _color_grade_full_frame(self, raw_bgr: np.ndarray, warped_raw_bgr: np.ndarray) -> np.ndarray:
        """Apply board-anchor white balance + polynomial color grading to an original camera frame."""
        f_warp = warped_raw_bgr.astype(np.float32)
        ref_deg = self.board.deglared_bgr.astype(np.float32)
        ratios = []
        for anc in self.board.calibration_anchors:
            x, y, w, h = anc["x"], anc["y"], anc["width"], anc["height"]
            pc = f_warp[y - h // 2 : y + h // 2, x - w // 2 : x + w // 2]
            pr = ref_deg[y - h // 2 : y + h // 2, x - w // 2 : x + w // 2]
            if pc.mean() > 20:
                ratios.append(np.median(pr, axis=(0, 1)) / np.maximum(np.median(pc, axis=(0, 1)), 1.0))
        wb_gain = np.clip(np.median(np.array(ratios), axis=0), 0.7, 1.45) if ratios else np.ones(3, np.float32)
        im_wb = np.clip(raw_bgr.astype(np.float32) * wb_gain, 0.0, 255.0) / 255.0
        if self.board.W_poly is None:
            return (im_wb * 255.0).astype(np.uint8)
        b, g, r = im_wb[..., 0], im_wb[..., 1], im_wb[..., 2]
        phi = np.stack([np.ones_like(b), b, g, r, b * b, g * g, r * r, b * g, b * r, g * r], axis=-1)
        graded = np.clip(phi @ self.board.W_poly, 0.0, 1.0)
        return (graded * 255.0).astype(np.uint8)

    def calibrate_views(self, image_paths: List[str]) -> Tuple[np.ndarray, float, List[dict]]:
        """Register all frames and jointly calibrate 3D camera intrinsics K and 6-DoF poses (R_i, t_i)."""
        grid_u, grid_v = np.meshgrid(np.linspace(60, 1450, 16), np.linspace(60, 940, 12))
        canon_pts_px = np.stack([grid_u.ravel(), grid_v.ravel()], axis=-1).astype(np.float32)
        obj_pts_cm = np.zeros((len(canon_pts_px), 3), dtype=np.float32)
        obj_pts_cm[:, 0] = canon_pts_px[:, 0] / self.px_per_cm
        obj_pts_cm[:, 1] = canon_pts_px[:, 1] / self.px_per_cm

        obj_list, img_list, views = [], [], []
        img_size = None
        for p in image_paths:
            raw = cv2.imread(p)
            if raw is None:
                continue
            h_im, w_im = raw.shape[:2]
            img_size = (w_im, h_im)
            warped_raw, H, inliers = self.board.register_frame(raw)
            graded_full = self._color_grade_full_frame(raw, warped_raw)

            H_inv = np.linalg.inv(H)
            proj = cv2.perspectiveTransform(canon_pts_px.reshape(-1, 1, 2), H_inv).reshape(-1, 2)
            keep = (proj[:, 0] >= 8) & (proj[:, 0] < w_im - 8) & (proj[:, 1] >= 8) & (proj[:, 1] < h_im - 8)
            obj_list.append(obj_pts_cm[keep])
            img_list.append(proj[keep].astype(np.float32))
            views.append({
                "name": os.path.basename(p),
                "path": p,
                "raw": raw,
                "graded": graded_full,
                "H": H,
                "inliers": inliers,
            })

        cx0, cy0 = img_size[0] / 2.0, img_size[1] / 2.0
        K_init = np.array([[0.84 * img_size[0], 0, cx0], [0, 0.84 * img_size[0], cy0], [0, 0, 1.0]], dtype=np.float64)
        flags = (
            cv2.CALIB_USE_INTRINSIC_GUESS
            | cv2.CALIB_FIX_PRINCIPAL_POINT
            | cv2.CALIB_FIX_ASPECT_RATIO
            | cv2.CALIB_ZERO_TANGENT_DIST
            | cv2.CALIB_FIX_K1
            | cv2.CALIB_FIX_K2
            | cv2.CALIB_FIX_K3
        )
        rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(obj_list, img_list, img_size, K_init, None, flags=flags)

        for v, rv, tv in zip(views, rvecs, tvecs):
            R, _ = cv2.Rodrigues(rv)
            C = -R.T @ tv.ravel()
            dx_c, dy_c = C[0] - 39.5, C[1] - 26.5
            elev_rad = math.atan2(abs(C[2]), math.hypot(dx_c, dy_c))
            azim_deg = math.degrees(math.atan2(dy_c, dx_c))
            v["rvec"] = rv
            v["tvec"] = tv
            v["R"] = R
            v["C_cm"] = C
            v["elev_deg"] = math.degrees(elev_rad)
            v["azim_deg"] = azim_deg
            v["K"] = K
            v["dist"] = dist

        return K, float(rms), views

    def warp_plane(self, view: dict, height_cm: float) -> Tuple[np.ndarray, np.ndarray]:
        """Project plane Z = -height_cm above board from `view` onto 1510x1000 canonical coordinates."""
        W, H = self.board.width, self.board.height
        corners_px = np.array([[0, 0], [W, 0], [W, H], [0, H]], dtype=np.float32)
        pts_3d = np.zeros((4, 3), dtype=np.float32)
        pts_3d[:, 0] = corners_px[:, 0] / self.px_per_cm
        pts_3d[:, 1] = corners_px[:, 1] / self.px_per_cm
        pts_3d[:, 2] = -float(height_cm)
        img_pts, _ = cv2.projectPoints(pts_3d, view["rvec"], view["tvec"], view["K"], view["dist"])
        H_plane = cv2.getPerspectiveTransform(img_pts.reshape(4, 2).astype(np.float32), corners_px)
        warped_bgr = cv2.warpPerspective(view["graded"], H_plane, (W, H), flags=cv2.INTER_LINEAR)
        valid = cv2.warpPerspective(
            np.ones(view["graded"].shape[:2], dtype=np.uint8) * 255, H_plane, (W, H), flags=cv2.INTER_NEAREST
        ) > 0
        return warped_bgr, valid

    @staticmethod
    def _plastic_color_distances(lab_vec: np.ndarray, prototypes: Dict[str, np.ndarray]) -> Dict[str, float]:
        """Perceptually weighted CIE Lab + Chroma distance to each player plastic color."""
        obs_chroma = math.hypot(float(lab_vec[1]) - 128.0, float(lab_vec[2]) - 128.0)
        dists = {}
        for col, proto in prototypes.items():
            if col == "black":
                d = math.sqrt(((float(lab_vec[0]) - float(proto[0])) * 0.90) ** 2 + (obs_chroma * 1.55) ** 2)
            else:
                proto_chroma = math.hypot(float(proto[1]) - 128.0, float(proto[2]) - 128.0)
                dL = (float(lab_vec[0]) - float(proto[0])) * 0.65
                da = (float(lab_vec[1]) - float(proto[1])) * 1.15
                db = (float(lab_vec[2]) - float(proto[2])) * 1.15
                dC = max(0.0, proto_chroma - obs_chroma) * 0.75
                d = math.sqrt(dL * dL + da * da + db * db + dC * dC)
            dists[col] = d
        return dists

    def _ray_empty_board_lab(self, view: dict, px: int, py: int, h_cm: float) -> Optional[np.ndarray]:
        """Exact 3D ray-board intersection: return empty-board Lab where ray from camera through (px, py, -h) hits Z=0."""
        C = view["C_cm"]
        Hc = abs(float(C[2]))
        if Hc <= h_cm + 1.0:
            return None
        X = px / self.px_per_cm
        Y = py / self.px_per_cm
        scale = h_cm / (Hc - h_cm)
        X_bg_px = int(round((X + scale * (X - C[0])) * self.px_per_cm))
        Y_bg_px = int(round((Y + scale * (Y - C[1])) * self.px_per_cm))
        if 3 <= X_bg_px < self.board.width - 3 and 3 <= Y_bg_px < self.board.height - 3:
            return self.ref_lab[Y_bg_px - 2 : Y_bg_px + 3, X_bg_px - 2 : X_bg_px + 3].mean(axis=(0, 1))
        return None  # Ray exits off-board onto wood table

    def detect_stations(
        self, views: List[dict], prototypes: Dict[str, np.ndarray]
    ) -> Dict[str, dict]:
        """Detect placed 3D plastic Stations (~1.8-2.2 cm tall) across all 47 cities via 3D spire tomography."""
        heights = (0.0, 1.35, 1.70, 2.05)
        for h in heights:
            key = f"h_{h:.2f}"
            if key not in views[0]:
                for v in views:
                    bgr, val = self.warp_plane(v, h)
                    v[key + "_bgr"] = bgr
                    v[key + "_lab"] = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
                    v[key + "_gray"] = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
                    v[key + "_val"] = val

        top_views = sorted(views, key=lambda x: x["elev_deg"], reverse=True)[:2]

        stations: Dict[str, dict] = {}
        for cid, c in self.board.cities.items():
            cx, cy = c["x"], c["y"]
            city_x_cm, city_y_cm = cx / self.px_per_cm, cy / self.px_per_cm

            sectors: Dict[str, List[dict]] = {"S": [], "SW": [], "N": []}
            for v in views:
                az = math.degrees(math.atan2(v["C_cm"][1] - city_y_cm, v["C_cm"][0] - city_x_cm))
                if 25.0 <= az < 112.0:
                    sectors["S"].append(v)
                elif az >= 112.0 or az < -145.0:
                    sectors["SW"].append(v)
                else:
                    sectors["N"].append(v)
            active_sectors = [sv for sv in sectors.values() if len(sv) > 0]

            ref_dot = self.ref_lab[max(0, cy - 9) : cy + 10, max(0, cx - 9) : cx + 10]
            dot_diff = float(
                np.mean([
                    np.linalg.norm(v["h_0.00_lab"][max(0, cy - 9) : cy + 10, max(0, cx - 9) : cx + 10] - ref_dot, axis=-1).max()
                    for v in top_views
                ])
            )

            best_score = -1e9
            best_color = None
            best_offset = (0, 0)
            best_rgb = (0, 0, 0)
            best_details = {}

            for dy in (-6, -3, 0, 3, 6):
                for dx in (-6, -3, 0, 3, 6):
                    if dx * dx + dy * dy > 7 * 7:
                        continue
                    px = int(np.clip(cx + dx, 10, self.board.width - 11))
                    py = int(np.clip(cy + dy, 10, self.board.height - 11))

                    sector_labs = []
                    sector_rgbs = []
                    sector_bg_diffs = []
                    valid_all = True

                    for s_views in active_sectors:
                        samples_l, samples_rgb, bg_ds = [], [], []
                        for v in s_views:
                            w_v = max(0.25, math.sin(math.radians(v["elev_deg"])))
                            for h_val in (1.35, 1.70, 2.05):
                                hk = f"h_{h_val:.2f}"
                                if v[hk + "_val"][py, px]:
                                    patch_l = v[hk + "_lab"][py - 2 : py + 3, px - 2 : px + 3].mean(axis=(0, 1))
                                    patch_b = v[hk + "_bgr"][py - 2 : py + 3, px - 2 : px + 3].mean(axis=(0, 1))
                                    samples_l.append((w_v, patch_l))
                                    samples_rgb.append((w_v, patch_b[::-1]))
                                    bg_lab = self._ray_empty_board_lab(v, px, py, h_val)
                                    if bg_lab is not None:
                                        bg_ds.append(float(np.linalg.norm(patch_l - bg_lab)))
                                    else:
                                        wood_lab = np.array([145.0, 142.0, 165.0], dtype=np.float32)
                                        bg_ds.append(float(np.linalg.norm(patch_l - wood_lab)))
                        if not samples_l:
                            valid_all = False
                            break
                        ws = np.array([x[0] for x in samples_l])
                        sector_labs.append(np.average([x[1] for x in samples_l], axis=0, weights=ws))
                        sector_rgbs.append(np.average([x[1] for x in samples_rgb], axis=0, weights=ws))
                        sector_bg_diffs.append(float(np.mean(bg_ds)))

                    if not valid_all or len(sector_labs) < 2:
                        continue

                    max_cross_dist = max(
                        float(np.linalg.norm(sector_labs[i] - sector_labs[j]))
                        for i in range(len(sector_labs))
                        for j in range(i + 1, len(sector_labs))
                    )
                    min_bg_diff = min(sector_bg_diffs)

                    for col in PLAYER_COLORS:
                        worst_col_dist = max(
                            self._plastic_color_distances(sl, prototypes)[col] for sl in sector_labs
                        )
                        mean_col_dist = float(
                            np.mean([self._plastic_color_distances(sl, prototypes)[col] for sl in sector_labs])
                        )
                        bg_bonus = min(min_bg_diff, 36.0) - 22.0
                        cand_score = (
                            48.0
                            + 0.75 * bg_bonus
                            - 0.90 * worst_col_dist
                            - 0.45 * mean_col_dist
                            - 0.60 * max_cross_dist
                        )
                        if cand_score > best_score:
                            best_score = cand_score
                            best_color = col
                            best_offset = (dx, dy)
                            best_rgb = tuple(float(x) for x in np.mean(sector_rgbs, axis=0))
                            best_details = {
                                "worst_sector_color_dist": round(worst_col_dist, 1),
                                "max_cross_azimuth_dist": round(max_cross_dist, 1),
                                "min_sector_bg_diff": round(min_bg_diff, 1),
                                "dot_max_diff": round(dot_diff, 1),
                            }

            is_station = (best_score > 32.0) and (dot_diff > 55.0) and (best_details.get("min_sector_bg_diff", 0.0) > 18.0)
            stations[cid] = {
                "city": cid,
                "has_station": bool(is_station),
                "color": best_color if is_station else None,
                "candidate_color": best_color,
                "score": round(float(best_score), 2),
                "confidence": round(float(1.0 / (1.0 + math.exp(-(best_score - 29.0) / 3.5))), 3),
                "spire_offset_px": list(best_offset),
                "sampled_rgb": [round(x, 1) for x in best_rgb],
                **best_details,
            }

        return stations

    def _extract_shifted_patch(
        self, img: np.ndarray, slot: SlotGeometry, perp_shift_px: float = 0.0, length: int = 34, width: int = 9
    ) -> np.ndarray:
        rad = math.radians(slot.angle_deg)
        nx, ny = -math.sin(rad), math.cos(rad)
        cx = slot.x + perp_shift_px * nx
        cy = slot.y + perp_shift_px * ny
        M = cv2.getRotationMatrix2D((cx, cy), slot.angle_deg, 1.0)
        M[0, 2] += length / 2.0 - cx
        M[1, 2] += width / 2.0 - cy
        return cv2.warpAffine(img, M, (length, width), flags=cv2.INTER_LINEAR)

    def _calibrate_plastic_prototypes(self, views: List[dict]) -> Dict[str, np.ndarray]:
        """Auto-refine player plastic CIE Lab prototypes from clearly occupied gray-track slots."""
        for h in (0.0, 0.50):
            key = f"h_{h:.2f}"
            if key not in views[0]:
                for v in views:
                    bgr, val = self.warp_plane(v, h)
                    v[key + "_bgr"] = bgr
                    v[key + "_lab"] = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
                    v[key + "_gray"] = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
                    v[key + "_val"] = val

        protos = {k: v.copy() for k, v in INITIAL_PLASTIC_LAB.items()}
        buckets: Dict[str, List[np.ndarray]] = {k: [] for k in PLAYER_COLORS}

        for r in self.board.routes.values():
            if r.color != "gray":
                continue
            for s in r.slots:
                ref_g = self._extract_shifted_patch(self.ref_gray, s, 0.0, 36, 11)
                labs, ws, nccs = [], [], []
                for v in views:
                    if not v["h_0.50_val"][int(round(s.y)), int(round(s.x))]:
                        continue
                    w = math.sin(math.radians(v["elev_deg"])) ** 3.5
                    p_lab = self._extract_shifted_patch(v["h_0.50_lab"], s, 0.0, 32, 9)
                    p_g0 = self._extract_shifted_patch(v["h_0.00_gray"], s, 0.0, 36, 11)
                    rg_z = ref_g - ref_g.mean()
                    pg_z = p_g0 - p_g0.mean()
                    denom = float(np.linalg.norm(rg_z) * np.linalg.norm(pg_z)) + 1e-6
                    ncc = float((rg_z * pg_z).sum() / denom)
                    labs.append(np.median(p_lab.reshape(-1, 3), axis=0))
                    ws.append(w)
                    nccs.append(ncc)
                if not ws:
                    continue
                mean_lab = np.average(labs, axis=0, weights=ws)
                mean_ncc = float(np.average(nccs, weights=ws))
                if mean_ncc < 0.35:
                    dists = self._plastic_color_distances(mean_lab, protos)
                    best_c = min(dists, key=dists.get)
                    if dists[best_c] < 28.0:
                        buckets[best_c].append(mean_lab)

        for col, samples in buckets.items():
            if len(samples) >= 4:
                emp = np.median(np.array(samples), axis=0)
                protos[col] = 0.75 * emp + 0.25 * protos[col]
        return protos

    def classify_routes(
        self, views: List[dict], stations: Dict[str, dict], prototypes: Dict[str, np.ndarray]
    ) -> Dict[str, dict]:
        """Classify all 101 routes into {'empty', 'blue', 'green', 'yellow', 'red', 'black'}."""
        for h in (0.0, 0.50):
            key = f"h_{h:.2f}"
            if key not in views[0]:
                for v in views:
                    bgr, val = self.warp_plane(v, h)
                    v[key + "_bgr"] = bgr
                    v[key + "_lab"] = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
                    v[key + "_gray"] = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
                    v[key + "_val"] = val

        partner_map: Dict[str, RouteSpec] = {}
        by_group: Dict[str, List[RouteSpec]] = {}
        for r in self.board.routes.values():
            if r.double_route_group:
                by_group.setdefault(r.double_route_group, []).append(r)
        for grp, rlist in by_group.items():
            if len(rlist) == 2:
                partner_map[rlist[0].id] = rlist[1]
                partner_map[rlist[1].id] = rlist[0]

        station_cities = [
            (self.board.cities[cid]["x"], self.board.cities[cid]["y"], st["color"])
            for cid, st in stations.items()
            if st["has_station"]
        ]

        top_views = sorted(views, key=lambda x: x["elev_deg"], reverse=True)[:2]
        south_views = [v for v in views if v["C_cm"][1] > 35.0]
        north_views = [v for v in views if v["C_cm"][1] < 15.0 and v["elev_deg"] > 30.0]

        results: Dict[str, dict] = {}
        for rid, r in self.board.routes.items():
            partner = partner_map.get(rid)

            # Allow up to +-12px lateral nudge search away from any double-route partner!
            allowed_shifts = [-11.0, -7.0, -3.5, 0.0, 3.5, 7.0, 11.0]
            if partner is not None:
                s0 = r.slots[0]
                p0 = partner.slots[0]
                rad0 = math.radians(s0.angle_deg)
                nx0, ny0 = -math.sin(rad0), math.cos(rad0)
                dot_partner = (p0.x - s0.x) * nx0 + (p0.y - s0.y) * ny0
                if dot_partner > 0:
                    allowed_shifts = [-13.0, -9.0, -5.0, -2.0, 0.0, 1.5]
                else:
                    allowed_shifts = [-1.5, 0.0, 2.0, 5.0, 9.0, 13.0]

            slot_reports = []
            slot_occ_scores = []
            slot_color_loglikes = {c: [] for c in PLAYER_COLORS}
            slot_weights = []

            for s in r.slots:
                min_st_dist = min(
                    (math.hypot(s.x - sx, s.y - sy) for sx, sy, _ in station_cities),
                    default=999.0,
                )
                st_weight = 0.35 if min_st_dist < 28.0 else 1.0

                # 1. Micro-aligned (+-3.5 px) z=0 Empty-Board Verification in high-elevation views!
                #    Absorbs tiny 2-3 px local homography residuals so empty printed white borders & emblems lock in!
                ref_p44 = self._extract_shifted_patch(self.ref_lab, s, 0.0, 44, 16)
                ref_L = ref_p44[..., 0]
                rL_z = ref_L - ref_L.mean()
                rL_norm = float(np.linalg.norm(rL_z)) + 1e-6

                min_z0_diff = 999.0
                max_aligned_ncc = -1.0
                for micro_sh in (-3.5, -1.75, 0.0, 1.75, 3.5):
                    obs_p44 = np.mean(
                        [self._extract_shifted_patch(v["h_0.00_lab"], s, micro_sh, 44, 16) for v in top_views], axis=0
                    )
                    diff_patch = obs_p44[3:13, 5:39] - ref_p44[3:13, 5:39]
                    # Correct OpenCV uint8 Lab scaling (where L is stretched 2.55x relative to a, b)
                    diff_true_cie = np.stack(
                        [diff_patch[..., 0] * 0.72, diff_patch[..., 1] * 1.35, diff_patch[..., 2] * 1.35], axis=-1
                    )
                    d_core = float(np.linalg.norm(diff_true_cie, axis=-1).mean())
                    oL_z = obs_p44[..., 0] - obs_p44[..., 0].mean()
                    ncc_L = float((rL_z * oL_z).sum() / (rL_norm * (float(np.linalg.norm(oL_z)) + 1e-6)))
                    if d_core < min_z0_diff:
                        min_z0_diff = d_core
                    if ncc_L > max_aligned_ncc:
                        max_aligned_ncc = ncc_L

                # Cross-hemisphere 3D parallax at z=0 (South vs North)
                parallax_z0 = 0.0
                if south_views and north_views:
                    s_patch = np.mean(
                        [self._extract_shifted_patch(sv["h_0.00_lab"], s, 0.0, 36, 12) for sv in south_views], axis=0
                    )
                    n_patch = np.mean(
                        [self._extract_shifted_patch(nv["h_0.00_lab"], s, 0.0, 36, 12) for nv in north_views], axis=0
                    )
                    parallax_z0 = float(np.linalg.norm(s_patch - n_patch, axis=-1).mean())

                # 2. Search allowed lateral shifts (and longitudinal halves so 1 bumped neighbor corner doesn't corrupt a slot!)
                #    at 3D train-roof plane (h=0.50 cm)
                best_shift_fit = 1e9
                best_shift_lab = None
                best_shift_rgb = None
                best_shift_px = 0.0
                sub_color_likes = {c: -1e9 for c in PLAYER_COLORS}

                for sh in allowed_shifts:
                    labs_full, rgbs_full, labs_left, labs_right, stds_sh, ws_sh = [], [], [], [], [], []
                    for v in views:
                        if v["elev_deg"] < 28.0:
                            continue
                        if not v["h_0.50_val"][int(round(s.y)), int(round(s.x))]:
                            continue
                        wv = math.sin(math.radians(v["elev_deg"])) ** 3.5
                        pl = self._extract_shifted_patch(v["h_0.50_lab"], s, sh, 32, 8)
                        pb = self._extract_shifted_patch(v["h_0.50_bgr"], s, sh, 32, 8)
                        labs_full.append(np.median(pl.reshape(-1, 3), axis=0))
                        labs_left.append(np.median(pl[:, :16].reshape(-1, 3), axis=0))
                        labs_right.append(np.median(pl[:, 16:].reshape(-1, 3), axis=0))
                        rgbs_full.append(np.median(pb.reshape(-1, 3), axis=0)[::-1])
                        stds_sh.append(float(pl.reshape(-1, 3).std(axis=0).mean()))
                        ws_sh.append(wv)

                    agg_lab = np.average(labs_full, axis=0, weights=ws_sh)
                    agg_left = np.average(labs_left, axis=0, weights=ws_sh)
                    agg_right = np.average(labs_right, axis=0, weights=ws_sh)
                    agg_std = float(np.average(stds_sh, weights=ws_sh))

                    dists_sh = self._plastic_color_distances(agg_lab, prototypes)
                    min_d = min(dists_sh.values())
                    fit_val = min_d + 0.30 * agg_std + 0.14 * abs(sh)
                    if fit_val < best_shift_fit:
                        best_shift_fit = fit_val
                        best_shift_lab = agg_lab
                        best_shift_rgb = np.average(rgbs_full, axis=0, weights=ws_sh)
                        best_shift_px = sh

                    # Bounded Cauchy log-likelihood across full/half sub-patches (penalized gently for large lateral shift)
                    shift_pen = 0.08 * abs(sh)
                    for sub_lab, sub_pen in ((agg_lab, 0.0), (agg_left, 1.5), (agg_right, 1.5)):
                        sub_d = self._plastic_color_distances(sub_lab, prototypes)
                        for col, d_val in sub_d.items():
                            ll = -12.0 * math.log(1.0 + ((d_val + shift_pen + sub_pen) / 14.0) ** 2)
                            if ll > sub_color_likes[col]:
                                sub_color_likes[col] = ll

                col_dists = self._plastic_color_distances(best_shift_lab, prototypes)
                min_plastic_dist = min(col_dists.values())

                # Occupancy log-odds combining:
                # 1) Micro-aligned z=0 Lab difference from empty printed board (empty: 5..20, occupied: 25..150)
                # 2) Loss of micro-aligned empty-board luminance correlation (empty: 0.72..0.96, occupied: -0.2..0.62)
                # 3) Fit to a calibrated 3D plastic train prototype vs empty reference
                # 4) Modest contribution from 3D cross-hemisphere parallax (capped so neighbor shadow alone can't trigger!)
                par_term = np.clip((parallax_z0 - 18.0) * 0.35, -4.0, 7.0)
                occ_score = (
                    (min_z0_diff - 22.5) * 1.15
                    + (0.72 - max_aligned_ncc) * 38.0
                    + (20.0 - min_plastic_dist) * 0.60
                    + float(par_term)
                )

                slot_occ_scores.append(occ_score)
                slot_weights.append(st_weight)
                for col in PLAYER_COLORS:
                    slot_color_loglikes[col].append(sub_color_likes[col])

                best_slot_col = max(sub_color_likes, key=sub_color_likes.get)
                slot_reports.append({
                    "index": s.index,
                    "occ_score": round(occ_score, 2),
                    "ncc_empty": round(max_aligned_ncc, 3),
                    "parallax_z0": round(parallax_z0, 1),
                    "ref_lab_diff": round(min_z0_diff, 1),
                    "best_shift_px": best_shift_px,
                    "sampled_rgb": [round(float(x), 1) for x in best_shift_rgb],
                    "best_color": best_slot_col,
                    "best_color_dist": round(min_plastic_dist, 1),
                })

            ws_arr = np.array(slot_weights, dtype=np.float64)
            occ_arr = np.array(slot_occ_scores, dtype=np.float64)
            if len(occ_arr) >= 4:
                # Symmetric trimmed average (drop single lowest AND single highest outlier slot)
                keep_idx = np.argsort(occ_arr)[1:-1]
                route_occ = float(np.average(occ_arr[keep_idx], weights=ws_arr[keep_idx]))
            elif len(occ_arr) == 3:
                route_occ = float(np.median(occ_arr))
            else:
                route_occ = float(np.average(occ_arr, weights=ws_arr))

            clearly_empty_slots = sum(1 for sr in slot_reports if sr["occ_score"] < -14.0 and sr["ncc_empty"] > 0.68)
            majority_occupied = clearly_empty_slots < (len(occ_arr) / 2.0)

            color_scores = {
                col: float(np.average(np.array(slot_color_loglikes[col]), weights=ws_arr))
                for col in PLAYER_COLORS
            }
            best_col = max(color_scores, key=color_scores.get)
            sorted_c = sorted(color_scores.values(), reverse=True)
            color_margin = sorted_c[0] - sorted_c[1]

            is_occupied = majority_occupied and (route_occ > 0.0) and (color_scores[best_col] > -18.0)
            conf_occ = 1.0 / (1.0 + math.exp(-abs(route_occ) / 4.5))
            conf_col = 1.0 / (1.0 + math.exp(-color_margin / 2.5))
            confidence = float(conf_occ * (conf_col if is_occupied else 1.0))

            results[rid] = {
                "route_id": rid,
                "city_a": r.city_a,
                "city_b": r.city_b,
                "length": r.length,
                "points": r.points,
                "track_color": r.color,
                "type": r.type,
                "occupied": bool(is_occupied),
                "player_color": best_col if is_occupied else None,
                "occupancy_score": round(route_occ, 2),
                "color_loglikes": {k: round(v, 2) for k, v in color_scores.items()},
                "best_color_candidate": best_col,
                "best_color_dist": round(-color_scores[best_col], 1),
                "color_margin": round(color_margin, 1),
                "confidence": round(confidence, 3),
                "slots": slot_reports,
            }

        # Enforce official Ticket to Ride Double-Route Rule: the same player cannot claim both parallel tracks!
        for grp, rlist in by_group.items():
            if len(rlist) != 2:
                continue
            res1, res2 = results[rlist[0].id], results[rlist[1].id]
            if res1["occupied"] and res2["occupied"] and res1["player_color"] == res2["player_color"]:
                # Find distinct pair (c1 != c2) maximizing joint log-likelihood
                best_pair_ll = -1e9
                best_pair = (res1["player_color"], res2["player_color"])
                for c1 in PLAYER_COLORS:
                    for c2 in PLAYER_COLORS:
                        if c1 == c2:
                            continue
                        ll = res1["color_loglikes"][c1] + res2["color_loglikes"][c2]
                        if ll > best_pair_ll:
                            best_pair_ll = ll
                            best_pair = (c1, c2)
                res1["player_color"] = best_pair[0]
                res2["player_color"] = best_pair[1]

        return results

    def analyze_game(self, game_image_paths: List[str], ref_image_paths: Optional[List[str]] = None) -> dict:
        """End-to-end 3D calibration, station detection, route classification, and Europe scoring summary."""
        all_paths = list(game_image_paths) + (list(ref_image_paths) if ref_image_paths else [])
        K, rms, all_views = self.calibrate_views(all_paths)
        game_names = {os.path.basename(p) for p in game_image_paths}
        game_views = [v for v in all_views if v["name"] in game_names]

        prototypes = self._calibrate_plastic_prototypes(game_views)
        stations = self.detect_stations(game_views, prototypes)
        routes = self.classify_routes(game_views, stations, prototypes)

        players = {}
        max_lp = 0
        for col in PLAYER_COLORS:
            claimed = [r for r in routes.values() if r["occupied"] and r["player_color"] == col]
            claimed_ids = [r["route_id"] for r in claimed]
            placed_st = sorted([s["city"] for s in stations.values() if s["has_station"] and s["color"] == col])
            trains_used = sum(r["length"] for r in claimed)
            route_pts = sum(r["points"] for r in claimed)
            unused_stations = max(0, 3 - len(placed_st))
            station_pts = unused_stations * 4
            lp_len, lp_edges = self.board.longest_continuous_path(claimed_ids)
            max_lp = max(max_lp, lp_len)
            players[col] = {
                "color": col,
                "routes_claimed": len(claimed),
                "trains_used": trains_used,
                "trains_remaining": 45 - trains_used,
                "stations_placed": placed_st,
                "unused_stations": unused_stations,
                "route_points": route_pts,
                "station_points": station_pts,
                "longest_path_cars": lp_len,
                "longest_path_routes": lp_edges,
                "european_express_bonus": 0,
                "board_score_total": route_pts + station_pts,
            }

        for col, pdata in players.items():
            if max_lp > 0 and pdata["longest_path_cars"] == max_lp:
                pdata["european_express_bonus"] = 10
                pdata["board_score_total"] += 10

        acc = np.zeros((self.board.height, self.board.width, 3), dtype=np.float32)
        w_tot = np.zeros((self.board.height, self.board.width, 1), dtype=np.float32)
        for v in game_views:
            if v["elev_deg"] < 35.0:
                continue
            w = float(math.sin(math.radians(v["elev_deg"])) ** 5)
            m_val = v["h_0.50_val"].astype(np.float32)[..., None]
            acc += w * m_val * v["h_0.50_bgr"].astype(np.float32)
            w_tot += w * m_val
        composite_bgr = np.clip(acc / np.maximum(w_tot, 1e-6), 0, 255).astype(np.uint8)

        return {
            "calibration": {
                "focal_length_px": round(float(K[0, 0]), 2),
                "reprojection_rms_px": round(rms, 3),
                "views": [
                    {
                        "name": v["name"],
                        "inliers": v["inliers"],
                        "camera_pos_cm": [round(float(x), 1) for x in v["C_cm"]],
                        "elevation_deg": round(v["elev_deg"], 1),
                        "azimuth_deg": round(v["azim_deg"], 1),
                    }
                    for v in game_views
                ],
            },
            "calibrated_plastic_lab": {
                col: [round(float(x), 1) for x in proto] for col, proto in prototypes.items()
            },
            "players": players,
            "stations": stations,
            "routes": routes,
            "_composite_bgr": composite_bgr,
        }


if __name__ == "__main__":
    IMG_DIR = "/home/antigravity/upload/751815cc-8277-4e0f-bae9-485667f02476"
    OUT_DIR = "/home/antigravity/ttr-europe/output"
    os.makedirs(OUT_DIR, exist_ok=True)

    game_imgs = [os.path.join(IMG_DIR, f"IMG_02{i}.jpg") for i in range(37, 44)]
    ref_imgs = [os.path.join(IMG_DIR, "IMG_0244.jpg"), os.path.join(IMG_DIR, "IMG_0245.jpg")]

    clf = MultiViewGameClassifier()
    report = clf.analyze_game(game_imgs, ref_imgs)

    comp = report.pop("_composite_bgr")
    cv2.imwrite(os.path.join(OUT_DIR, "game_composite_graded.jpg"), comp, [cv2.IMWRITE_JPEG_QUALITY, 92])

    out_json = os.path.join(OUT_DIR, "game_state.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("=== DETECTED STATIONS ===")
    for cid, st in sorted(report["stations"].items(), key=lambda kv: kv[1]["score"], reverse=True)[:10]:
        flag = f"STATION ({st['color'].upper()})" if st["has_station"] else "empty"
        print(
            f"  {cid:15s}: {flag:18s} score={st['score']:5.1f} "
            f"bgDiff={st.get('min_sector_bg_diff',0):4.1f} dotDiff={st.get('dot_max_diff',0):5.1f} cand={st['candidate_color']}"
        )

    print("\n=== PLAYER SUMMARY ===")
    for col, p in report["players"].items():
        print(
            f"  {col.upper():7s}: {p['routes_claimed']:2d} routes | {p['trains_used']:2d}/45 trains | "
            f"stations={p['stations_placed']} | route_pts={p['route_points']:3d} + st_pts={p['station_points']:2d} "
            f"+ longest({p['longest_path_cars']} cars)={p['european_express_bonus']:2d} => {p['board_score_total']:3d} pts"
        )
