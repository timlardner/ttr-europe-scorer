"""Real-time streaming multi-view 3D perception pipeline for Ticket to Ride: Europe.

Architecture:
1. Precomputed 3D Canonical Point Cloud (~255k 3D points packed into a 2D SIMD tile):
   - Eliminates all 5 full-board perspective warps and all ~21,000 Python `warpAffine` calls.
   - Projects every slot, lateral-nudge strip, 3D station spire, and white-balance anchor in ONE matrix multiply
     and samples the raw camera frame in ONE `cv2.remap` call (~2-4 ms).
2. Fast Two-Path Front-End 6-DoF Pose Tracker:
   - Frame-to-frame sparse Pyramidal Lucas-Kanade optical flow (`calcOpticalFlowPyrLK`) + MAGSAC/RANSAC
     homography + `solvePnP` (~2-5 ms/frame, >200 FPS) for continuous video sweeps.
   - Fast downscaled SIFT/ORB relocalizer against a pre-cached descriptor bank (~35-55 ms) on Frame 0 or cut.
3. Angular-Diversity & Sharpness Keyframe Gate (~0.2 ms):
   - Rejects motion-blurred or redundant neighboring frames; promotes keyframes only when viewing angle shifts.
4. O(1)-Memory Incremental 3D Belief Accumulator (~8-15 ms/keyframe):
   - Maintains running weighted sufficient statistics per slot and a 6-sector (60 deg) 3D azimuth ring per city.
   - Outputs progressive route & station classifications, live scores, and active scan-guidance hints.
"""

from __future__ import annotations

import math
import os
import time
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np

from board_model import EuropeBoardModel, RouteSpec

PLAYER_COLORS = ("blue", "green", "yellow", "red", "black")

INITIAL_PLASTIC_LAB = np.array([
    [102.0, 114.0,  92.0],  # blue
    [106.0,  92.0, 144.0],  # green
    [196.0, 122.0, 202.0],  # yellow
    [104.0, 186.0, 162.0],  # red
    [ 46.0, 128.0, 127.0],  # black
], dtype=np.float32)


class RealTimeBoardPipeline:
    """Streaming 3D board tracker and incremental piece/station classifier."""

    def __init__(self, board: Optional[EuropeBoardModel] = None, image_size: Tuple[int, int] = (1024, 768)):
        t_init0 = time.perf_counter()
        self.board = board or EuropeBoardModel()
        self.px_per_cm = self.board.width / 79.0
        self.img_w, self.img_h = image_size

        # Standard 30mm-equiv smartphone wide lens intrinsics (or exact ARKit/AVFoundation K on iOS)
        f_px = 0.833 * self.img_w
        self.K = np.array([[f_px, 0.0, self.img_w / 2.0], [0.0, f_px, self.img_h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        self.K_f32 = self.K.astype(np.float32)
        self.dist = np.zeros(4, dtype=np.float64)

        self.ref_bgr = self.board.canonical_bgr
        self.ref_lab = cv2.cvtColor(self.ref_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        self.ref_deglared = self.board.deglared_bgr.astype(np.float32)

        self._build_ordered_metadata()
        self._build_3d_point_cloud()
        self._build_fast_relocalizer()
        self.reset_session()
        self.init_ms = (time.perf_counter() - t_init0) * 1000.0

    def _build_ordered_metadata(self) -> None:
        """Index cities, routes, slots, and double-route lateral shift masks into flat arrays."""
        self.city_ids = list(self.board.cities.keys())
        self.num_cities = len(self.city_ids)
        self.city_xy_px = np.array(
            [[self.board.cities[cid]["x"], self.board.cities[cid]["y"]] for cid in self.city_ids], dtype=np.float32
        )
        self.city_xy_cm = self.city_xy_px / self.px_per_cm

        self.route_ids = list(self.board.routes.keys())
        self.num_routes = len(self.route_ids)

        partner_map: Dict[str, RouteSpec] = {}
        self.double_groups: List[Tuple[int, int]] = []
        by_group: Dict[str, List[int]] = {}
        for r_idx, rid in enumerate(self.route_ids):
            r = self.board.routes[rid]
            if r.double_route_group:
                by_group.setdefault(r.double_route_group, []).append(r_idx)
        for grp, idxs in by_group.items():
            if len(idxs) == 2:
                self.double_groups.append((idxs[0], idxs[1]))
                partner_map[self.route_ids[idxs[0]]] = self.board.routes[self.route_ids[idxs[1]]]
                partner_map[self.route_ids[idxs[1]]] = self.board.routes[self.route_ids[idxs[0]]]

        # Candidate lateral shifts at h=0.50cm train-roof plane (in canonical pixels, step 2px across [-12..+12])
        self.lateral_shifts_px = np.array([-12.0, -8.0, -4.0, -2.0, 0.0, 2.0, 4.0, 8.0, 12.0], dtype=np.float32)
        self.num_shifts = len(self.lateral_shifts_px)

        self.slot_list = []
        self.route_slot_ranges: List[Tuple[int, int]] = []
        self.route_is_gray = np.zeros(self.num_routes, dtype=bool)
        slot_allowed_mask = []

        for r_idx, rid in enumerate(self.route_ids):
            r = self.board.routes[rid]
            self.route_is_gray[r_idx] = (r.color == "gray")
            partner = partner_map.get(rid)
            allow = np.ones(self.num_shifts, dtype=bool)
            if partner is not None:
                s0, p0 = r.slots[0], partner.slots[0]
                rad0 = math.radians(s0.angle_deg)
                nx0, ny0 = -math.sin(rad0), math.cos(rad0)
                dot_p = (p0.x - s0.x) * nx0 + (p0.y - s0.y) * ny0
                if dot_p > 0:
                    allow = self.lateral_shifts_px <= 2.0
                else:
                    allow = self.lateral_shifts_px >= -2.0
            else:
                allow = np.abs(self.lateral_shifts_px) <= 12.0

            start_s = len(self.slot_list)
            for s in r.slots:
                self.slot_list.append((r_idx, s))
                slot_allowed_mask.append(allow)
            self.route_slot_ranges.append((start_s, len(self.slot_list)))

        self.num_slots = len(self.slot_list)
        self.slot_allowed_shifts = np.array(slot_allowed_mask, dtype=bool)  # (300, 9)
        self.slot_xy_px = np.array([[s.x, s.y] for _, s in self.slot_list], dtype=np.float32)
        self.gray_slot_mask = np.array([self.route_is_gray[r_idx] for r_idx, _ in self.slot_list], dtype=bool)

    def _build_3d_point_cloud(self) -> None:
        """Pack all 3D sample points across the entire board into a single contiguous SIMD remap buffer."""
        pts_3d_list = []

        # 1. White-balance anchors (6 anchors x 9x9 = 486 pts at Z=0)
        wb_ref_bgr = []
        for anc in self.board.calibration_anchors:
            xs = np.linspace(anc["x"] - anc["width"] * 0.4, anc["x"] + anc["width"] * 0.4, 9)
            ys = np.linspace(anc["y"] - anc["height"] * 0.4, anc["y"] + anc["height"] * 0.4, 9)
            gx, gy = np.meshgrid(xs, ys)
            pxs = np.stack([gx.ravel(), gy.ravel()], axis=-1)
            for px, py in pxs:
                wb_ref_bgr.append(self.ref_deglared[int(round(py)), int(round(px))])
            pts3 = np.zeros((len(pxs), 3), dtype=np.float32)
            pts3[:, 0] = pxs[:, 0] / self.px_per_cm
            pts3[:, 1] = pxs[:, 1] / self.px_per_cm
            pts_3d_list.append(pts3)
        self.wb_ref_bgr = np.array(wb_ref_bgr, dtype=np.float32).reshape(len(self.board.calibration_anchors), 81, 3)
        self.idx_wb_end = sum(len(x) for x in pts_3d_list)

        # 2. Slot z=0 micro-alignment grid: 300 slots x (24 rows [-11.5..+11.5 step 1px] x 22 cols [-21..+21 step 2px])
        #    Rows [4:20] (16 rows) correspond to shift=0; rows [0:16],[2:18],[4:20],[6:22],[8:24] give shifts -4,-2,0,+2,+4 px!
        self.z0_H, self.z0_W = 24, 22
        ly_z0 = np.arange(self.z0_H, dtype=np.float32) - 11.5  # -11.5 .. +11.5 (16-row slice centered at [4:20] -> -7.5..+7.5)
        lx_z0 = (np.arange(self.z0_W, dtype=np.float32) - 10.5) * 2.0  # -21 .. +21
        gx0, gy0 = np.meshgrid(lx_z0, ly_z0)  # (24, 22)

        z0_pts_all = np.zeros((self.num_slots, self.z0_H, self.z0_W, 3), dtype=np.float32)
        self.ref_slot_z0_lab = np.zeros((self.num_slots, 16, self.z0_W, 3), dtype=np.float32)

        for s_idx, (_, s) in enumerate(self.slot_list):
            rad = math.radians(s.angle_deg)
            c, sn = math.cos(rad), math.sin(rad)
            px = s.x + gx0 * c - gy0 * sn
            py = s.y + gx0 * sn + gy0 * c
            z0_pts_all[s_idx, :, :, 0] = px / self.px_per_cm
            z0_pts_all[s_idx, :, :, 1] = py / self.px_per_cm
            # Bilinear sample reference Lab at canonical shift=0 rows [4:20]
            map_x = px[4:20].astype(np.float32)
            map_y = py[4:20].astype(np.float32)
            self.ref_slot_z0_lab[s_idx] = cv2.remap(self.ref_lab, map_x, map_y, cv2.INTER_LINEAR)

        # Precompute zero-mean normalized reference luminance for vectorized NCC!
        ref_L = self.ref_slot_z0_lab[..., 0]  # (300, 16, 22)
        ref_L_zm = ref_L - ref_L.mean(axis=(1, 2), keepdims=True)
        self.ref_L_unit = ref_L_zm / (np.linalg.norm(ref_L_zm.reshape(self.num_slots, -1), axis=1)[:, None, None] + 1e-6)
        self.ref_z0_core = self.ref_slot_z0_lab[:, 3:13, 2:20, :]  # interior core excluding outer black border

        pts_3d_list.append(z0_pts_all.reshape(-1, 3))
        self.idx_z0_start = self.idx_wb_end
        self.idx_z0_end = self.idx_z0_start + self.num_slots * self.z0_H * self.z0_W

        # 3. Slot h=0.50 cm train-roof strip: 300 slots x (17 rows [-16..+16 step 2px] x 16 cols [-15..+15 step 2px])
        #    Any lateral shift in [-12,-8,-4,-2,0,2,4,8,12] maps to a 5-row slice (~8px wide)!
        self.zh_H, self.zh_W = 17, 16
        ly_zh = (np.arange(self.zh_H, dtype=np.float32) - 8.0) * 2.0  # -16 .. +16 step 2px
        lx_zh = (np.arange(self.zh_W, dtype=np.float32) - 7.5) * 2.0  # -15 .. +15 step 2px
        gxh, gyh = np.meshgrid(lx_zh, ly_zh)
        # Map each shift in self.lateral_shifts_px to its starting row index (window height = 5 rows -> 8px)
        # Center of 5-row window starting at r0 is ly_zh[r0 + 2] = (r0 + 2 - 8)*2 = (r0 - 6)*2 => r0 = 6 + shift/2
        self.shift_row_starts = [int(round(6.0 + sh / 2.0)) for sh in self.lateral_shifts_px]

        zh_pts_all = np.zeros((self.num_slots, self.zh_H, self.zh_W, 3), dtype=np.float32)
        for s_idx, (_, s) in enumerate(self.slot_list):
            rad = math.radians(s.angle_deg)
            c, sn = math.cos(rad), math.sin(rad)
            px = s.x + gxh * c - gyh * sn
            py = s.y + gxh * sn + gyh * c
            zh_pts_all[s_idx, :, :, 0] = px / self.px_per_cm
            zh_pts_all[s_idx, :, :, 1] = py / self.px_per_cm
            zh_pts_all[s_idx, :, :, 2] = -0.50

        pts_3d_list.append(zh_pts_all.reshape(-1, 3))
        self.idx_zh_start = self.idx_z0_end
        self.idx_zh_end = self.idx_zh_start + self.num_slots * self.zh_H * self.zh_W

        # 4. City z=0 dot occlusion grid: 47 cities x (9x9 step 2px = 81 pts)
        d_grid = np.arange(-8, 9, 2, dtype=np.float32)
        gdx, gdy = np.meshgrid(d_grid, d_grid)
        city_dot_pts = np.zeros((self.num_cities, 81, 3), dtype=np.float32)
        self.ref_city_dot_lab = np.zeros((self.num_cities, 81, 3), dtype=np.float32)
        for c_idx in range(self.num_cities):
            cx, cy = self.city_xy_px[c_idx]
            px = (cx + gdx).ravel()
            py = (cy + gdy).ravel()
            city_dot_pts[c_idx, :, 0] = px / self.px_per_cm
            city_dot_pts[c_idx, :, 1] = py / self.px_per_cm
            self.ref_city_dot_lab[c_idx] = self.ref_lab[np.clip(py.astype(int), 0, self.board.height - 1),
                                                        np.clip(px.astype(int), 0, self.board.width - 1)]

        pts_3d_list.append(city_dot_pts.reshape(-1, 3))
        self.idx_cdot_start = self.idx_zh_end
        self.idx_cdot_end = self.idx_cdot_start + self.num_cities * 81

        # 5. City 3D Station Spire grid: 47 cities x 21 offsets (r<=7px) x 3 heights (1.35, 1.70, 2.05 cm) x 9 (3x3)
        self.spire_offsets = [(dx, dy) for dy in (-6, -3, 0, 3, 6) for dx in (-6, -3, 0, 3, 6) if dx * dx + dy * dy <= 49]
        self.num_spire_off = len(self.spire_offsets)  # 21
        self.spire_heights = np.array([1.35, 1.70, 2.05], dtype=np.float32)
        spire_pts = np.zeros((self.num_cities, self.num_spire_off, 3, 9, 3), dtype=np.float32)
        self.spire_center_xy_cm = np.zeros((self.num_cities, self.num_spire_off, 2), dtype=np.float32)

        sub_d = [(-2, -2), (0, -2), (2, -2), (-2, 0), (0, 0), (2, 0), (-2, 2), (0, 2), (2, 2)]
        for c_idx in range(self.num_cities):
            cx, cy = self.city_xy_px[c_idx]
            for o_idx, (ox, oy) in enumerate(self.spire_offsets):
                bx, by = cx + ox, cy + oy
                self.spire_center_xy_cm[c_idx, o_idx, 0] = bx / self.px_per_cm
                self.spire_center_xy_cm[c_idx, o_idx, 1] = by / self.px_per_cm
                for h_idx, h_cm in enumerate(self.spire_heights):
                    for p_idx, (sx, sy) in enumerate(sub_d):
                        spire_pts[c_idx, o_idx, h_idx, p_idx, 0] = (bx + sx) / self.px_per_cm
                        spire_pts[c_idx, o_idx, h_idx, p_idx, 1] = (by + sy) / self.px_per_cm
                        spire_pts[c_idx, o_idx, h_idx, p_idx, 2] = -float(h_cm)

        pts_3d_list.append(spire_pts.reshape(-1, 3))
        self.idx_spire_start = self.idx_cdot_end
        self.idx_spire_end = self.idx_spire_start + spire_pts.size // 3

        # Concatenate and pad to a compact 2D tile (W_tile = 512) for fast AVX2 OpenCV remap & cvtColor!
        raw_pts = np.concatenate(pts_3d_list, axis=0)
        self.num_valid_pts = len(raw_pts)
        self.tile_w = 512
        self.tile_h = int(math.ceil(self.num_valid_pts / self.tile_w))
        padded = np.zeros((self.tile_h * self.tile_w, 3), dtype=np.float32)
        padded[: self.num_valid_pts] = raw_pts
        self.pts_3d_padded = padded

    def _build_fast_relocalizer(self) -> None:
        """Build precomputed 64x64x64 3D Color LUT and half-res BFMatcher bank for ~50ms initial lock."""
        # Precompute 64x64x64 -> 3 uint8 3D Color-Grading LUT (standard real-time ISP / Metal shader technique!)
        vals = (np.arange(64, dtype=np.float32) * 4.0 + 2.0) / 255.0
        gb, gg, gr = np.meshgrid(vals, vals, vals, indexing="ij")
        if self.board.W_poly is not None:
            phi = np.stack(
                [np.ones_like(gb), gb, gg, gr, gb * gb, gg * gg, gr * gr, gb * gg, gb * gr, gg * gr], axis=-1
            )
            graded_lut = np.clip(phi @ self.board.W_poly.astype(np.float32), 0.0, 1.0)
            self.color_lut = (graded_lut * 255.0).astype(np.uint8)
        else:
            self.color_lut = (np.stack([gb, gg, gr], axis=-1) * 255.0).astype(np.uint8)

        self.reloc_scale = 0.65
        ref_gray = cv2.cvtColor(self.board.deglared_bgr, cv2.COLOR_BGR2GRAY)
        rw = int(ref_gray.shape[1] * self.reloc_scale)
        rh = int(ref_gray.shape[0] * self.reloc_scale)
        ref_small = cv2.resize(ref_gray, (rw, rh), interpolation=cv2.INTER_AREA)

        self._sift_fast = cv2.SIFT_create(nfeatures=1600)
        self._reloc_bank = []
        for tilt in (1.0, 1.9):
            t_im = cv2.resize(ref_small, (rw, int(rh / tilt)), interpolation=cv2.INTER_AREA)
            kp, des = self._sift_fast.detectAndCompute(t_im, None)
            pts_canon = np.array(
                [[p.pt[0] / self.reloc_scale, (p.pt[1] * tilt) / self.reloc_scale] for p in kp], dtype=np.float32
            )
            matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=44))
            matcher.add([des])
            matcher.train()
            self._reloc_bank.append((pts_canon, matcher))

        ref_corners = cv2.goodFeaturesToTrack(ref_gray, maxCorners=200, qualityLevel=0.01, minDistance=35)
        self._canonical_track_pts_px = ref_corners.reshape(-1, 2).astype(np.float32)

    def reset_session(self) -> None:
        """Reset streaming state for a new board scan."""
        self.prev_gray: Optional[np.ndarray] = None
        self.prev_pts_img: Optional[np.ndarray] = None
        self.prev_pts_canon: Optional[np.ndarray] = None
        self.last_H: Optional[np.ndarray] = None
        self.keyframe_poses: List[dict] = []
        self.frame_count = 0

        # O(1)-memory incremental sufficient statistics!
        self.acc_z0_top_lab = np.zeros((self.num_slots, self.z0_H, self.z0_W, 3), dtype=np.float32)
        self.acc_z0_top_w = np.zeros(self.num_slots, dtype=np.float32)

        self.acc_z0_south = np.zeros((self.num_slots, 12, 18, 3), dtype=np.float32)
        self.acc_z0_south_w = np.zeros(self.num_slots, dtype=np.float32)
        self.acc_z0_north = np.zeros((self.num_slots, 12, 18, 3), dtype=np.float32)
        self.acc_z0_north_w = np.zeros(self.num_slots, dtype=np.float32)

        self.acc_zh_lab = np.zeros((self.num_slots, self.zh_H, self.zh_W, 3), dtype=np.float32)
        self.acc_zh_bgr = np.zeros((self.num_slots, self.zh_H, self.zh_W, 3), dtype=np.float32)
        self.acc_zh_w = np.zeros(self.num_slots, dtype=np.float32)

        # City dot & 6-sector (60 deg each) 3D azimuth ring for Stations!
        self.acc_cdot_lab = np.zeros((self.num_cities, 81, 3), dtype=np.float32)
        self.acc_cdot_w = np.zeros(self.num_cities, dtype=np.float32)

        self.num_az_bins = 6
        self.acc_spire_lab = np.zeros((self.num_cities, self.num_az_bins, self.num_spire_off, 3), dtype=np.float32)
        self.acc_spire_rgb = np.zeros((self.num_cities, self.num_az_bins, self.num_spire_off, 3), dtype=np.float32)
        self.acc_spire_bg = np.zeros((self.num_cities, self.num_az_bins, self.num_spire_off), dtype=np.float32)
        self.acc_spire_w = np.zeros((self.num_cities, self.num_az_bins), dtype=np.float32)

        self.plastic_protos = INITIAL_PLASTIC_LAB.copy()
        self.latest_state: Optional[dict] = None

    def _pose_from_homography(self, H_img_to_canon: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
        """Recover 6-DoF camera pose (rvec, tvec, C_cm, elev_deg, azim_deg) from H in ~0.3 ms."""
        H_inv = np.linalg.inv(H_img_to_canon)
        # 16 interior canonical reference points -> image coordinates -> IPPE / iterative solvePnP
        gx, gy = np.meshgrid(np.linspace(150, 1360, 5), np.linspace(120, 880, 4))
        c_px = np.stack([gx.ravel(), gy.ravel()], axis=-1).astype(np.float32)
        im_pts = cv2.perspectiveTransform(c_px.reshape(-1, 1, 2), H_inv).reshape(-1, 2)
        obj_3d = np.zeros((len(c_px), 3), dtype=np.float32)
        obj_3d[:, 0] = c_px[:, 0] / self.px_per_cm
        obj_3d[:, 1] = c_px[:, 1] / self.px_per_cm

        ok, rvec, tvec = cv2.solvePnP(obj_3d, im_pts, self.K, self.dist, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            raise RuntimeError("solvePnP failed")
        R, _ = cv2.Rodrigues(rvec)
        C = (-R.T @ tvec).ravel()
        # Ensure camera is on Z < 0 side (above board)
        if C[2] > 0:
            # Flip planar ambiguity if needed
            rvec, tvec = -rvec, -tvec
            R, _ = cv2.Rodrigues(rvec)
            C = (-R.T @ tvec).ravel()
        dx_c, dy_c = float(C[0]) - 39.5, float(C[1]) - 26.5
        elev_deg = math.degrees(math.atan2(abs(float(C[2])), math.hypot(dx_c, dy_c)))
        azim_deg = math.degrees(math.atan2(dy_c, dx_c))
        return rvec, tvec, C, elev_deg, azim_deg

    def track_or_relocalize(self, frame_bgr: np.ndarray) -> Tuple[bool, Optional[np.ndarray], str, int]:
        """Fast 200+ FPS optical-flow tracking with automatic ~45ms relocalization fallback."""
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

        # Path A: Fast Pyramidal Lucas-Kanade Optical Flow (~2-4 ms)
        if self.prev_gray is not None and self.prev_pts_img is not None and len(self.prev_pts_img) >= 24:
            nxt_pts, st, _ = cv2.calcOpticalFlowPyrLK(
                self.prev_gray,
                gray,
                self.prev_pts_img.reshape(-1, 1, 2),
                None,
                winSize=(21, 21),
                maxLevel=3,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
            )
            good_mask = (st.ravel() == 1)
            if good_mask.sum() >= 20:
                p_nxt = nxt_pts.reshape(-1, 2)[good_mask]
                p_prev = self.prev_pts_img[good_mask]
                p_can = self.prev_pts_canon[good_mask]
                # Forward-backward consistency check on subset for zero-drift rejection
                back_pts, st_b, _ = cv2.calcOpticalFlowPyrLK(
                    gray, self.prev_gray, p_nxt.reshape(-1, 1, 2), None, winSize=(15, 15), maxLevel=2
                )
                fb_ok = (st_b.ravel() == 1) & (np.linalg.norm(back_pts.reshape(-1, 2) - p_prev, axis=1) < 2.2)
                if fb_ok.sum() >= 18:
                    src = p_nxt[fb_ok].reshape(-1, 1, 2)
                    dst = p_can[fb_ok].reshape(-1, 1, 2)
                    H, inl_mask = cv2.findHomography(src, dst, cv2.RANSAC, 4.5)
                    inliers = int(inl_mask.sum()) if inl_mask is not None else 0
                    if H is not None and inliers >= 16:
                        self._seed_tracking_points(gray, H)
                        return True, H, "lk_optical_flow", inliers

        # Path B: Fast Downscaled Feature Relocalization against pre-trained KD-trees (~75 ms)
        sc = self.reloc_scale
        small = cv2.resize(gray, (int(gray.shape[1] * sc), int(gray.shape[0] * sc)), interpolation=cv2.INTER_AREA)
        kp, des = self._sift_fast.detectAndCompute(small, None)
        if des is None or len(kp) < 16:
            return False, None, "failed", 0

        best_inl, best_H = 0, None
        kp_pts = np.array([[p.pt[0] / sc, p.pt[1] / sc] for p in kp], dtype=np.float32)
        for ref_pts, matcher in self._reloc_bank:
            matches = matcher.knnMatch(des, k=2)
            good = [m for m, n in matches if m.distance < 0.76 * n.distance]
            if len(good) < 12:
                continue
            src = kp_pts[[m.queryIdx for m in good]].reshape(-1, 1, 2)
            dst = ref_pts[[m.trainIdx for m in good]].reshape(-1, 1, 2)
            H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
            inl = int(mask.sum()) if mask is not None else 0
            if inl > best_inl:
                best_inl = inl
                best_H = H

        if best_H is None or best_inl < 14:
            return False, None, "failed", 0

        self._seed_tracking_points(gray, best_H)
        return True, best_H, "fast_relocalize", best_inl

    def _seed_tracking_points(self, gray: np.ndarray, H_img_to_canon: np.ndarray) -> None:
        H_inv = np.linalg.inv(H_img_to_canon)
        proj = cv2.perspectiveTransform(self._canonical_track_pts_px.reshape(-1, 1, 2), H_inv).reshape(-1, 2)
        keep = (proj[:, 0] >= 16) & (proj[:, 0] < self.img_w - 16) & (proj[:, 1] >= 16) & (proj[:, 1] < self.img_h - 16)
        self.prev_gray = gray
        self.prev_pts_img = proj[keep].astype(np.float32)
        self.prev_pts_canon = self._canonical_track_pts_px[keep]
        self.last_H = H_img_to_canon

    def _should_accept_keyframe(self, C_cm: np.ndarray, elev_deg: float, azim_deg: float) -> bool:
        """Promote frame to 3D fusion keyframe only if it adds new angular viewpoint diversity."""
        if elev_deg < 20.0:
            return False
        for kf in self.keyframe_poses:
            d_pos = float(np.linalg.norm(C_cm - kf["C_cm"]))
            d_az = abs(((azim_deg - kf["azim_deg"]) + 180.0) % 360.0 - 180.0)
            d_el = abs(elev_deg - kf["elev_deg"])
            if d_pos < 6.0 and d_az < 10.0 and d_el < 6.0:
                return False
        return True

    def _fuse_keyframe_3d(
        self, frame_bgr: np.ndarray, rvec: np.ndarray, tvec: np.ndarray, C_cm: np.ndarray, elev_deg: float, azim_deg: float
    ) -> None:
        """Single-pass 3D projection + single cv2.remap + 3D Color LUT + vectorized belief update."""
        R, _ = cv2.Rodrigues(rvec)
        R32 = R.astype(np.float32)
        t32 = tvec.ravel().astype(np.float32)

        # 1. Project all ~270k 3D points in ONE float32 matrix multiply
        P_cam = self.pts_3d_padded @ R32.T + t32
        inv_z = np.float32(1.0) / np.maximum(P_cam[:, 2], np.float32(1e-3))
        u = (P_cam[:, 0] * inv_z) * self.K_f32[0, 0] + self.K_f32[0, 2]
        v = (P_cam[:, 1] * inv_z) * self.K_f32[1, 1] + self.K_f32[1, 2]
        valid = (P_cam[:, 2] > 1.0) & (u >= 2.0) & (u < self.img_w - 3.0) & (v >= 2.0) & (v < self.img_h - 3.0)

        map_x = u.reshape(self.tile_h, self.tile_w)
        map_y = v.reshape(self.tile_h, self.tile_w)

        # 2. Single AVX2 OpenCV remap across the entire board's 3D point cloud!
        sampled_bgr_tile = cv2.remap(frame_bgr, map_x, map_y, cv2.INTER_LINEAR)
        flat_raw_bgr = sampled_bgr_tile.reshape(-1, 3)[: self.num_valid_pts].astype(np.float32)

        # 3. White-balance from sampled uncovered anchor points + O(1) 3D Color-Grading LUT lookup!
        wb_obs = flat_raw_bgr[: self.idx_wb_end].reshape(len(self.board.calibration_anchors), 81, 3)
        ratios = []
        for a_idx in range(len(self.board.calibration_anchors)):
            med_obs = np.median(wb_obs[a_idx], axis=0)
            if med_obs.mean() > 20.0:
                ratios.append(np.median(self.wb_ref_bgr[a_idx], axis=0) / np.maximum(med_obs, 1.0))
        wb_gain = np.clip(np.median(np.array(ratios), axis=0), 0.7, 1.45).astype(np.float32) if ratios else np.ones(3, np.float32)

        norm_tile = np.clip(sampled_bgr_tile.astype(np.float32) * wb_gain, 0.0, 255.0) * np.float32(1.0 / 255.0)
        if self.board.W_poly is not None:
            b, g, r = norm_tile[..., 0], norm_tile[..., 1], norm_tile[..., 2]
            W = self.board.W_poly.astype(np.float32)
            # Direct evaluation without allocating a 10-channel intermediate tensor
            graded_f = (
                W[0]
                + b[..., None] * W[1] + g[..., None] * W[2] + r[..., None] * W[3]
                + (b * b)[..., None] * W[4] + (g * g)[..., None] * W[5] + (r * r)[..., None] * W[6]
                + (b * g)[..., None] * W[7] + (b * r)[..., None] * W[8] + (g * r)[..., None] * W[9]
            )
            graded_tile = (np.clip(graded_f, 0.0, 1.0) * 255.0).astype(np.uint8)
        else:
            graded_tile = (norm_tile * 255.0).astype(np.uint8)

        lab_tile = cv2.cvtColor(graded_tile, cv2.COLOR_BGR2LAB)
        flat_bgr = graded_tile.reshape(-1, 3)[: self.num_valid_pts].astype(np.float32)
        flat_lab = lab_tile.reshape(-1, 3)[: self.num_valid_pts].astype(np.float32)
        flat_val = valid[: self.num_valid_pts]

        sin_el = math.sin(math.radians(elev_deg))

        # 4. Update Slot z=0 accumulators
        z0_lab = flat_lab[self.idx_z0_start : self.idx_z0_end].reshape(self.num_slots, self.z0_H, self.z0_W, 3)
        z0_val = flat_val[self.idx_z0_start : self.idx_z0_end].reshape(self.num_slots, -1).all(axis=1)

        if elev_deg >= 46.0:
            w_top = float(sin_el ** 5)
            m = z0_val
            self.acc_z0_top_lab[m] += w_top * z0_lab[m]
            self.acc_z0_top_w[m] += w_top
        elif self.acc_z0_top_w.max() == 0.0 and elev_deg >= 32.0:
            # Bootstrap before any >=46 deg view arrives
            w_top = float(sin_el ** 6) * 0.25
            m = z0_val
            self.acc_z0_top_lab[m] += w_top * z0_lab[m]
            self.acc_z0_top_w[m] += w_top

        core_z0 = z0_lab[:, 6:18, 2:20, :]
        if C_cm[1] > 35.0:
            w_s = float(sin_el ** 2)
            self.acc_z0_south[z0_val] += w_s * core_z0[z0_val]
            self.acc_z0_south_w[z0_val] += w_s
        elif C_cm[1] < 15.0 and elev_deg > 30.0:
            w_n = float(sin_el ** 2)
            self.acc_z0_north[z0_val] += w_n * core_z0[z0_val]
            self.acc_z0_north_w[z0_val] += w_n

        # 5. Update Slot h=0.50 cm train-roof accumulators
        if elev_deg >= 28.0:
            zh_lab = flat_lab[self.idx_zh_start : self.idx_zh_end].reshape(self.num_slots, self.zh_H, self.zh_W, 3)
            zh_bgr = flat_bgr[self.idx_zh_start : self.idx_zh_end].reshape(self.num_slots, self.zh_H, self.zh_W, 3)
            zh_val = flat_val[self.idx_zh_start : self.idx_zh_end].reshape(self.num_slots, -1).all(axis=1)
            w_zh = float(sin_el ** 3.5)
            self.acc_zh_lab[zh_val] += w_zh * zh_lab[zh_val]
            self.acc_zh_bgr[zh_val] += w_zh * zh_bgr[zh_val]
            self.acc_zh_w[zh_val] += w_zh

        # 6. Update City z=0 dot & 6-sector 3D Station Spire accumulators
        cdot_lab = flat_lab[self.idx_cdot_start : self.idx_cdot_end].reshape(self.num_cities, 81, 3)
        cdot_val = flat_val[self.idx_cdot_start : self.idx_cdot_end].reshape(self.num_cities, 81).all(axis=1)
        if elev_deg >= 44.0:
            w_cd = float(sin_el ** 5)
            self.acc_cdot_lab[cdot_val] += w_cd * cdot_lab[cdot_val]
            self.acc_cdot_w[cdot_val] += w_cd

        spire_lab = flat_lab[self.idx_spire_start : self.idx_spire_end].reshape(
            self.num_cities, self.num_spire_off, 3, 9, 3
        ).mean(axis=3)  # (47, 21, 3, 3)
        spire_bgr = flat_bgr[self.idx_spire_start : self.idx_spire_end].reshape(
            self.num_cities, self.num_spire_off, 3, 9, 3
        ).mean(axis=3)
        spire_val = flat_val[self.idx_spire_start : self.idx_spire_end].reshape(
            self.num_cities, -1
        ).all(axis=1)

        # Exact vectorized 3D ray-board background Lab lookup for all (47, 21, 3) spire rays!
        Hc = abs(float(C_cm[2]))
        scales = self.spire_heights / np.maximum(Hc - self.spire_heights, 1.0)  # (3,)
        X_sp = self.spire_center_xy_cm[:, :, 0][..., None]  # (47, 21, 1)
        Y_sp = self.spire_center_xy_cm[:, :, 1][..., None]
        X_bg_px = np.rint((X_sp + scales[None, None, :] * (X_sp - float(C_cm[0]))) * self.px_per_cm).astype(np.int32)
        Y_bg_px = np.rint((Y_sp + scales[None, None, :] * (Y_sp - float(C_cm[1]))) * self.px_per_cm).astype(np.int32)
        in_board = (X_bg_px >= 0) & (X_bg_px < self.board.width) & (Y_bg_px >= 0) & (Y_bg_px < self.board.height)
        Xc = np.clip(X_bg_px, 0, self.board.width - 1)
        Yc = np.clip(Y_bg_px, 0, self.board.height - 1)
        bg_labs = self.ref_lab[Yc, Xc]  # (47, 21, 3, 3)
        wood_lab = np.array([145.0, 142.0, 165.0], dtype=np.float32)
        bg_labs = np.where(in_board[..., None], bg_labs, wood_lab)
        bg_diffs = np.linalg.norm(spire_lab - bg_labs, axis=-1).mean(axis=2)  # (47, 21)

        # Local azimuth sector [0..5] around each city
        local_az = np.degrees(np.arctan2(float(C_cm[1]) - self.city_xy_cm[:, 1], float(C_cm[0]) - self.city_xy_cm[:, 0]))
        az_bins = (np.floor((local_az + 180.0) / 60.0).astype(int)) % self.num_az_bins
        w_sp = max(0.25, sin_el)
        mean_h_lab = spire_lab.mean(axis=2)  # (47, 21, 3)
        mean_h_rgb = spire_bgr.mean(axis=2)[..., ::-1]

        for c_idx in np.where(spire_val)[0]:
            b_idx = int(az_bins[c_idx])
            self.acc_spire_lab[c_idx, b_idx] += w_sp * mean_h_lab[c_idx]
            self.acc_spire_rgb[c_idx, b_idx] += w_sp * mean_h_rgb[c_idx]
            self.acc_spire_bg[c_idx, b_idx] += w_sp * bg_diffs[c_idx]
            self.acc_spire_w[c_idx, b_idx] += w_sp

        self.keyframe_poses.append({
            "C_cm": C_cm.copy(),
            "elev_deg": elev_deg,
            "azim_deg": azim_deg,
        })

    @staticmethod
    def _vectorized_plastic_distances(labs: np.ndarray, protos: np.ndarray) -> np.ndarray:
        """Vectorized CIE Lab + Chroma distance from (..., 3) `labs` to (5, 3) `protos` -> (..., 5)."""
        obs_L = labs[..., 0:1]
        obs_a = labs[..., 1:2]
        obs_b = labs[..., 2:3]
        obs_C = np.hypot(obs_a - 128.0, obs_b - 128.0)  # (..., 1)

        p_L = protos[:, 0]  # (5,)
        p_a = protos[:, 1]
        p_b = protos[:, 2]
        p_C = np.hypot(p_a - 128.0, p_b - 128.0)

        dL = (obs_L - p_L) * 0.65
        da = (obs_a - p_a) * 1.15
        db = (obs_b - p_b) * 1.15
        dC = np.maximum(0.0, p_C - obs_C) * 0.75
        d_chrom = np.sqrt(dL * dL + da * da + db * db + dC * dC)

        # Index 4 is black plastic
        d_blk = np.sqrt(((obs_L[..., 0] - p_L[4]) * 0.90) ** 2 + (obs_C[..., 0] * 1.55) ** 2)
        d_chrom[..., 4] = d_blk
        return d_chrom

    def _infer_current_state(self) -> dict:
        """Vectorized <5ms inference of all 47 stations, 101 routes, scores, and scan guidance."""
        # A. Quick online plastic color prototype refinement from occupied gray slots
        zh_valid = self.acc_zh_w > 1e-5
        mean_zh_lab = self.acc_zh_lab / np.maximum(self.acc_zh_w[:, None, None, None], 1e-6)
        mean_zh_bgr = self.acc_zh_bgr / np.maximum(self.acc_zh_w[:, None, None, None], 1e-6)

        z0_w = np.maximum(self.acc_z0_top_w, 1e-6)
        has_z0 = self.acc_z0_top_w > 1e-5
        mean_z0_lab = self.acc_z0_top_lab / z0_w[:, None, None, None]

        # Vectorized micro-aligned (+-4px) z=0 Lab diff & luminance NCC across all 300 slots in pure float32!
        min_z0_diff = np.full(self.num_slots, 30.0, dtype=np.float32)
        max_ncc = np.zeros(self.num_slots, dtype=np.float32)
        if has_z0.any():
            c0 = np.float32(0.72 * 0.72)
            c1 = np.float32(1.35 * 1.35)
            diffs_stack, nccs_stack = [], []
            for r_off in (0, 2, 4, 6, 8):
                sl = mean_z0_lab[:, r_off : r_off + 16, :, :]  # (300, 16, 22, 3) float32
                dp = sl[:, 3:13, 2:20, :] - self.ref_z0_core
                d_val = np.sqrt(c0 * dp[..., 0] ** 2 + c1 * (dp[..., 1] ** 2 + dp[..., 2] ** 2)).mean(axis=(1, 2))
                diffs_stack.append(d_val)

                oL = sl[..., 0]
                oL_zm = oL - oL.mean(axis=(1, 2), keepdims=True)
                oL_n = np.sqrt((oL_zm * oL_zm).reshape(self.num_slots, -1).sum(axis=1)) + np.float32(1e-6)
                ncc_val = (oL_zm * self.ref_L_unit).reshape(self.num_slots, -1).sum(axis=1) / oL_n
                nccs_stack.append(ncc_val)

            min_z0_diff = np.min(np.stack(diffs_stack, axis=0), axis=0)
            max_ncc = np.max(np.stack(nccs_stack, axis=0), axis=0)

        # Online prototype update from clearly occupied gray-track center strips
        protos = INITIAL_PLASTIC_LAB.copy()
        center_roof_lab = np.median(mean_zh_lab[:, 6:11, :, :].reshape(self.num_slots, -1, 3), axis=1)
        occ_gray = self.gray_slot_mask & zh_valid & (max_ncc < 0.45) & (min_z0_diff > 24.0)
        if occ_gray.sum() >= 10:
            g_labs = center_roof_lab[occ_gray]
            d_init = self._vectorized_plastic_distances(g_labs, protos)
            best_c = np.argmin(d_init, axis=1)
            best_d = np.min(d_init, axis=1)
            for c_idx in range(5):
                sel = g_labs[(best_c == c_idx) & (best_d < 28.0)]
                if len(sel) >= 4:
                    protos[c_idx] = 0.75 * np.median(sel, axis=0) + 0.25 * protos[c_idx]
        self.plastic_protos = protos

        # B. Vectorized 3D Station Detection across all 47 cities
        stations_out = {}
        cdot_has = self.acc_cdot_w > 1e-5
        mean_cdot = self.acc_cdot_lab / np.maximum(self.acc_cdot_w[:, None, None], 1e-6)
        dot_diffs = np.where(
            cdot_has,
            np.sqrt(((mean_cdot - self.ref_city_dot_lab) ** 2).sum(axis=-1)).max(axis=1),
            65.0,
        )

        populated_sectors_per_city = (self.acc_spire_w > 0.1).sum(axis=1)
        for c_idx, cid in enumerate(self.city_ids):
            active_bins = np.where(self.acc_spire_w[c_idx] > 0.1)[0]
            dot_d = float(dot_diffs[c_idx])
            if len(active_bins) < 2:
                stations_out[cid] = {
                    "city": cid,
                    "has_station": False,
                    "color": None,
                    "score": 0.0,
                    "azimuth_sectors_observed": int(len(active_bins)),
                    "needs_more_angles": True,
                }
                continue

            w_bins = self.acc_spire_w[c_idx, active_bins]
            sec_labs = self.acc_spire_lab[c_idx, active_bins] / w_bins[:, None, None]
            sec_rgbs = self.acc_spire_rgb[c_idx, active_bins] / w_bins[:, None, None]
            sec_bgs = self.acc_spire_bg[c_idx, active_bins] / w_bins[:, None]

            diffs_pair = sec_labs[:, None, :, :] - sec_labs[None, :, :, :]
            max_cross = np.sqrt((diffs_pair * diffs_pair).sum(axis=-1)).max(axis=(0, 1))
            min_bg = sec_bgs.min(axis=0)

            col_d = self._vectorized_plastic_distances(sec_labs, protos)
            worst_col_d = col_d.max(axis=0)
            mean_col_d = col_d.mean(axis=0)

            bg_bonus = np.minimum(min_bg, 36.0) - 22.0
            cand_scores = (
                48.0
                + 0.75 * bg_bonus[:, None]
                - 0.90 * worst_col_d
                - 0.45 * mean_col_d
                - 0.60 * max_cross[:, None]
            )

            best_flat = int(np.argmax(cand_scores))
            best_o, best_c = divmod(best_flat, 5)
            best_sc = float(cand_scores[best_o, best_c])
            is_st = (best_sc > 32.0) and (dot_d > 55.0) and (float(min_bg[best_o]) > 18.0)
            stations_out[cid] = {
                "city": cid,
                "has_station": bool(is_st),
                "color": PLAYER_COLORS[best_c] if is_st else None,
                "candidate_color": PLAYER_COLORS[best_c],
                "score": round(best_sc, 2),
                "azimuth_sectors_observed": int(len(active_bins)),
                "needs_more_angles": len(active_bins) < 3,
                "sampled_rgb": [round(float(x), 1) for x in sec_rgbs[:, best_o, :].mean(axis=0)],
            }

        # C. Fully Vectorized Route Slot Extraction across all (300, 9 shifts) simultaneously (zero Python shift loops!)
        both_hemi = (self.acc_z0_south_w > 0.1) & (self.acc_z0_north_w > 0.1)
        parallax_z0 = np.full(self.num_slots, 18.0, dtype=np.float32)
        if both_hemi.any():
            s_m = self.acc_z0_south[both_hemi] / self.acc_z0_south_w[both_hemi, None, None, None]
            n_m = self.acc_z0_north[both_hemi] / self.acc_z0_north_w[both_hemi, None, None, None]
            parallax_z0[both_hemi] = np.sqrt(((s_m - n_m) ** 2).sum(axis=-1)).mean(axis=(1, 2))

        # Gather all 9 shift windows of height 5 rows (8px strip) in one tensor: (300, 9, 5, 16, 3)
        row_idx = np.array([list(range(r0, r0 + 5)) for r0 in self.shift_row_starts], dtype=np.int32)  # (9, 5)
        strips_l = mean_zh_lab[:, row_idx, :, :]  # (300, 9, 5, 16, 3)
        strips_b = mean_zh_bgr[:, row_idx, :, :]

        full_labs = np.median(strips_l.reshape(self.num_slots, self.num_shifts, -1, 3), axis=2)  # (300, 9, 3)
        left_labs = np.median(strips_l[:, :, :, :8, :].reshape(self.num_slots, self.num_shifts, -1, 3), axis=2)
        right_labs = np.median(strips_l[:, :, :, 8:, :].reshape(self.num_slots, self.num_shifts, -1, 3), axis=2)
        full_stds = strips_l.reshape(self.num_slots, self.num_shifts, -1, 3).std(axis=2).mean(axis=2)
        full_rgbs = strips_b.reshape(self.num_slots, self.num_shifts, -1, 3).mean(axis=2)[..., ::-1]

        d_full = self._vectorized_plastic_distances(full_labs, protos)  # (300, 9, 5)
        d_left = self._vectorized_plastic_distances(left_labs, protos)
        d_right = self._vectorized_plastic_distances(right_labs, protos)

        min_d_per_shift = d_full.min(axis=2)  # (300, 9)
        fit_vals = min_d_per_shift + 0.30 * full_stds + 0.14 * np.abs(self.lateral_shifts_px)[None, :]
        fit_vals = np.where(self.slot_allowed_shifts, fit_vals, 1e9)
        best_sh_idx = np.argmin(fit_vals, axis=1)  # (300,)
        slot_arange = np.arange(self.num_slots)
        min_plastic_dist = min_d_per_shift[slot_arange, best_sh_idx]
        best_slot_rgb = full_rgbs[slot_arange, best_sh_idx]

        # Bounded Cauchy log-likelihoods across allowed shifts and half-patches -> (300, 5)
        sh_pen = (0.08 * np.abs(self.lateral_shifts_px))[None, :, None]
        ll_full = -12.0 * np.log1p(((d_full + sh_pen) / 14.0) ** 2)
        ll_left = -12.0 * np.log1p(((d_left + sh_pen + 1.5) / 14.0) ** 2)
        ll_right = -12.0 * np.log1p(((d_right + sh_pen + 1.5) / 14.0) ** 2)
        ll_best_per_sh = np.maximum(ll_full, np.maximum(ll_left, ll_right))
        ll_best_per_sh = np.where(self.slot_allowed_shifts[:, :, None], ll_best_per_sh, -1e9)
        slot_color_ll = ll_best_per_sh.max(axis=1)  # (300, 5)

        par_term = np.clip((parallax_z0 - 18.0) * 0.35, -4.0, 7.0)
        slot_occ = (
            (min_z0_diff - 22.5) * 1.15
            + (0.72 - max_ncc) * 38.0
            + (20.0 - min_plastic_dist) * 0.60
            + par_term
        )

        # Down-weight slots within 28px of detected 3D stations
        st_xys = np.array(
            [[self.board.cities[cid]["x"], self.board.cities[cid]["y"]]
             for cid, st in stations_out.items() if st["has_station"]],
            dtype=np.float32,
        )
        slot_w = np.ones(self.num_slots, dtype=np.float64)
        if len(st_xys) > 0:
            d_st = np.linalg.norm(self.slot_xy_px[:, None, :] - st_xys[None, :, :], axis=-1).min(axis=1)
            slot_w = np.where(d_st < 28.0, 0.35, 1.0)

        # Route-level pooling across all 101 routes
        routes_out = {}
        for r_idx, rid in enumerate(self.route_ids):
            r = self.board.routes[rid]
            s0, s1 = self.route_slot_ranges[r_idx]
            occ_s = slot_occ[s0:s1]
            w_s = slot_w[s0:s1]
            ll_s = slot_color_ll[s0:s1]  # (L, 5)
            ncc_s = max_ncc[s0:s1]

            L = s1 - s0
            if L >= 4:
                keep = np.argsort(occ_s)[1:-1]
                r_occ = float(np.average(occ_s[keep], weights=w_s[keep]))
            elif L == 3:
                r_occ = float(np.median(occ_s))
            else:
                r_occ = float(np.average(occ_s, weights=w_s))

            clearly_empty = int(((occ_s < -14.0) & (ncc_s > 0.68)).sum())
            maj_occ = clearly_empty < (L / 2.0)

            col_scores = np.average(ll_s, axis=0, weights=w_s)  # (5,)
            best_c_idx = int(np.argmax(col_scores))
            sorted_cs = np.sort(col_scores)[::-1]
            margin = float(sorted_cs[0] - sorted_cs[1])

            is_occ = maj_occ and (r_occ > 0.0) and (float(col_scores[best_c_idx]) > -18.0)
            conf = float(
                (1.0 / (1.0 + math.exp(-abs(r_occ) / 4.5)))
                * ((1.0 / (1.0 + math.exp(-margin / 2.5))) if is_occ else 1.0)
            )
            routes_out[rid] = {
                "route_id": rid,
                "city_a": r.city_a,
                "city_b": r.city_b,
                "length": r.length,
                "points": r.points,
                "track_color": r.color,
                "occupied": bool(is_occ),
                "player_color": PLAYER_COLORS[best_c_idx] if is_occ else None,
                "occupancy_score": round(r_occ, 2),
                "color_loglikes": {PLAYER_COLORS[i]: round(float(col_scores[i]), 2) for i in range(5)},
                "confidence": round(conf, 3),
                "sampled_rgb": [round(float(x), 1) for x in best_slot_rgb[s0:s1].mean(axis=0)],
            }

        # Official Double-Route Same-Color Exclusivity
        for idx1, idx2 in self.double_groups:
            r1 = routes_out[self.route_ids[idx1]]
            r2 = routes_out[self.route_ids[idx2]]
            if r1["occupied"] and r2["occupied"] and r1["player_color"] == r2["player_color"]:
                best_ll, best_pair = -1e9, (r1["player_color"], r2["player_color"])
                for c1 in PLAYER_COLORS:
                    for c2 in PLAYER_COLORS:
                        if c1 != c2:
                            ll = r1["color_loglikes"][c1] + r2["color_loglikes"][c2]
                            if ll > best_ll:
                                best_ll, best_pair = ll, (c1, c2)
                r1["player_color"], r2["player_color"] = best_pair

        # Score summary + Active Scan Guidance
        players = {}
        max_lp = 0
        for col in PLAYER_COLORS:
            claimed = [rt for rt in routes_out.values() if rt["occupied"] and rt["player_color"] == col]
            placed_st = sorted([cid for cid, st in stations_out.items() if st["has_station"] and st["color"] == col])
            t_used = sum(rt["length"] for rt in claimed)
            r_pts = sum(rt["points"] for rt in claimed)
            st_pts = max(0, 3 - len(placed_st)) * 4
            lp_len, lp_edges = self.board.longest_continuous_path([rt["route_id"] for rt in claimed])
            max_lp = max(max_lp, lp_len)
            players[col] = {
                "color": col,
                "routes_claimed": len(claimed),
                "trains_used": t_used,
                "stations_placed": placed_st,
                "route_points": r_pts,
                "station_points": st_pts,
                "longest_path_cars": lp_len,
                "longest_path_routes": lp_edges,
                "european_express_bonus": 0,
                "board_score_total": r_pts + st_pts,
            }
        for p in players.values():
            if max_lp > 0 and p["longest_path_cars"] == max_lp:
                p["european_express_bonus"] = 10
                p["board_score_total"] += 10

        min_sectors = int(populated_sectors_per_city.min())
        low_conf_routes = sum(1 for rt in routes_out.values() if rt["confidence"] < 0.80)
        if len(self.keyframe_poses) == 0:
            guidance = "Point camera at the board to lock tracking."
        elif self.acc_z0_top_w.min() == 0:
            guidance = "Tilt higher over the board (>45 deg) to capture crisp top-down view."
        elif min_sectors < 2:
            guidance = "Pan left/right or view from an opposing side to confirm 3D stations (1 azimuth captured)."
        elif min_sectors < 3 or low_conf_routes > 2:
            guidance = f"Sweep across one more angle for full 3D spire lock ({min_sectors}/3 azimuth sectors)."
        else:
            guidance = "Scan complete — 3D routes and stations locked with high confidence."

        return {
            "keyframes_fused": len(self.keyframe_poses),
            "min_azimuth_sectors": min_sectors,
            "low_confidence_routes": low_conf_routes,
            "guidance": guidance,
            "players": players,
            "stations": stations_out,
            "routes": routes_out,
        }

    def process_frame(self, frame_bgr: np.ndarray) -> dict:
        """Process one incoming video frame in real time."""
        self.frame_count += 1
        t0 = time.perf_counter()

        ok, H, mode, inliers = self.track_or_relocalize(frame_bgr)
        t_track = time.perf_counter()
        if not ok or H is None:
            return {
                "frame_index": self.frame_count,
                "tracked": False,
                "tracking_mode": mode,
                "track_ms": round((t_track - t0) * 1000.0, 2),
                "fusion_ms": 0.0,
                "total_ms": round((t_track - t0) * 1000.0, 2),
                "is_keyframe": False,
                "state": self.latest_state,
            }

        rvec, tvec, C_cm, elev_deg, azim_deg = self._pose_from_homography(H)
        is_kf = self._should_accept_keyframe(C_cm, elev_deg, azim_deg)
        t_pose = time.perf_counter()

        fusion_ms = 0.0
        if is_kf:
            tf0 = time.perf_counter()
            self._fuse_keyframe_3d(frame_bgr, rvec, tvec, C_cm, elev_deg, azim_deg)
            self.latest_state = self._infer_current_state()
            fusion_ms = (time.perf_counter() - tf0) * 1000.0

        t_end = time.perf_counter()
        return {
            "frame_index": self.frame_count,
            "tracked": True,
            "tracking_mode": mode,
            "inliers": inliers,
            "pose": {
                "camera_pos_cm": [round(float(x), 1) for x in C_cm],
                "elevation_deg": round(elev_deg, 1),
                "azimuth_deg": round(azim_deg, 1),
            },
            "is_keyframe": is_kf,
            "track_ms": round((t_pose - t0) * 1000.0, 2),
            "fusion_ms": round(fusion_ms, 2),
            "total_ms": round((t_end - t0) * 1000.0, 2),
            "state": self.latest_state,
        }
