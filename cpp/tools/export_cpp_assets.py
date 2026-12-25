"""Export compact binary board bundle (europe_board.ttrb) and realistic ARFrame test streams for the C++23 PoC."""

import json
import math
import os
import struct
import sys
import cv2
import numpy as np

sys.path.insert(0, "/home/antigravity/ttr-europe")
from board_model import EuropeBoardModel
from classify_game import MultiViewGameClassifier

OUT_DATA_DIR = "/home/antigravity/ttr-europe/cpp/data"
IMG_DIR = "/home/antigravity/upload/751815cc-8277-4e0f-bae9-485667f02476"
GT_JSON = "/home/antigravity/ttr-europe/output/game_state.json"
os.makedirs(OUT_DATA_DIR, exist_ok=True)

# 1. Verify exact pure-math BGR -> OpenCV 8-bit Lab equivalence so C++23 matches 100%
rng = np.random.default_rng(0)
test_bgr = rng.integers(0, 256, size=(1000, 1, 3), dtype=np.uint8)
cv_lab = cv2.cvtColor(test_bgr, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)

lin = np.where(
    test_bgr.reshape(-1, 3) / 255.0 <= 0.04045,
    (test_bgr.reshape(-1, 3) / 255.0) / 12.92,
    ((test_bgr.reshape(-1, 3) / 255.0 + 0.055) / 1.055) ** 2.4,
)
B_l, G_l, R_l = lin[:, 0], lin[:, 1], lin[:, 2]
X = (0.412453 * R_l + 0.357580 * G_l + 0.180423 * B_l) / 0.950456
Y = 0.212671 * R_l + 0.715160 * G_l + 0.072169 * B_l
Z = (0.019334 * R_l + 0.119193 * G_l + 0.950227 * B_l) / 1.088754
fX = np.where(X > 0.008856, np.cbrt(X), 7.787 * X + 16.0 / 116.0)
fY = np.where(Y > 0.008856, np.cbrt(Y), 7.787 * Y + 16.0 / 116.0)
fZ = np.where(Z > 0.008856, np.cbrt(Z), 7.787 * Z + 16.0 / 116.0)
L_m = np.where(Y > 0.008856, 116.0 * fY - 16.0, 903.3 * Y) * (255.0 / 100.0)
a_m = 500.0 * (fX - fY) + 128.0
b_m = 200.0 * (fY - fZ) + 128.0
my_lab = np.stack([L_m, a_m, b_m], axis=-1)
max_lab_err = np.abs(cv_lab - np.rint(my_lab)).max()
print(f"Verified pure-math sRGB->Lab vs OpenCV uint8 Lab: max error = {max_lab_err:.2f} LSB")
assert max_lab_err <= 1.0

# 2. Export europe_board.ttrb binary bundle for zero-dependency C++23 core
m = EuropeBoardModel()
COLOR_ENUM = {
    "gray": 0, "blue": 1, "green": 2, "yellow": 3, "red": 4,
    "black": 5, "white": 6, "orange": 7, "pink": 8,
}

city_ids = list(m.cities.keys())
city_idx_map = {cid: i for i, cid in enumerate(city_ids)}
route_ids = list(m.routes.keys())

ref_lab_u8 = cv2.cvtColor(m.canonical_bgr, cv2.COLOR_BGR2LAB)  # (1000, 1510, 3) uint8
# Downsample ref_lab by 2x (755 x 500 x 3 = 1.13 MB) for compact iOS bundle & fast L3-cached 3D ray background lookup!
ref_lab_half = cv2.resize(ref_lab_u8, (m.width // 2, m.height // 2), interpolation=cv2.INTER_AREA)
ref_deg_f32 = m.deglared_bgr.astype(np.float32)

ttrb_path = os.path.join(OUT_DATA_DIR, "europe_board.ttrb")
with open(ttrb_path, "wb") as f:
    # Magic + version + canonical dims + half_ref dims + counts
    num_slots = sum(m.routes[rid].length for rid in route_ids)
    num_anchors = len(m.calibration_anchors)
    f.write(struct.pack(
        "<4sIIIIIIII",
        b"TTRB", 1, m.width, m.height,
        ref_lab_half.shape[1], ref_lab_half.shape[0],
        len(city_ids), len(route_ids), num_slots,
    ))
    f.write(struct.pack("<I", num_anchors))

    # W_poly: (10, 3) float32
    W_poly = m.W_poly.astype(np.float32)
    assert W_poly.shape == (10, 3)
    f.write(W_poly.tobytes())

    # Half-res reference Lab map: (500, 755, 3) uint8
    f.write(ref_lab_half.tobytes())

    # White-balance anchors: 6 anchors, each (x, y, w, h, ref_median_B, ref_median_G, ref_median_R) float32
    for anc in m.calibration_anchors:
        ax, ay, aw, ah = anc["x"], anc["y"], anc["width"], anc["height"]
        patch = ref_deg_f32[ay - ah // 2 : ay + ah // 2, ax - aw // 2 : ax + aw // 2]
        med_bgr = np.median(patch.reshape(-1, 3), axis=0).astype(np.float32)
        f.write(struct.pack("<fffffff", float(ax), float(ay), float(aw), float(ah),
                            float(med_bgr[0]), float(med_bgr[1]), float(med_bgr[2])))

    # Cities: 47 cities, each fixed 32-byte name + (x, y) float32 + pre-sampled 81x3 ref_city_dot_lab float32
    d_grid = np.arange(-8, 9, 2, dtype=np.float32)
    gdx, gdy = np.meshgrid(d_grid, d_grid)
    ref_lab_f32 = ref_lab_u8.astype(np.float32)
    for cid in city_ids:
        c = m.cities[cid]
        name_bytes = cid.encode("utf-8")[:31].ljust(32, b"\x00")
        f.write(name_bytes)
        f.write(struct.pack("<ff", float(c["x"]), float(c["y"])))
        px = np.clip((c["x"] + gdx).ravel().astype(int), 0, m.width - 1)
        py = np.clip((c["y"] + gdy).ravel().astype(int), 0, m.height - 1)
        dot_lab = ref_lab_f32[py, px].astype(np.float32)  # (81, 3)
        f.write(dot_lab.tobytes())

    # Partner double-route mapping
    by_grp = {}
    for r_idx, rid in enumerate(route_ids):
        r = m.routes[rid]
        if r.double_route_group:
            by_grp.setdefault(r.double_route_group, []).append(r_idx)
    partner_idx = [-1] * len(route_ids)
    for idxs in by_grp.values():
        if len(idxs) == 2:
            partner_idx[idxs[0]] = idxs[1]
            partner_idx[idxs[1]] = idxs[0]

    # Routes & Slots
    # Precompute reference z=0 slot patch (16 x 22 x 3) float32 for every slot
    lx_z0 = (np.arange(22, dtype=np.float32) - 10.5) * 2.0
    ly_z0_ref = np.arange(16, dtype=np.float32) - 7.5
    gx0, gy0 = np.meshgrid(lx_z0, ly_z0_ref)

    slot_cursor = 0
    all_slots_to_write = []
    for r_idx, rid in enumerate(route_ids):
        r = m.routes[rid]
        rid_bytes = rid.encode("utf-8")[:39].ljust(40, b"\x00")
        ca_i = city_idx_map[r.city_a]
        cb_i = city_idx_map[r.city_b]
        p_i = partner_idx[r_idx]
        # Determine lateral shift sign restriction: -1 means shifts <= +2px, +1 means shifts >= -2px, 0 means all [-12..+12]
        shift_dir_limit = 0
        if p_i >= 0:
            p_r = m.routes[route_ids[p_i]]
            s0, p0 = r.slots[0], p_r.slots[0]
            rad0 = math.radians(s0.angle_deg)
            nx0, ny0 = -math.sin(rad0), math.cos(rad0)
            dot_p = (p0.x - s0.x) * nx0 + (p0.y - s0.y) * ny0
            shift_dir_limit = -1 if dot_p > 0 else 1

        f.write(rid_bytes)
        f.write(struct.pack(
            "<iiiiiiiii",
            ca_i, cb_i, r.length, r.points, COLOR_ENUM[r.color],
            int(r.is_tunnel), r.locomotives, p_i, shift_dir_limit,
        ))
        f.write(struct.pack("<II", slot_cursor, r.length))
        for s in r.slots:
            rad = math.radians(s.angle_deg)
            cs, sn = math.cos(rad), math.sin(rad)
            map_x = (s.x + gx0 * cs - gy0 * sn).astype(np.float32)
            map_y = (s.y + gx0 * sn + gy0 * cs).astype(np.float32)
            ref_patch = cv2.remap(ref_lab_f32, map_x, map_y, cv2.INTER_LINEAR)  # (16, 22, 3)
            all_slots_to_write.append((r_idx, s.x, s.y, s.angle_deg, ref_patch))
            slot_cursor += 1

    for r_idx, sx, sy, sang, ref_patch in all_slots_to_write:
        f.write(struct.pack("<Ifff", r_idx, float(sx), float(sy), float(sang)))
        f.write(ref_patch.astype(np.float32).tobytes())

    # Destination Tickets: 46 official Europe tickets (40 regular + 6 blue long routes)
    with open("/home/antigravity/ttr-europe/assets/europe_board.json", "r", encoding="utf-8") as jf:
        eb_raw = json.load(jf)
    tickets_raw = eb_raw["destination_tickets"]
    f.write(struct.pack("<I", len(tickets_raw)))
    for tk in tickets_raw:
        tid_bytes = tk["id"].encode("utf-8")[:39].ljust(40, b"\x00")
        ca_i = city_idx_map[tk["city_a"]]
        cb_i = city_idx_map[tk["city_b"]]
        pts = int(tk["points"])
        is_long = 1 if tk["is_long_route"] else 0
        f.write(tid_bytes)
        f.write(struct.pack("<iiii", ca_i, cb_i, pts, is_long))

print(f"Exported binary board asset: {ttrb_path} ({os.path.getsize(ttrb_path) / 1024:.1f} KB, {len(tickets_raw)} tickets)")

# 3. Export ground-truth benchmark file for C++23 automated test verification
with open(GT_JSON, "r", encoding="utf-8") as f:
    gt = json.load(f)

PLAYER_ENUM = {None: 0, "blue": 1, "green": 2, "yellow": 3, "red": 4, "black": 5}
gt_bin_path = os.path.join(OUT_DATA_DIR, "ground_truth.bin")
with open(gt_bin_path, "wb") as f:
    for cid in city_ids:
        st = gt["stations"][cid]
        c_val = PLAYER_ENUM[st["color"] if st["has_station"] else None]
        f.write(struct.pack("<B", c_val))
    for rid in route_ids:
        rt = gt["routes"][rid]
        c_val = PLAYER_ENUM[rt["player_color"] if rt["occupied"] else None]
        f.write(struct.pack("<B", c_val))

if os.path.exists(os.path.join(OUT_DATA_DIR, "full_board_stream.bin")) and os.path.exists(os.path.join(OUT_DATA_DIR, "closeup_pan_stream.bin")):
    print("ARFrame test streams already exist; skipping SIFT recalibration.")
    sys.exit(0)

# 4. Calibrate exact 3D camera poses for the 7 real game photos (simulating ARKit's 6-DoF ARFrame stream!)
clf = MultiViewGameClassifier(m)
game_names = ["IMG_0243.jpg", "IMG_0237.jpg", "IMG_0238.jpg", "IMG_0242.jpg", "IMG_0241.jpg", "IMG_0239.jpg", "IMG_0240.jpg"]
ref_names = ["IMG_0244.jpg", "IMG_0245.jpg"]
all_paths = [os.path.join(IMG_DIR, n) for n in game_names + ref_names]
K, rms, all_views = clf.calibrate_views(all_paths)
view_by_name = {v["name"]: v for v in all_views}


def write_ar_stream(stream_path, frame_entries):
    """Write sequence of posed raw BGR24 frames mimicking iOS ARKit ARFrame callbacks."""
    with open(stream_path, "wb") as f:
        f.write(struct.pack("<4sI", b"ARST", len(frame_entries)))
        for label, img_bgr, K_mat, R_mat, t_vec in frame_entries:
            h_im, w_im = img_bgr.shape[:2]
            lbl_b = label.encode("utf-8")[:47].ljust(48, b"\x00")
            f.write(lbl_b)
            f.write(struct.pack("<II", w_im, h_im))
            f.write(np.asarray(K_mat, dtype=np.float32).reshape(9).tobytes())
            f.write(np.asarray(R_mat, dtype=np.float32).reshape(9).tobytes())
            f.write(np.asarray(t_vec, dtype=np.float32).reshape(3).tobytes())
            f.write(np.ascontiguousarray(img_bgr, dtype=np.uint8).tobytes())
    print(f"Exported ARFrame stream: {stream_path} ({len(frame_entries)} frames, {os.path.getsize(stream_path)/(1024*1024):.1f} MB)")


# Stream A: Full-board sweep with realistic imperfections:
# - Frame 1: IMG_0243 (South 64 deg) -> accepted
# - Frame 2: Motion-blurred transit frame! -> must be REJECTED by C++23 Sobel sharpness gate!
# - Frame 3: IMG_0237 (South 56 deg) -> accepted
# - Frame 4: IMG_0238 (Southwest 43 deg) -> accepted
# - Frame 5: IMG_0242 (North 42 deg) -> accepted -> SHOULD TRIGGER `ready_to_score = TRUE` (enough data!)
# - Frame 6: IMG_0241 (North 41.5 deg duplicate angle) -> must be SKIPPED by C++23 angular novelty gate!
# - Frame 7: IMG_0239 (North 26 deg)
v237 = view_by_name["IMG_0237.jpg"]
blurred_transit = cv2.GaussianBlur(v237["raw"], (25, 25), 7.5)
# Motion directional streak blur
kernel_mb = np.zeros((21, 21), dtype=np.float32)
kernel_mb[10, :] = 1.0 / 21.0
blurred_transit = cv2.filter2D(blurred_transit, -1, kernel_mb)

stream_a = [
    ("IMG_0243_South_Top",       view_by_name["IMG_0243.jpg"]["raw"], K, view_by_name["IMG_0243.jpg"]["R"], view_by_name["IMG_0243.jpg"]["tvec"]),
    ("IMG_0237_MotionBlurred",   blurred_transit,                     K, v237["R"],                         v237["tvec"]),
    ("IMG_0237_South_Mid",       v237["raw"],                         K, v237["R"],                         v237["tvec"]),
    ("IMG_0238_Southwest_Diag",  view_by_name["IMG_0238.jpg"]["raw"], K, view_by_name["IMG_0238.jpg"]["R"], view_by_name["IMG_0238.jpg"]["tvec"]),
    ("IMG_0242_North_Oblique",   view_by_name["IMG_0242.jpg"]["raw"], K, view_by_name["IMG_0242.jpg"]["R"], view_by_name["IMG_0242.jpg"]["tvec"]),
    ("IMG_0241_North_Duplicate", view_by_name["IMG_0241.jpg"]["raw"], K, view_by_name["IMG_0241.jpg"]["R"], view_by_name["IMG_0241.jpg"]["tvec"]),
    ("IMG_0239_North_Low",       view_by_name["IMG_0239.jpg"]["raw"], K, view_by_name["IMG_0239.jpg"]["R"], view_by_name["IMG_0239.jpg"]["tvec"]),
]
write_ar_stream(os.path.join(OUT_DATA_DIR, "full_board_stream.bin"), stream_a)

# Stream B: Close-up Partial-Board Sweep!
# Simulate a phone held closer to the board (600x460 crop sub-frustums — each frame sees ONLY ~35% of Europe!)
# When you crop [x0:x0+cw, y0:y0+ch] from a camera image with intrinsics K, the exact pinhole intrinsics of the crop
# are simply K_crop = K with principal point shifted to (cx - x0, cy - y0), with the EXACT same (R, t)!
cw, ch = 600, 460
quad_crops = [
    ("NW_Closeup", 40,  30),
    ("NE_Closeup", 400, 30),
    ("SW_Closeup", 40,  290),
    ("SE_Closeup", 400, 290),
    ("Center_Closeup", 212, 154),
]
stream_b = []
for src_tag, vname in [("South", "IMG_0243.jpg"), ("SW", "IMG_0238.jpg"), ("North", "IMG_0242.jpg")]:
    v = view_by_name[vname]
    for qtag, x0, y0 in quad_crops:
        crop = v["raw"][y0 : y0 + ch, x0 : x0 + cw].copy()
        Kc = K.copy()
        Kc[0, 2] -= x0
        Kc[1, 2] -= y0
        stream_b.append((f"{src_tag}_{qtag}", crop, Kc, v["R"], v["tvec"]))

write_ar_stream(os.path.join(OUT_DATA_DIR, "closeup_pan_stream.bin"), stream_b)
