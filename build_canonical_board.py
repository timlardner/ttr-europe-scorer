import os
import cv2
import numpy as np

UPLOAD_DIR = "/home/antigravity/upload/751815cc-8277-4e0f-bae9-485667f02476"
REF_MAP_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/d3555e0b-eb7c-45c0-93bc-aecc77e1d77b/scratch/ref/map.jpg"
OUT_DIR = "/home/antigravity/ttr-europe/assets"
SCRATCH_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/d3555e0b-eb7c-45c0-93bc-aecc77e1d77b/scratch"

os.makedirs(OUT_DIR, exist_ok=True)
CANON_W, CANON_H = 1510, 1000

studio_ref = cv2.imread(REF_MAP_PATH)
studio_canon = cv2.resize(studio_ref, (CANON_W, CANON_H), interpolation=cv2.INTER_CUBIC)
studio_gray = cv2.cvtColor(studio_canon, cv2.COLOR_BGR2GRAY)

sift = cv2.SIFT_create(nfeatures=8000)
kp_ref, des_ref = sift.detectAndCompute(studio_gray, None)
flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=80))


def warp_to_canonical(img_path, target_gray=None):
    img = cv2.imread(img_path)
    gray = cv2.cvtColor(img, cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if False else cv2.COLOR_BGR2GRAY)
    kp, des = sift.detectAndCompute(gray, None)

    ref_k, ref_d = (kp_ref, des_ref)
    if target_gray is not None:
        ref_k, ref_d = sift.detectAndCompute(target_gray, None)

    matches = flann.knnMatch(des, ref_d, k=2)
    good = [m for m, n in matches if m.distance < 0.72 * n.distance]
    src_pts = np.float32([kp[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst_pts = np.float32([ref_k[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 4.0)
    warped = cv2.warpPerspective(img, H, (CANON_W, CANON_H), flags=cv2.INTER_CUBIC)
    valid = cv2.warpPerspective(
        np.ones((img.shape[0], img.shape[1]), dtype=np.uint8) * 255,
        H,
        (CANON_W, CANON_H),
        flags=cv2.INTER_NEAREST,
    )
    # Erode valid mask by 3px to avoid interpolation border black fringes
    valid = cv2.erode(valid, np.ones((5, 5), np.uint8), iterations=1) > 0
    return warped, valid, H


w244, v244, H244 = warp_to_canonical(os.path.join(UPLOAD_DIR, "IMG_0244.jpg"))
w244_gray = cv2.cvtColor(w244, cv2.COLOR_BGR2GRAY)
w245, v245, H245 = warp_to_canonical(os.path.join(UPLOAD_DIR, "IMG_0245.jpg"), target_gray=w244_gray)

criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-5)
w245_gray = cv2.cvtColor(w245, cv2.COLOR_BGR2GRAY)
warp_ecc = np.eye(3, dtype=np.float32)
try:
    cc, warp_ecc = cv2.findTransformECC(
        cv2.GaussianBlur(w244_gray, (5, 5), 0),
        cv2.GaussianBlur(w245_gray, (5, 5), 0),
        warp_ecc,
        cv2.MOTION_HOMOGRAPHY,
        criteria,
    )
    w245 = cv2.warpPerspective(
        w245, warp_ecc, (CANON_W, CANON_H), flags=cv2.INTER_CUBIC + cv2.WARP_INVERSE_MAP
    )
    v245 = cv2.warpPerspective(
        (v245.astype(np.uint8) * 255),
        warp_ecc,
        (CANON_W, CANON_H),
        flags=cv2.INTER_NEAREST + cv2.WARP_INVERSE_MAP,
    ) > 0
except cv2.error as e:
    print("ECC fallback:", e)

f244 = w244.astype(np.float32)
f245 = w245.astype(np.float32)
lum244 = f244.mean(axis=2)
lum245 = f245.mean(axis=2)
both_valid = v244 & v245
valid_mid = both_valid & (lum244 > 40) & (lum244 < 200) & (lum245 > 40) & (lum245 < 200)
gain = np.median(f244[valid_mid] / np.maximum(f245[valid_mid], 1.0), axis=0)
f245_matched = np.clip(f245 * gain, 0, 255)

# Fill invalid border pixels seamlessly before smoothing difference
f244_safe = np.where(v244[..., None], f244, f245_matched)
f245_safe = np.where(v245[..., None], f245_matched, f244)

diff = f244_safe.mean(axis=2) - f245_safe.mean(axis=2)
diff_smooth = cv2.GaussianBlur(diff, (31, 31), 8.0)
w_use_245 = 1.0 / (1.0 + np.exp(-diff_smooth / 6.0))
# Enforce valid masks strictly
w_use_245 = np.where(~v244 & v245, 1.0, w_use_245)
w_use_245 = np.where(v244 & ~v245, 0.0, w_use_245)

deglared = f244_safe * (1.0 - w_use_245[..., None]) + f245_safe * w_use_245[..., None]
# Fallback to studio_canon only if neither 244 nor 245 covered a corner pixel
neither = ~(v244 | v245)
if neither.any():
    deglared = np.where(neither[..., None], studio_canon.astype(np.float32), deglared)
deglared_u8 = np.clip(deglared, 0, 255).astype(np.uint8)

src_blur = cv2.GaussianBlur(deglared_u8, (9, 9), 2.0).astype(np.float32) / 255.0
dst_blur = cv2.GaussianBlur(studio_canon, (9, 9), 2.0).astype(np.float32) / 255.0

src_lum_low = cv2.GaussianBlur(src_blur.mean(axis=2), (151, 151), 45.0)
dst_lum_low = cv2.GaussianBlur(dst_blur.mean(axis=2), (151, 151), 45.0)
illum_scale = np.clip((dst_lum_low / np.maximum(src_lum_low, 0.08)), 0.75, 1.35)
illum_corr = 0.65 * illum_scale + 0.35 * np.median(illum_scale)
deglared_flat = np.clip((deglared / 255.0) * illum_corr[..., None], 0.0, 1.0)

rng = np.random.default_rng(42)
ys = rng.integers(70, CANON_H - 70, size=50000)
xs = rng.integers(70, CANON_W - 70, size=50000)
S = cv2.GaussianBlur((deglared_flat * 255).astype(np.uint8), (7, 7), 1.5).astype(np.float32)[ys, xs] / 255.0
D = dst_blur[ys, xs]


def poly_features(rgb):
    b, g, r = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    return np.stack([np.ones_like(b), b, g, r, b*b, g*g, r*r, b*g, b*r, g*r], axis=-1)


Phi_S = poly_features(S)
lam = 1e-2
W_poly = np.linalg.solve(Phi_S.T @ Phi_S + lam * np.eye(Phi_S.shape[1]), Phi_S.T @ D)

graded = np.clip(poly_features(deglared_flat) @ W_poly, 0.0, 1.0)
graded_u8 = (graded * 255.0).astype(np.uint8)

cv2.imwrite(os.path.join(OUT_DIR, "canonical_board_244.jpg"), w244, [cv2.IMWRITE_JPEG_QUALITY, 95])
cv2.imwrite(os.path.join(OUT_DIR, "canonical_board_245.jpg"), w245, [cv2.IMWRITE_JPEG_QUALITY, 95])
cv2.imwrite(os.path.join(OUT_DIR, "canonical_board_deglared.png"), deglared_u8)
cv2.imwrite(os.path.join(OUT_DIR, "canonical_board_graded.png"), graded_u8)
cv2.imwrite(os.path.join(OUT_DIR, "studio_reference_upscaled.jpg"), studio_canon)
np.savez(
    os.path.join(OUT_DIR, "color_grading_params.npz"),
    W_poly=W_poly,
    canon_size=np.array([CANON_W, CANON_H]),
)

# Generate 4 high-res coordinate-gridded quadrants for precise city & route slot mapping
quads = {
    "NW": (0, 820, 0, 560),
    "NE": (690, 1510, 0, 560),
    "SW": (0, 820, 440, 1000),
    "SE": (690, 1510, 440, 1000),
}
for qname, (x0, x1, y0, y1) in quads.items():
    crop = graded_u8[y0:y1, x0:x1].copy()
    # Draw 25px minor grid and 50px major grid
    for x in range((x0 // 25) * 25, x1, 25):
        if x < x0:
            continue
        lx = x - x0
        is_maj = (x % 100 == 0)
        is_50 = (x % 50 == 0)
        col = (0, 0, 0) if is_maj else ((60, 60, 60) if is_50 else (150, 150, 150))
        thick = 1
        cv2.line(crop, (lx, 0), (lx, y1 - y0), col, thick)
        if is_50:
            cv2.putText(crop, str(x), (lx + 2, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 180), 1, cv2.LINE_AA)
            cv2.putText(crop, str(x), (lx + 2, y1 - y0 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 180), 1, cv2.LINE_AA)
    for y in range((y0 // 25) * 25, y1, 25):
        if y < y0:
            continue
        ly = y - y0
        is_maj = (y % 100 == 0)
        is_50 = (y % 50 == 0)
        col = (0, 0, 0) if is_maj else ((60, 60, 60) if is_50 else (150, 150, 150))
        cv2.line(crop, (0, ly), (x1 - x0, ly), col, 1)
        if is_50:
            cv2.putText(crop, str(y), (3, ly - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 0, 0), 1, cv2.LINE_AA)
            cv2.putText(crop, str(y), (x1 - x0 - 38, ly - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(os.path.join(SCRATCH_DIR, f"quad_{qname}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])

print("Updated canonical board and generated 4 gridded quadrants.")
