import csv
import json
import math
import os
import cv2
import numpy as np

ASSETS_DIR = "/home/antigravity/ttr-europe/assets"
SCRATCH_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/d3555e0b-eb7c-45c0-93bc-aecc77e1d77b/scratch"
BOARD_PATH = os.path.join(ASSETS_DIR, "canonical_board_graded.png")
DEST_CSV_PATH = os.path.join(SCRATCH_DIR, "ref", "destinations.csv")

board_bgr = cv2.imread(BOARD_PATH)
CANON_H, CANON_W = board_bgr.shape[:2]
board_rgb = cv2.cvtColor(board_bgr, cv2.COLOR_BGR2RGB)
board_lab = cv2.cvtColor(board_bgr, cv2.COLOR_BGR2LAB)
board_hsv = cv2.cvtColor(board_bgr, cv2.COLOR_BGR2HSV)
board_gray = cv2.cvtColor(board_bgr, cv2.COLOR_BGR2GRAY)
edges = cv2.Canny(board_gray, 60, 150)

EUROPE_POINTS = {1: 1, 2: 2, 3: 4, 4: 7, 5: 10, 6: 15, 8: 21}

BIG_CITIES = {
    "Angora", "Athina", "Berlin", "London", "Madrid", "Moskva", "Paris", "Roma", "Wien"
}

# Verified pixel centers of all 47 city markers on the 1510x1000 canonical board
VERIFIED_CITIES = {
    "Edinburgh":      {"x":  244, "y":  91, "label": "EDINBURGH",      "lat": 55.9533, "lon": -3.1883},
    "London":         {"x":  342, "y": 305, "label": "LONDON",         "lat": 51.5074, "lon": -0.1280},
    "Amsterdam":      {"x":  480, "y": 308, "label": "AMSTERDAM",      "lat": 52.3779, "lon":  4.8975},
    "Bruxelles":      {"x":  448, "y": 377, "label": "BRUXELLES",      "lat": 50.8503, "lon":  4.3517},
    "Dieppe":         {"x":  326, "y": 432, "label": "DIEPPE",         "lat": 49.9252, "lon":  1.0792},
    "Brest":          {"x":  195, "y": 472, "label": "BREST",          "lat": 48.3904, "lon": -4.4861},
    "Paris":          {"x":  395, "y": 494, "label": "PARIS",          "lat": 48.8566, "lon":  2.3522},
    "Essen":          {"x":  597, "y": 322, "label": "ESSEN",          "lat": 51.4584, "lon":  7.0146},
    "Frankfurt":      {"x":  575, "y": 421, "label": "FRANKFURT",      "lat": 50.1109, "lon":  8.6821},
    "Berlin":         {"x":  739, "y": 346, "label": "BERLIN",         "lat": 52.5200, "lon": 13.4050},
    "Kobenhavn":      {"x":  699, "y": 173, "label": "KØBENHAVN",      "lat": 55.6761, "lon": 12.5683},
    "Munchen":        {"x":  659, "y": 484, "label": "MÜNCHEN",        "lat": 48.1351, "lon": 11.5819},
    "Stockholm":      {"x":  847, "y":  62, "label": "STOCKHOLM",      "lat": 59.3293, "lon": 18.0686},
    "Danzig":         {"x":  904, "y": 233, "label": "DANZIC",         "lat": 54.3520, "lon": 18.6466},
    "Riga":           {"x": 1022, "y": 105, "label": "RIGA",           "lat": 56.9496, "lon": 24.1052},
    "Petrograd":      {"x": 1266, "y":  99, "label": "PETROGRAD",      "lat": 59.9343, "lon": 30.3351},
    "Warszawa":       {"x":  974, "y": 336, "label": "WARSZAWA",       "lat": 52.2297, "lon": 21.0122},
    "Wilno":          {"x": 1134, "y": 298, "label": "WILNO",          "lat": 54.6872, "lon": 25.2797},
    "Smolensk":       {"x": 1282, "y": 305, "label": "SMOLENSK",       "lat": 54.7867, "lon": 32.0434},
    "Moskva":         {"x": 1404, "y": 269, "label": "MOSKVA",         "lat": 55.7558, "lon": 37.6176},
    "Kyiv":           {"x": 1191, "y": 409, "label": "KYÏV",           "lat": 50.4501, "lon": 30.5238},
    "Kharkov":        {"x": 1386, "y": 485, "label": "KHARKOV",        "lat": 49.9935, "lon": 36.2304},
    "Wien":           {"x":  821, "y": 509, "label": "WIEN",           "lat": 48.2082, "lon": 16.3738},
    "Budapest":       {"x":  885, "y": 557, "label": "BUDAPEST",       "lat": 47.4979, "lon": 19.0402},
    "Zurich":         {"x":  562, "y": 573, "label": "ZÜRICH",         "lat": 47.3769, "lon":  8.5417},
    "Venezia":        {"x":  683, "y": 621, "label": "VENEZIA",        "lat": 45.4408, "lon": 12.3155},
    "Marseille":      {"x":  524, "y": 706, "label": "MARSEILLE",      "lat": 43.2965, "lon":  5.3698},
    "Pamplona":       {"x":  305, "y": 714, "label": "PAMPLONA",       "lat": 42.8125, "lon": -1.6458},
    "Barcelona":      {"x":  324, "y": 845, "label": "BARCELONA",      "lat": 41.3851, "lon":  2.1734},
    "Madrid":         {"x":  164, "y": 832, "label": "MADRID",         "lat": 40.4168, "lon": -3.7038},
    "Lisboa":         {"x":   66, "y": 864, "label": "LISBOA",         "lat": 38.7223, "lon": -9.1393},
    "Cadiz":          {"x":  161, "y": 937, "label": "CÁDIZ",          "lat": 36.5298, "lon": -6.2921},
    "Roma":           {"x":  695, "y": 747, "label": "ROMA",           "lat": 41.9028, "lon": 12.4964},
    "Palermo":        {"x":  747, "y": 935, "label": "PALERMO",        "lat": 38.1157, "lon": 13.3613},
    "Zagreb":         {"x":  804, "y": 639, "label": "ZAGRAB",         "lat": 45.8150, "lon": 15.9819},
    "Sarajevo":       {"x":  918, "y": 718, "label": "SARAJEVO",       "lat": 43.8563, "lon": 18.4131},
    "Brindisi":       {"x":  817, "y": 786, "label": "BRINDISI",       "lat": 40.6368, "lon": 17.9253},
    "Sofia":          {"x": 1013, "y": 728, "label": "SOFIA",          "lat": 42.6977, "lon": 23.7275},
    "Athina":         {"x":  993, "y": 897, "label": "ATHÍNA",         "lat": 37.9838, "lon": 23.7275},
    "Bucuresti":      {"x": 1108, "y": 645, "label": "BUCURESTI",      "lat": 44.4268, "lon": 26.1025},
    "Constantinople": {"x": 1181, "y": 822, "label": "CONSTANTINOPLE", "lat": 41.0082, "lon": 28.9795},
    "Smyrna":         {"x": 1117, "y": 934, "label": "SMYRNA",         "lat": 38.4192, "lon": 27.1428},
    "Angora":         {"x": 1293, "y": 901, "label": "ANCORA",         "lat": 39.9334, "lon": 32.8597},
    "Erzurum":        {"x": 1411, "y": 869, "label": "ERZURUM",        "lat": 39.9334, "lon": 41.2670},
    "Sevastopol":     {"x": 1308, "y": 665, "label": "SEVASTOPOL",     "lat": 44.6166, "lon": 33.5067},
    "Sochi":          {"x": 1436, "y": 690, "label": "SOCHI",          "lat": 43.5855, "lon": 39.7359},
    "Rostov":         {"x": 1443, "y": 561, "label": "ROSTOV",         "lat": 47.2357, "lon": 39.6916},
}

assert len(VERIFIED_CITIES) == 47

CITIES = {}
for name, info in VERIFIED_CITIES.items():
    nx, ny = info["x"], info["y"]
    CITIES[name] = {
        "id": name,
        "name": name,
        "board_label": info["label"],
        "x": int(nx),
        "y": int(ny),
        "u": round(nx / CANON_W, 5),
        "v": round(ny / CANON_H, 5),
        "is_big_city": name in BIG_CITIES,
        "lat": info["lat"],
        "lon": info["lon"],
    }


def make_straight_slots(ca, cb, length, offset=0.0, mid=None, margin_a=20.0, margin_b=20.0):
    p0 = np.array([CITIES[ca]["x"], CITIES[ca]["y"]], dtype=np.float64)
    p2 = np.array([CITIES[cb]["x"], CITIES[cb]["y"]], dtype=np.float64)
    p1 = 0.5 * (p0 + p2) if mid is None else np.array(mid, dtype=np.float64)

    ts = np.linspace(0.0, 1.0, 400)
    pts = ((1 - ts)[:, None] ** 2) * p0 + 2 * ((1 - ts) * ts)[:, None] * p1 + (ts[:, None] ** 2) * p2
    diffs = np.diff(pts, axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total = cum[-1]

    usable = max(total - margin_a - margin_b, 10.0)
    slots = []
    for i in range(length):
        s_pos = margin_a + usable * ((i + 0.5) / length)
        idx = int(np.clip(np.searchsorted(cum, s_pos), 1, len(pts) - 1))
        pt = pts[idx]
        tan = pts[min(idx + 3, len(pts) - 1)] - pts[max(idx - 3, 0)]
        norm_len = math.hypot(tan[0], tan[1]) + 1e-9
        tx, ty = tan[0] / norm_len, tan[1] / norm_len
        nx, ny = -ty, tx
        sx = pt[0] + offset * nx
        sy = pt[1] + offset * ny
        ang = math.degrees(math.atan2(ty, tx))
        slots.append((round(sx, 1), round(sy, 1), round(ang, 1)))
    return slots


RAW_ROUTES = [
    # --- UK & BENELUX ---
    ("Edinburgh", "London", 4, "black", False, 0, "edinburgh_london", {"mode": "arc", "offset": 9.8}),
    ("Edinburgh", "London", 4, "orange", False, 0, "edinburgh_london", {"mode": "arc", "offset": -9.8}),
    ("London", "Amsterdam", 2, "gray", False, 2, None, {"mode": "slots", "slots": [(383, 307, 0), (437, 307, 0)]}),
    ("London", "Dieppe", 2, "gray", False, 1, "london_dieppe", {"mode": "arc", "offset": 9.5}),
    ("London", "Dieppe", 2, "gray", False, 1, "london_dieppe", {"mode": "arc", "offset": -9.5}),
    ("Dieppe", "Brest", 2, "orange", False, 0, None, {"mode": "slots", "slots": [(282, 431, -4), (231, 449, -32)]}),
    ("Dieppe", "Paris", 1, "pink", False, 0, None, {"mode": "arc", "offset": 0.0}),
    ("Dieppe", "Bruxelles", 2, "green", False, 0, None, {"mode": "slots", "slots": [(368, 408, -39), (410, 375, -39)]}),
    ("Amsterdam", "Bruxelles", 1, "black", False, 0, None, {"mode": "arc", "offset": 0.0}),
    ("Amsterdam", "Frankfurt", 2, "white", False, 0, None, {"mode": "slots", "slots": [(508, 352, 49), (543, 391, 49)]}),
    ("Amsterdam", "Essen", 3, "yellow", False, 0, None, {"mode": "slots", "slots": [(488, 270, -76), (527, 258, 18), (569, 290, 49)]}),
    ("Bruxelles", "Frankfurt", 2, "blue", False, 0, None, {"mode": "slots", "slots": [(486, 379, -15), (535, 394, 43)]}),
    ("Bruxelles", "Paris", 2, "yellow", False, 0, "bruxelles_paris", {"mode": "slots", "slots": [(427, 415, -64), (404, 461, -64)]}),
    ("Bruxelles", "Paris", 2, "red", False, 0, "bruxelles_paris", {"mode": "slots", "slots": [(444, 423, -64), (421, 469, -64)]}),

    # --- FRANCE & IBERIA ---
    ("Brest", "Paris", 3, "black", False, 0, None, {"mode": "arc", "offset": 0.0}),
    ("Brest", "Pamplona", 4, "pink", False, 0, None, {"mode": "slots", "slots": [(230, 501, 28), (271, 540, 54), (293, 593, 79), (298, 649, 88)]}),
    ("Paris", "Pamplona", 4, "blue", False, 0, "paris_pamplona", {"mode": "slots", "slots": [(371, 534, 98), (362, 587, 104), (345, 639, 111), (320, 685, 122)]}),
    ("Paris", "Pamplona", 4, "green", False, 0, "paris_pamplona", {"mode": "slots", "slots": [(390, 538, 98), (381, 592, 104), (363, 645, 111), (337, 694, 122)]}),
    ("Paris", "Frankfurt", 3, "white", False, 0, "paris_frankfurt", {"mode": "slots", "slots": [(438, 485, -18), (486, 465, -28), (531, 437, -36)]}),
    ("Paris", "Frankfurt", 3, "orange", False, 0, "paris_frankfurt", {"mode": "slots", "slots": [(445, 503, -18), (495, 482, -28), (542, 452, -36)]}),
    ("Paris", "Zurich", 3, "gray", True, 0, None, {"mode": "slots", "slots": [(432, 536, 56), (474, 573, 28), (525, 586, 2)]}),
    ("Paris", "Marseille", 4, "gray", False, 0, None, {"mode": "slots", "slots": [(408, 562, 84), (428, 614, 53), (467, 652, 38), (506, 683, 45)]}),
    ("Pamplona", "Madrid", 3, "black", True, 0, "pamplona_madrid", {"mode": "slots", "slots": [(264, 728, -37), (222, 762, -45), (185, 800, -52)]}),
    ("Pamplona", "Madrid", 3, "white", True, 0, "pamplona_madrid", {"mode": "slots", "slots": [(276, 744, -37), (236, 777, -45), (200, 814, -52)]}),
    ("Madrid", "Lisboa", 3, "pink", False, 0, None, {"mode": "slots", "slots": [(133, 810, 36), (85, 793, 0), (66, 828, 90)]}),
    ("Lisboa", "Cadiz", 2, "blue", False, 0, None, {"mode": "slots", "slots": [(85, 899, 65), (124, 934, 12)]}),
    ("Cadiz", "Madrid", 3, "orange", False, 0, None, {"mode": "slots", "slots": [(207, 926, -24), (228, 887, -70), (200, 849, 42)]}),
    ("Madrid", "Barcelona", 2, "yellow", False, 0, None, {"mode": "slots", "slots": [(227, 844, 1), (281, 845, 1)]}),
    ("Pamplona", "Barcelona", 2, "gray", True, 0, None, {"mode": "slots", "slots": [(313, 757, 84), (319, 810, 84)]}),
    ("Pamplona", "Marseille", 4, "red", False, 0, None, {"mode": "slots", "slots": [(348, 724, 20), (380, 697, -71), (422, 668, 2), (475, 680, 21)]}),
    ("Barcelona", "Marseille", 4, "gray", False, 0, None, {"mode": "slots", "slots": [(355, 814, -45), (393, 777, -41), (435, 743, -34), (482, 717, -25)]}),

    # --- CENTRAL EUROPE, ALPS & ITALY ---
    ("Frankfurt", "Essen", 2, "green", False, 0, None, {"mode": "slots", "slots": [(595, 389, -26), (615, 357, 66)]}),
    ("Frankfurt", "Munchen", 2, "pink", False, 0, None, {"mode": "slots", "slots": [(586, 461, 77), (617, 490, -15)]}),
    ("Frankfurt", "Berlin", 3, "black", False, 0, "frankfurt_berlin", {"mode": "slots", "slots": [(607, 403, -25), (654, 381, -25), (701, 359, -25)]}),
    ("Frankfurt", "Berlin", 3, "red", False, 0, "frankfurt_berlin", {"mode": "slots", "slots": [(615, 420, -25), (662, 398, -25), (709, 376, -25)]}),
    ("Essen", "Berlin", 2, "blue", False, 0, None, {"mode": "slots", "slots": [(649, 320, 9), (702, 328, 9)]}),
    ("Essen", "Kobenhavn", 3, "gray", False, 1, "essen_kobenhavn", {"mode": "arc", "offset": 9.5}),
    ("Essen", "Kobenhavn", 3, "gray", False, 1, "essen_kobenhavn", {"mode": "arc", "offset": -9.5}),
    ("Kobenhavn", "Stockholm", 3, "yellow", False, 0, "kobenhavn_stockholm", {"mode": "arc", "offset": -9.5, "mid": (755, 102)}),
    ("Kobenhavn", "Stockholm", 3, "white", False, 0, "kobenhavn_stockholm", {"mode": "arc", "offset": 9.5, "mid": (755, 102)}),
    ("Zurich", "Munchen", 2, "yellow", True, 0, None, {"mode": "slots", "slots": [(593, 548, -44), (629, 512, -44)]}),
    ("Zurich", "Venezia", 2, "green", True, 0, None, {"mode": "slots", "slots": [(601, 593, 28), (647, 615, 28)]}),
    ("Zurich", "Marseille", 2, "pink", True, 0, None, {"mode": "slots", "slots": [(556, 614, 102), (544, 666, 102)]}),
    ("Munchen", "Venezia", 2, "blue", True, 0, None, {"mode": "slots", "slots": [(665, 531, 78), (675, 583, 78)]}),
    ("Munchen", "Wien", 3, "orange", False, 0, None, {"mode": "slots", "slots": [(688, 520, 50), (735, 543, 2), (785, 529, -36)]}),
    ("Marseille", "Roma", 4, "gray", True, 0, None, {"mode": "slots", "slots": [(562, 684, -36), (603, 654, -36), (642, 671, 52), (673, 713, 52)]}),
    ("Venezia", "Roma", 2, "black", False, 0, None, {"mode": "slots", "slots": [(691, 659, 82), (699, 711, 82)]}),
    ("Venezia", "Zagreb", 2, "gray", False, 0, None, {"mode": "slots", "slots": [(723, 600, -24), (769, 618, 36)]}),
    ("Roma", "Brindisi", 2, "white", False, 0, None, {"mode": "slots", "slots": [(743, 737, -6), (792, 758, 45)]}),
    ("Roma", "Palermo", 4, "gray", False, 1, None, {"mode": "slots", "slots": [(730, 773, 34), (769, 810, 50), (786, 861, 89), (766, 907, -54)]}),
    ("Brindisi", "Palermo", 3, "gray", False, 1, None, {"mode": "slots", "slots": [(818, 830, 73), (809, 878, -52), (779, 916, -48)]}),
    ("Brindisi", "Athina", 4, "gray", False, 1, None, {"mode": "slots", "slots": [(837, 824, 67), (859, 873, 63), (897, 906, 17), (951, 915, 5)]}),
    ("Palermo", "Smyrna", 6, "gray", False, 2, None, {"mode": "slots", "slots": [(796, 935, 0), (850, 935, 0), (905, 935, 0), (960, 935, 0), (1014, 935, 0), (1069, 935, 0)]}),

    # --- GERMANY, POLAND, NORDICS, BALTICS & RUSSIA ---
    ("Berlin", "Danzig", 4, "gray", False, 0, None, {"mode": "slots", "slots": [(750, 309, -79), (769, 258, -58), (810, 223, -20), (863, 220, 10)]}),
    ("Berlin", "Warszawa", 4, "pink", False, 0, "berlin_warszawa", {"mode": "slots", "slots": [(783, 326, -15), (835, 316, -5), (889, 315, 3), (942, 322, 11)]}),
    ("Berlin", "Warszawa", 4, "yellow", False, 0, "berlin_warszawa", {"mode": "slots", "slots": [(787, 345, -15), (837, 335, -5), (889, 334, 3), (940, 341, 11)]}),
    ("Berlin", "Wien", 3, "green", False, 0, None, {"mode": "slots", "slots": [(753, 392, 74), (772, 442, 63), (801, 485, 52)]}),
    ("Danzig", "Warszawa", 2, "gray", False, 0, None, {"mode": "slots", "slots": [(942, 253, 33), (969, 299, 76)]}),
    ("Danzig", "Riga", 3, "black", False, 0, None, {"mode": "slots", "slots": [(918, 191, -73), (943, 144, -55), (986, 113, -18)]}),
    ("Stockholm", "Petrograd", 8, "gray", True, 0, None, {"mode": "slots", "slots": [(868, 99, 54), (903, 103, -45), (949, 79, 0), (1003, 79, 0), (1057, 79, 0), (1111, 79, 0), (1165, 79, 0), (1219, 89, 23)]}),
    ("Riga", "Petrograd", 4, "gray", False, 0, None, {"mode": "slots", "slots": [(1065, 109, 0), (1118, 109, 0), (1172, 109, 0), (1226, 109, 0)]}),
    ("Riga", "Wilno", 4, "green", False, 0, None, {"mode": "slots", "slots": [(1023, 149, 98), (1027, 202, 68), (1062, 244, 37), (1106, 275, 35)]}),
    ("Warszawa", "Wilno", 3, "red", False, 0, None, {"mode": "slots", "slots": [(999, 303, -60), (1043, 276, -11), (1096, 286, 33)]}),
    ("Warszawa", "Wien", 4, "blue", False, 0, None, {"mode": "slots", "slots": [(954, 381, 118), (924, 426, 126), (887, 466, 136), (845, 496, 146)]}),
    ("Warszawa", "Kyiv", 4, "gray", False, 0, None, {"mode": "slots", "slots": [(997, 369, 48), (1040, 397, 19), (1095, 405, 0), (1148, 405, 0)]}),
    ("Wilno", "Petrograd", 4, "blue", False, 0, None, {"mode": "slots", "slots": [(1158, 263, -55), (1188, 218, -55), (1219, 174, -55), (1249, 129, -55)]}),
    ("Wilno", "Smolensk", 3, "yellow", False, 0, None, {"mode": "slots", "slots": [(1171, 272, -54), (1211, 259, 38), (1254, 291, 38)]}),
    ("Wilno", "Kyiv", 2, "gray", False, 0, None, {"mode": "slots", "slots": [(1169, 326, 38), (1192, 372, 88)]}),
    ("Petrograd", "Moskva", 4, "white", False, 0, None, {"mode": "slots", "slots": [(1306, 119, 21), (1354, 149, 42), (1388, 192, 63), (1404, 242, 84)]}),
    ("Moskva", "Smolensk", 2, "orange", False, 0, None, {"mode": "slots", "slots": [(1376, 297, -39), (1325, 316, 4)]}),
    ("Smolensk", "Kyiv", 3, "red", False, 0, None, {"mode": "slots", "slots": [(1290, 352, 75), (1277, 399, -44), (1231, 415, 3)]}),
    ("Moskva", "Kharkov", 4, "gray", False, 0, None, {"mode": "slots", "slots": [(1427, 307, 63), (1443, 359, 82), (1439, 413, 105), (1415, 461, 127)]}),
    ("Kyiv", "Kharkov", 4, "gray", False, 0, None, {"mode": "slots", "slots": [(1208, 452, 65), (1246, 490, 32), (1298, 505, 4), (1351, 498, -18)]}),
    ("Kharkov", "Rostov", 2, "green", False, 0, None, {"mode": "slots", "slots": [(1425, 485, 0), (1443, 522, 90)]}),

    # --- AUSTRIA-HUNGARY, BALKANS, BLACK SEA & TURKEY ---
    ("Wien", "Budapest", 1, "red", False, 0, "wien_budapest", {"mode": "slots", "slots": [(860, 526, 36)]}),
    ("Wien", "Budapest", 1, "white", False, 0, "wien_budapest", {"mode": "slots", "slots": [(848, 542, 36)]}),
    ("Wien", "Zagreb", 2, "gray", False, 0, None, {"mode": "slots", "slots": [(813, 552, 95), (809, 604, 95)]}),
    ("Zagreb", "Budapest", 2, "orange", False, 0, None, {"mode": "slots", "slots": [(836, 616, -40), (870, 577, -60)]}),
    ("Zagreb", "Sarajevo", 3, "red", False, 0, None, {"mode": "slots", "slots": [(806, 681, 86), (836, 720, 38), (884, 727, -16)]}),
    ("Budapest", "Sarajevo", 3, "pink", False, 0, None, {"mode": "arc", "offset": 0.0}),
    ("Budapest", "Kyiv", 6, "gray", True, 0, None, {"mode": "slots", "slots": [(910, 521, -50), (947, 484, -40), (991, 454, -30), (1040, 431, -18), (1094, 423, 0), (1148, 423, 0)]}),
    ("Budapest", "Bucuresti", 4, "gray", True, 0, None, {"mode": "arc", "offset": 0.0}),
    ("Kyiv", "Bucuresti", 4, "gray", False, 0, None, {"mode": "arc", "offset": 0.0}),
    ("Sarajevo", "Athina", 4, "green", False, 0, None, {"mode": "slots", "slots": [(920, 756, 92), (918, 810, 92), (916, 863, 92), (949, 892, 4)]}),
    ("Sarajevo", "Sofia", 2, "gray", True, 0, None, {"mode": "slots", "slots": [(949, 694, -28), (988, 696, 66)]}),
    ("Sofia", "Athina", 3, "pink", False, 0, None, {"mode": "slots", "slots": [(991, 763, 125), (969, 813, 98), (979, 866, 63)]}),
    ("Sofia", "Bucuresti", 2, "gray", True, 0, None, {"mode": "slots", "slots": [(1052, 709, -16), (1088, 677, -80)]}),
    ("Sofia", "Constantinople", 3, "blue", False, 0, None, {"mode": "arc", "offset": 0.0}),
    ("Bucuresti", "Constantinople", 3, "yellow", False, 0, None, {"mode": "arc", "offset": 0.0}),
    ("Bucuresti", "Sevastopol", 4, "white", False, 0, None, {"mode": "slots", "slots": [(1143, 619, -40), (1191, 594, -10), (1245, 601, 25), (1287, 633, 52)]}),
    ("Athina", "Smyrna", 2, "gray", False, 1, None, {"mode": "slots", "slots": [(1032, 908, 4), (1084, 915, 25)]}),
    ("Smyrna", "Constantinople", 2, "gray", True, 0, None, {"mode": "arc", "offset": 0.0}),
    ("Smyrna", "Angora", 3, "orange", True, 0, None, {"mode": "slots", "slots": [(1161, 942, 5), (1215, 940, -8), (1265, 922, -30)]}),
    ("Constantinople", "Angora", 2, "gray", True, 0, None, {"mode": "arc", "offset": 0.0}),
    ("Angora", "Erzurum", 3, "black", False, 0, None, {"mode": "slots", "slots": [(1325, 926, 32), (1376, 932, -10), (1410, 902, -80)]}),
    ("Constantinople", "Sevastopol", 4, "gray", False, 2, None, {"mode": "slots", "slots": [(1206, 786, -50), (1239, 785, 42), (1273, 768, -54), (1296, 716, -90)]}),
    ("Erzurum", "Sevastopol", 4, "gray", False, 2, None, {"mode": "slots", "slots": [(1382, 842, 40), (1341, 808, 40), (1316, 765, 78), (1315, 715, 90)]}),
    ("Erzurum", "Sochi", 3, "red", True, 0, None, {"mode": "arc", "offset": 0.0}),
    ("Sochi", "Sevastopol", 2, "gray", False, 1, None, {"mode": "arc", "offset": 0.0}),
    ("Sochi", "Rostov", 2, "gray", False, 0, None, {"mode": "arc", "offset": 0.0}),
    ("Rostov", "Sevastopol", 4, "gray", False, 0, None, {"mode": "slots", "slots": [(1402, 555, 8), (1350, 548, 8), (1321, 579, -81), (1313, 629, -81)]}),
]

assert len(RAW_ROUTES) == 101

SLOT_LEN = 46.0
SLOT_WID = 16.0


def extract_oriented_patch(img, cx, cy, angle_deg, length=38, width=11):
    M = cv2.getRotationMatrix2D((float(cx), float(cy)), float(angle_deg), 1.0)
    M[0, 2] += length / 2.0 - cx
    M[1, 2] += width / 2.0 - cy
    return cv2.warpAffine(img, M, (int(length), int(width)), flags=cv2.INTER_LINEAR)


ROUTES = []
seen_ids = {}
color_samples_rgb = {}
color_samples_lab = {}
color_samples_hsv = {}

for ca, cb, length, color, is_tunnel, locos, dgroup, gspec in RAW_ROUTES:
    assert ca in CITIES and cb in CITIES
    base_id = f"{ca.lower()}_{cb.lower()}_{color}"
    cnt = seen_ids.get(base_id, 0) + 1
    seen_ids[base_id] = cnt
    rid = base_id if cnt == 1 else f"{base_id}_{cnt}"

    if gspec["mode"] == "arc":
        raw_slots = make_straight_slots(
            ca, cb, length, offset=gspec.get("offset", 0.0), mid=gspec.get("mid")
        )
    else:
        raw_slots = gspec["slots"]
    assert len(raw_slots) == length

    slot_objs = []
    rgb_means = []
    lab_means = []
    for idx, (sx, sy, sang) in enumerate(raw_slots):
        patch_rgb = extract_oriented_patch(board_rgb, sx, sy, sang, 38, 11)
        patch_lab = extract_oriented_patch(board_lab, sx, sy, sang, 38, 11)
        patch_hsv = extract_oriented_patch(board_hsv, sx, sy, sang, 38, 11)
        patch_edg = extract_oriented_patch(edges, sx, sy, sang, 38, 11)
        mean_rgb = patch_rgb.reshape(-1, 3).mean(axis=0)
        mean_lab = patch_lab.reshape(-1, 3).mean(axis=0)
        mean_hsv = patch_hsv.reshape(-1, 3).mean(axis=0)
        edge_dens = float((patch_edg > 0).mean())

        rgb_means.append(mean_rgb)
        lab_means.append(mean_lab)
        color_samples_rgb.setdefault(color, []).append(mean_rgb)
        color_samples_lab.setdefault(color, []).append(mean_lab)
        color_samples_hsv.setdefault(color, []).append(mean_hsv)

        slot_objs.append({
            "index": idx,
            "x": float(sx),
            "y": float(sy),
            "u": round(float(sx) / CANON_W, 5),
            "v": round(float(sy) / CANON_H, 5),
            "angle_deg": float(sang),
            "length_px": SLOT_LEN,
            "width_px": SLOT_WID,
            "ref_rgb": [round(float(c), 1) for c in mean_rgb],
            "ref_lab": [round(float(c), 1) for c in mean_lab],
            "ref_edge_density": round(edge_dens, 4),
        })

    rtype = "ferry" if locos > 0 else ("tunnel" if is_tunnel else "normal")
    ROUTES.append({
        "id": rid,
        "city_a": ca,
        "city_b": cb,
        "length": length,
        "points": EUROPE_POINTS[length],
        "color": color,
        "type": rtype,
        "is_tunnel": is_tunnel,
        "locomotives": locos,
        "double_route_group": dgroup,
        "ref_rgb": [round(float(c), 1) for c in np.mean(rgb_means, axis=0)],
        "ref_lab": [round(float(c), 1) for c in np.mean(lab_means, axis=0)],
        "slots": slot_objs,
    })

# Parse and normalize all 46 official Destination Tickets
NAME_FIX = {
    "Warzawa": "Warszawa",
    "Danzic": "Danzig",
    "Khobenhaven": "Kobenhavn",
    "Zagrab": "Zagreb",
}
DESTINATION_TICKETS = []
with open(DEST_CSV_PATH, "r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        ca = NAME_FIX.get(row["Source"].strip(), row["Source"].strip())
        cb = NAME_FIX.get(row["Target"].strip(), row["Target"].strip())
        pts = int(row["Points"])
        assert ca in CITIES and cb in CITIES, f"Unknown destination ticket city: {ca}, {cb}"
        DESTINATION_TICKETS.append({
            "id": f"{ca.lower()}_{cb.lower()}_{pts}",
            "city_a": ca,
            "city_b": cb,
            "points": pts,
            "is_long_route": pts >= 20,
        })

assert len(DESTINATION_TICKETS) == 46, f"Expected 46 tickets, got {len(DESTINATION_TICKETS)}"

# Build calibrated track color profiles & uncovered reference anchor regions for white-balance
TRACK_COLOR_PROFILES = {}
for col in sorted(color_samples_rgb.keys()):
    rgbs = np.array(color_samples_rgb[col])
    labs = np.array(color_samples_lab[col])
    hsvs = np.array(color_samples_hsv[col])
    mean_rgb = rgbs.mean(axis=0)
    TRACK_COLOR_PROFILES[col] = {
        "slot_count": int(len(rgbs)),
        "mean_rgb": [round(float(x), 1) for x in mean_rgb],
        "hex": "#{:02x}{:02x}{:02x}".format(int(round(mean_rgb[0])), int(round(mean_rgb[1])), int(round(mean_rgb[2]))),
        "mean_lab": [round(float(x), 1) for x in labs.mean(axis=0)],
        "std_lab": [round(float(x), 1) for x in labs.std(axis=0)],
        "mean_hsv": [round(float(x), 1) for x in hsvs.mean(axis=0)],
    }

# Known always-uncovered board calibration patches (ocean, Ireland, scoring table legend, Corsica/Sardinia, Black Sea)
CALIBRATION_ANCHORS = []
for aname, ax, ay, aw, ah in [
    ("atlantic_ocean_west", 95, 315, 70, 90),
    ("bay_of_biscay", 110, 560, 80, 70),
    ("ireland_parchment", 145, 225, 60, 70),
    ("score_legend_white", 470, 125, 130, 55),
    ("mediterranean_sea", 460, 855, 90, 55),
    ("russian_steppe_east", 1315, 215, 55, 50),
]:
    p_rgb = board_rgb[ay - ah // 2 : ay + ah // 2, ax - aw // 2 : ax + aw // 2].reshape(-1, 3).mean(axis=0)
    p_lab = board_lab[ay - ah // 2 : ay + ah // 2, ax - aw // 2 : ax + aw // 2].reshape(-1, 3).mean(axis=0)
    CALIBRATION_ANCHORS.append({
        "name": aname,
        "x": ax,
        "y": ay,
        "width": aw,
        "height": ah,
        "ref_rgb": [round(float(c), 1) for c in p_rgb],
        "ref_lab": [round(float(c), 1) for c in p_lab],
    })

BOARD_MODEL = {
    "edition": "Ticket to Ride: Europe",
    "canonical_resolution": {"width": CANON_W, "height": CANON_H, "physical_cm": [79.0, 53.0]},
    "rules": {
        "player_colors": ["blue", "green", "yellow", "red", "black"],
        "trains_per_player": 45,
        "stations_per_player": 3,
        "unused_station_points": 4,
        "longest_path_bonus": 10,
        "route_scoring_table": {str(k): v for k, v in EUROPE_POINTS.items()},
        "double_routes_min_players": 4,
    },
    "summary": {
        "city_count": len(CITIES),
        "route_count": len(ROUTES),
        "unique_city_pairs": 90,
        "double_route_pairs": 11,
        "total_car_slots": sum(r["length"] for r in ROUTES),
        "ferry_routes": sum(1 for r in ROUTES if r["type"] == "ferry"),
        "tunnel_routes": sum(1 for r in ROUTES if r["type"] == "tunnel"),
        "destination_ticket_count": len(DESTINATION_TICKETS),
        "long_ticket_count": sum(1 for t in DESTINATION_TICKETS if t["is_long_route"]),
    },
    "track_color_profiles": TRACK_COLOR_PROFILES,
    "calibration_anchors": CALIBRATION_ANCHORS,
    "cities": list(CITIES.values()),
    "routes": ROUTES,
    "destination_tickets": DESTINATION_TICKETS,
}

json_out = os.path.join(ASSETS_DIR, "europe_board.json")
with open(json_out, "w", encoding="utf-8") as f:
    json.dump(BOARD_MODEL, f, indent=2, ensure_ascii=False)

# Re-render full-board & 4-quadrant verification overlays
COLOR_BGR = {
    "gray":   (155, 155, 155),
    "blue":   (235, 130,  20),
    "green":  ( 40, 185,  60),
    "yellow": (  0, 215, 245),
    "red":    ( 35,  35, 230),
    "black":  ( 35,  35,  35),
    "white":  (245, 245, 245),
    "orange": ( 20, 130, 245),
    "pink":   (200,  95, 235),
}

vis = board_bgr.copy()
for r in ROUTES:
    col = COLOR_BGR[r["color"]]
    for s in r["slots"]:
        rect = ((s["x"], s["y"]), (SLOT_LEN, SLOT_WID), s["angle_deg"])
        box = np.int32(cv2.boxPoints(rect))
        cv2.polylines(vis, [box], True, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.polylines(vis, [box], True, col, 2, cv2.LINE_AA)

for cname, c in CITIES.items():
    cv2.circle(vis, (c["x"], c["y"]), 11, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.circle(vis, (c["x"], c["y"]), 9, (0, 255, 0), 2, cv2.LINE_AA)
    cv2.circle(vis, (c["x"], c["y"]), 2, (0, 0, 255), -1)

cv2.imwrite(os.path.join(ASSETS_DIR, "canonical_board_annotated.jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 94])

quads = {
    "NW": (0, 820, 0, 560),
    "NE": (690, 1510, 0, 560),
    "SW": (0, 820, 440, 1000),
    "SE": (690, 1510, 440, 1000),
}
for qname, (x0, x1, y0, y1) in quads.items():
    cv2.imwrite(os.path.join(SCRATCH_DIR, f"verify2_{qname}.jpg"), vis[y0:y1, x0:x1], [cv2.IMWRITE_JPEG_QUALITY, 94])

print("Saved complete digital board representation to", json_out)
print("Summary:", json.dumps(BOARD_MODEL["summary"], indent=2))
