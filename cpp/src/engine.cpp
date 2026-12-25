#include "ttr/engine.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <format>
#include <fstream>
#include <numbers>
#include <numeric>
#include <utility>

namespace ttr {

namespace {

constexpr std::array<float, 9> kLateralShiftsPx = {
    -12.0f, -8.0f, -4.0f, -2.0f, 0.0f, 2.0f, 4.0f, 8.0f, 12.0f
};
constexpr std::array<int, 9> kShiftRowStarts = {0, 2, 4, 5, 6, 7, 8, 10, 12};
constexpr std::array<float, 3> kSpireHeightsCm = {1.35f, 1.70f, 2.05f};

constexpr std::array<std::array<float, 3>, 5> kInitialPlasticLab = {{
    {102.0f, 114.0f,  92.0f},  // Blue
    {106.0f,  92.0f, 144.0f},  // Green
    {196.0f, 122.0f, 202.0f},  // Yellow
    {104.0f, 186.0f, 162.0f},  // Red
    { 46.0f, 128.0f, 127.0f},  // Black
}};

[[nodiscard]] inline float fast_median(std::span<float> buf) noexcept {
    const std::size_t n = buf.size();
    const std::size_t mid = n / 2;
    std::nth_element(buf.begin(), buf.begin() + static_cast<std::ptrdiff_t>(mid), buf.end());
    const float m1 = buf[mid];
    if ((n & 1U) != 0U) {
        return m1;
    }
    const float m0 = *std::max_element(buf.begin(), buf.begin() + static_cast<std::ptrdiff_t>(mid));
    return 0.5f * (m0 + m1);
}

inline void sort40(std::array<float, 40>& a) noexcept {
    constexpr std::array<int, 3> kGaps = {10, 4, 1};
    for (const int gap : kGaps) {
        for (int i = gap; i < 40; ++i) {
            const float v = a[static_cast<std::size_t>(i)];
            int j = i;
            while (j >= gap && a[static_cast<std::size_t>(j - gap)] > v) {
                a[static_cast<std::size_t>(j)] = a[static_cast<std::size_t>(j - gap)];
                j -= gap;
            }
            a[static_cast<std::size_t>(j)] = v;
        }
    }
}

[[nodiscard]] inline float median_of_two_sorted40(
    const std::array<float, 40>& a,
    const std::array<float, 40>& b
) noexcept {
    int lo = 0;
    int hi = 40;
    while (lo <= hi) {
        const int i = (lo + hi) / 2;
        const int j = 40 - i;
        const float a_left  = (i == 0)  ? -1e30f : a[static_cast<std::size_t>(i - 1)];
        const float a_right = (i == 40) ? +1e30f : a[static_cast<std::size_t>(i)];
        const float b_left  = (j == 0)  ? -1e30f : b[static_cast<std::size_t>(j - 1)];
        const float b_right = (j == 40) ? +1e30f : b[static_cast<std::size_t>(j)];
        if (a_left > b_right) {
            hi = i - 1;
        } else if (b_left > a_right) {
            lo = i + 1;
        } else {
            return 0.5f * (std::max(a_left, b_left) + std::min(a_right, b_right));
        }
    }
    return 0.5f * (a[19] + b[20]);
}

[[nodiscard]] inline std::array<float, 5> plastic_color_distances(
    const std::array<float, 3>& lab,
    const std::array<std::array<float, 3>, 5>& protos,
    const std::array<float, 4>& proto_c
) noexcept {
    const float oa = lab[1] - 128.0f;
    const float ob = lab[2] - 128.0f;
    const float obs_c = std::sqrt(oa * oa + ob * ob);
    std::array<float, 5> dists{};
    for (std::size_t i = 0; i < 4; ++i) {
        const auto& p = protos[i];
        const float dL = (lab[0] - p[0]) * 0.65f;
        const float da = (lab[1] - p[1]) * 1.15f;
        const float db = (lab[2] - p[2]) * 1.15f;
        const float dC = std::max(0.0f, proto_c[i] - obs_c) * 0.75f;
        dists[i] = std::sqrt(dL * dL + da * da + db * db + dC * dC);
    }
    // Index 4: Black plastic
    const float dL_blk = (lab[0] - protos[4][0]) * 0.90f;
    const float dC_blk = obs_c * 1.55f;
    dists[4] = std::sqrt(dL_blk * dL_blk + dC_blk * dC_blk);
    return dists;
}

inline void sample_bilinear_bgr(
    const std::uint8_t* data,
    std::uint32_t stride,
    std::uint32_t bpp,
    bool swap_rb,
    float u,
    float v,
    float& out_b,
    float& out_g,
    float& out_r
) noexcept {
    const int x0 = static_cast<int>(u);
    const int y0 = static_cast<int>(v);
    const float fx = u - static_cast<float>(x0);
    const float fy = v - static_cast<float>(y0);
    const float w00 = (1.0f - fx) * (1.0f - fy);
    const float w10 = fx * (1.0f - fy);
    const float w01 = (1.0f - fx) * fy;
    const float w11 = fx * fy;

    const std::uint8_t* row0 = data + static_cast<std::size_t>(y0) * stride + static_cast<std::size_t>(x0) * bpp;
    const std::uint8_t* row1 = row0 + stride;

    const float c0 = w00 * row0[0] + w10 * row0[bpp] + w01 * row1[0] + w11 * row1[bpp];
    const float c1 = w00 * row0[1] + w10 * row0[bpp + 1] + w01 * row1[1] + w11 * row1[bpp + 1];
    const float c2 = w00 * row0[2] + w10 * row0[bpp + 2] + w01 * row1[2] + w11 * row1[bpp + 2];

    if (swap_rb) {
        out_r = c0;
        out_g = c1;
        out_b = c2;
    } else {
        out_b = c0;
        out_g = c1;
        out_r = c2;
    }
}

}  // namespace

void Engine::init_color_tables() noexcept {
    for (int i = 0; i < 256; ++i) {
        const float c = static_cast<float>(i) / 255.0f;
        srgb_to_lin_[static_cast<std::size_t>(i)] =
            (c <= 0.04045f) ? (c / 12.92f) : std::pow((c + 0.055f) / 1.055f, 2.4f);
    }
    for (int i = 0; i <= 2048; ++i) {
        const float t = (static_cast<float>(i) / 2048.0f) * 1.25f;
        xyz_cbrt_lut_[static_cast<std::size_t>(i)] =
            (t > 0.008856f) ? std::cbrt(t) : (7.787f * t + (16.0f / 116.0f));
    }
}

std::array<float, 3> Engine::grade_and_to_lab(
    float b_raw, float g_raw, float r_raw, const std::array<float, 3>& wb_gain
) const noexcept {
    const float b = std::clamp(b_raw * wb_gain[0], 0.0f, 255.0f) * (1.0f / 255.0f);
    const float g = std::clamp(g_raw * wb_gain[1], 0.0f, 255.0f) * (1.0f / 255.0f);
    const float r = std::clamp(r_raw * wb_gain[2], 0.0f, 255.0f) * (1.0f / 255.0f);

    const float bb = b * b, gg = g * g, rr = r * r;
    const float bg = b * g, br = b * r, gr = g * r;

    auto eval_ch = [&](std::size_t ch) noexcept -> std::uint8_t {
        const float v = w_poly_[0 * 3 + ch]
            + b  * w_poly_[1 * 3 + ch] + g  * w_poly_[2 * 3 + ch] + r  * w_poly_[3 * 3 + ch]
            + bb * w_poly_[4 * 3 + ch] + gg * w_poly_[5 * 3 + ch] + rr * w_poly_[6 * 3 + ch]
            + bg * w_poly_[7 * 3 + ch] + br * w_poly_[8 * 3 + ch] + gr * w_poly_[9 * 3 + ch];
        return static_cast<std::uint8_t>(std::clamp(v * 255.0f + 0.5f, 0.0f, 255.0f));
    };

    const std::uint8_t bu = eval_ch(0);
    const std::uint8_t gu = eval_ch(1);
    const std::uint8_t ru = eval_ch(2);

    const float Bl = srgb_to_lin_[bu];
    const float Gl = srgb_to_lin_[gu];
    const float Rl = srgb_to_lin_[ru];

    const float X = (0.412453f * Rl + 0.357580f * Gl + 0.180423f * Bl) * (1.0f / 0.950456f);
    const float Y = (0.212671f * Rl + 0.715160f * Gl + 0.072169f * Bl);
    const float Z = (0.019334f * Rl + 0.119193f * Gl + 0.950227f * Bl) * (1.0f / 1.088754f);

    auto lut_f = [&](float t) noexcept -> float {
        const float idx_f = std::clamp(t * (2048.0f / 1.25f), 0.0f, 2048.0f);
        const int idx = static_cast<int>(idx_f);
        const float frac = idx_f - static_cast<float>(idx);
        const int idx1 = std::min(idx + 1, 2048);
        return xyz_cbrt_lut_[static_cast<std::size_t>(idx)] * (1.0f - frac)
             + xyz_cbrt_lut_[static_cast<std::size_t>(idx1)] * frac;
    };

    const float fX = lut_f(X);
    const float fY = lut_f(Y);
    const float fZ = lut_f(Z);

    const float L_cv = ((Y > 0.008856f) ? (116.0f * fY - 16.0f) : (903.3f * Y)) * (255.0f / 100.0f);
    const float a_cv = 500.0f * (fX - fY) + 128.0f;
    const float b_cv = 200.0f * (fY - fZ) + 128.0f;
    return {L_cv, a_cv, b_cv};
}

std::expected<Engine, std::string> Engine::load_from_file(std::string_view ttrb_path) {
    std::ifstream in(std::string(ttrb_path), std::ios::binary);
    if (!in) {
        return std::unexpected(std::format("Failed to open board asset: {}", ttrb_path));
    }

    auto read_exact = [&](void* dst, std::size_t n) -> bool {
        return static_cast<bool>(in.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(n)));
    };

    char magic[4]{};
    std::uint32_t version = 0, cw = 0, ch = 0, rhw = 0, rhh = 0, n_cities = 0, n_routes = 0, n_slots = 0, n_anchors = 0;
    if (!read_exact(magic, 4) || std::memcmp(magic, "TTRB", 4) != 0) {
        return std::unexpected("Invalid TTRB magic header");
    }
    if (!read_exact(&version, 4) || version != 1 ||
        !read_exact(&cw, 4) || !read_exact(&ch, 4) ||
        !read_exact(&rhw, 4) || !read_exact(&rhh, 4) ||
        !read_exact(&n_cities, 4) || !read_exact(&n_routes, 4) ||
        !read_exact(&n_slots, 4) || !read_exact(&n_anchors, 4)) {
        return std::unexpected("Corrupt TTRB header");
    }

    Engine eng;
    eng.init_color_tables();
    eng.canon_w_ = cw;
    eng.canon_h_ = ch;
    eng.px_per_cm_ = static_cast<float>(cw) / 79.0f;
    eng.ref_half_w_ = rhw;
    eng.ref_half_h_ = rhh;

    if (!read_exact(eng.w_poly_.data(), sizeof(float) * 30)) {
        return std::unexpected("Failed reading W_poly");
    }

    eng.ref_half_lab_.resize(static_cast<std::size_t>(rhw) * rhh * 3);
    if (!read_exact(eng.ref_half_lab_.data(), eng.ref_half_lab_.size())) {
        return std::unexpected("Failed reading reference Lab map");
    }

    eng.anchors_.resize(n_anchors);
    for (std::uint32_t a = 0; a < n_anchors; ++a) {
        float vals[7]{};
        if (!read_exact(vals, sizeof(vals))) {
            return std::unexpected("Failed reading anchor");
        }
        auto& anc = eng.anchors_[a];
        anc.x = vals[0]; anc.y = vals[1]; anc.w = vals[2]; anc.h = vals[3];
        anc.ref_bgr = {vals[4], vals[5], vals[6]};
        std::size_t k = 0;
        for (int iy = 0; iy < 9; ++iy) {
            const float py = anc.y + (-0.4f + 0.8f * (static_cast<float>(iy) / 8.0f)) * anc.h;
            for (int ix = 0; ix < 9; ++ix) {
                const float px = anc.x + (-0.4f + 0.8f * (static_cast<float>(ix) / 8.0f)) * anc.w;
                anc.pts_xy_cm[k * 2 + 0] = px / eng.px_per_cm_;
                anc.pts_xy_cm[k * 2 + 1] = py / eng.px_per_cm_;
                ++k;
            }
        }
    }

    // Precompute spire offset templates
    std::vector<std::pair<int, int>> spire_offs;
    for (int dy : {-6, -3, 0, 3, 6}) {
        for (int dx : {-6, -3, 0, 3, 6}) {
            if (dx * dx + dy * dy <= 49) {
                spire_offs.emplace_back(dx, dy);
            }
        }
    }
    constexpr std::array<std::pair<int, int>, 9> kSubPatch = {{
        {-2, -2}, {0, -2}, {2, -2}, {-2, 0}, {0, 0}, {2, 0}, {-2, 2}, {0, 2}, {2, 2}
    }};

    eng.cities_.resize(n_cities);
    eng.city_dot_xy_cm_.resize(n_cities);
    eng.spire_center_xy_cm_.resize(n_cities);
    eng.spire_sub_xy_cm_.resize(n_cities);

    for (std::uint32_t c = 0; c < n_cities; ++c) {
        char name_buf[32]{};
        float xy[2]{};
        if (!read_exact(name_buf, 32) || !read_exact(xy, sizeof(xy)) ||
            !read_exact(eng.cities_[c].ref_dot_lab.data(), sizeof(float) * 81 * 3)) {
            return std::unexpected("Failed reading city");
        }
        name_buf[31] = '\0';
        eng.cities_[c].id = name_buf;
        eng.cities_[c].x_px = xy[0];
        eng.cities_[c].y_px = xy[1];

        std::size_t dk = 0;
        for (int dy = -8; dy <= 8; dy += 2) {
            for (int dx = -8; dx <= 8; dx += 2) {
                eng.city_dot_xy_cm_[c][dk * 2 + 0] = (xy[0] + static_cast<float>(dx)) / eng.px_per_cm_;
                eng.city_dot_xy_cm_[c][dk * 2 + 1] = (xy[1] + static_cast<float>(dy)) / eng.px_per_cm_;
                ++dk;
            }
        }

        for (std::size_t oi = 0; oi < kNumSpireOffsets; ++oi) {
            const float bx = xy[0] + static_cast<float>(spire_offs[oi].first);
            const float by = xy[1] + static_cast<float>(spire_offs[oi].second);
            eng.spire_center_xy_cm_[c][oi * 2 + 0] = bx / eng.px_per_cm_;
            eng.spire_center_xy_cm_[c][oi * 2 + 1] = by / eng.px_per_cm_;
            for (std::size_t pi = 0; pi < 9; ++pi) {
                const std::size_t flat = oi * 9 + pi;
                eng.spire_sub_xy_cm_[c][flat * 2 + 0] = (bx + static_cast<float>(kSubPatch[pi].first)) / eng.px_per_cm_;
                eng.spire_sub_xy_cm_[c][flat * 2 + 1] = (by + static_cast<float>(kSubPatch[pi].second)) / eng.px_per_cm_;
            }
        }
    }

    eng.routes_.resize(n_routes);
    for (std::uint32_t r = 0; r < n_routes; ++r) {
        char rid_buf[40]{};
        std::int32_t ints[9]{};
        std::uint32_t u32s[2]{};
        if (!read_exact(rid_buf, 40) || !read_exact(ints, sizeof(ints)) || !read_exact(u32s, sizeof(u32s))) {
            return std::unexpected("Failed reading route");
        }
        rid_buf[39] = '\0';
        auto& rt = eng.routes_[r];
        rt.id = rid_buf;
        rt.city_a = ints[0];
        rt.city_b = ints[1];
        rt.length = ints[2];
        rt.points = ints[3];
        rt.track_color = static_cast<TrackColor>(ints[4]);
        rt.is_tunnel = (ints[5] != 0);
        rt.locomotives = ints[6];
        rt.partner_route = ints[7];
        rt.shift_dir_limit = ints[8];
        rt.slot_begin = u32s[0];
        rt.slot_count = u32s[1];
    }

    eng.slots_.resize(n_slots);
    std::array<float, 16 * 22 * 3> tmp_ref_patch{};
    for (std::uint32_t s = 0; s < n_slots; ++s) {
        std::uint32_t r_idx = 0;
        float svals[3]{};
        if (!read_exact(&r_idx, 4) || !read_exact(svals, sizeof(svals)) ||
            !read_exact(tmp_ref_patch.data(), sizeof(float) * tmp_ref_patch.size())) {
            return std::unexpected("Failed reading slot");
        }
        auto& sl = eng.slots_[s];
        sl.route_idx = r_idx;
        sl.x_px = svals[0];
        sl.y_px = svals[1];
        sl.angle_deg = svals[2];

        const int lim = eng.routes_[r_idx].shift_dir_limit;
        for (std::size_t si = 0; si < 9; ++si) {
            if (lim < 0) {
                sl.allowed_shifts[si] = (kLateralShiftsPx[si] <= 2.0f);
            } else if (lim > 0) {
                sl.allowed_shifts[si] = (kLateralShiftsPx[si] >= -2.0f);
            } else {
                sl.allowed_shifts[si] = true;
            }
        }

        // Precompute zero-mean unit-norm reference luminance (16x22) and interior core Lab (10x18x3)
        float sum_L = 0.0f;
        for (std::size_t idx = 0; idx < 16 * 22; ++idx) {
            sum_L += tmp_ref_patch[idx * 3 + 0];
        }
        const float mean_L = sum_L / static_cast<float>(16 * 22);
        float norm_sq = 0.0f;
        for (std::size_t idx = 0; idx < 16 * 22; ++idx) {
            const float zm = tmp_ref_patch[idx * 3 + 0] - mean_L;
            sl.ref_L_unit[idx] = zm;
            norm_sq += zm * zm;
        }
        const float inv_norm = 1.0f / (std::sqrt(norm_sq) + 1e-6f);
        for (float& v : sl.ref_L_unit) {
            v *= inv_norm;
        }

        std::size_t ck = 0;
        for (int r0 = 3; r0 < 13; ++r0) {
            for (int c0 = 2; c0 < 20; ++c0) {
                const std::size_t src_i = (static_cast<std::size_t>(r0) * 22 + static_cast<std::size_t>(c0)) * 3;
                sl.ref_core_lab[ck++] = tmp_ref_patch[src_i + 0];
                sl.ref_core_lab[ck++] = tmp_ref_patch[src_i + 1];
                sl.ref_core_lab[ck++] = tmp_ref_patch[src_i + 2];
            }
        }

        // Precompute 3D canonical sample XY coordinates in cm for z=0 (24x22) and h=0.50cm (17x16)
        const float rad = sl.angle_deg * (std::numbers::pi_v<float> / 180.0f);
        const float cs = std::cos(rad);
        const float sn = std::sin(rad);

        std::size_t z0_k = 0;
        for (int ry = 0; ry < 24; ++ry) {
            const float ly = static_cast<float>(ry) - 11.5f;
            for (int rx = 0; rx < 22; ++rx) {
                const float lx = (static_cast<float>(rx) - 10.5f) * 2.0f;
                sl.z0_xy_cm[z0_k * 2 + 0] = (sl.x_px + lx * cs - ly * sn) / eng.px_per_cm_;
                sl.z0_xy_cm[z0_k * 2 + 1] = (sl.y_px + lx * sn + ly * cs) / eng.px_per_cm_;
                ++z0_k;
            }
        }

        std::size_t zh_k = 0;
        for (int ry = 0; ry < 17; ++ry) {
            const float ly = (static_cast<float>(ry) - 8.0f) * 2.0f;
            for (int rx = 0; rx < 16; ++rx) {
                const float lx = (static_cast<float>(rx) - 7.5f) * 2.0f;
                sl.zh_xy_cm[zh_k * 2 + 0] = (sl.x_px + lx * cs - ly * sn) / eng.px_per_cm_;
                sl.zh_xy_cm[zh_k * 2 + 1] = (sl.y_px + lx * sn + ly * cs) / eng.px_per_cm_;
                ++zh_k;
            }
        }
    }

    eng.city_names_upper_.resize(n_cities);
    for (std::uint32_t c = 0; c < n_cities; ++c) {
        std::string up = eng.cities_[c].id;
        for (char& ch_c : up) {
            if (ch_c >= 'a' && ch_c <= 'z') {
                ch_c = static_cast<char>(ch_c - 'a' + 'A');
            }
        }
        eng.city_names_upper_[c] = std::move(up);
    }

    std::uint32_t n_tickets = 0;
    if (read_exact(&n_tickets, 4) && n_tickets > 0 && n_tickets <= 256) {
        eng.tickets_.resize(n_tickets);
        for (std::uint32_t ti = 0; ti < n_tickets; ++ti) {
            char tid_buf[40]{};
            std::int32_t tints[4]{};
            if (!read_exact(tid_buf, 40) || !read_exact(tints, sizeof(tints))) {
                return std::unexpected("Failed reading destination ticket");
            }
            tid_buf[39] = '\0';
            auto& tk = eng.tickets_[ti];
            tk.index = ti;
            tk.id = tid_buf;
            tk.city_a = tints[0];
            tk.city_b = tints[1];
            tk.points = tints[2];
            tk.is_long_route = (tints[3] != 0);
        }
    }

    eng.reset();
    return eng;
}

void Engine::clear_tickets() noexcept {
    for (auto& pt : player_tickets_) {
        pt.clear();
    }
}

void Engine::set_player_tickets(PlayerColor player, std::span<const std::uint32_t> ticket_indices) {
    const auto p_val = static_cast<std::uint8_t>(player);
    if (p_val < 1 || p_val > 5) return;
    auto& dst = player_tickets_[static_cast<std::size_t>(p_val - 1)];
    dst.clear();
    for (const std::uint32_t idx : ticket_indices) {
        if (idx < tickets_.size() && std::find(dst.begin(), dst.end(), idx) == dst.end()) {
            dst.push_back(idx);
        }
    }
}

void Engine::reset() noexcept {
    frames_seen_ = 0;
    keyframes_.clear();
    clear_tickets();
    session_wb_gain_ = {1.0f, 1.0f, 1.0f};
    session_wb_conf_ = 0.0f;

    const std::size_t ns = slots_.size();
    const std::size_t nc = cities_.size();
    const std::size_t nr = routes_.size();

    acc_z0_top_lab_.assign(ns * 24 * 22 * 3, 0.0f);
    acc_z0_top_w_.assign(ns, 0.0f);
    z0_top_dirty_.assign(ns, 0);
    cached_min_z0_diff_.assign(ns, 30.0f);
    cached_max_ncc_.assign(ns, 0.0f);

    acc_z0_south_lab_.assign(ns * 12 * 18 * 3, 0.0f);
    acc_z0_south_w_.assign(ns, 0.0f);
    acc_z0_north_lab_.assign(ns * 12 * 18 * 3, 0.0f);
    acc_z0_north_w_.assign(ns, 0.0f);

    acc_zh_lab_.assign(ns * 17 * 16 * 3, 0.0f);
    acc_zh_w_.assign(ns, 0.0f);
    zh_dirty_.assign(ns, 0);

    acc_cdot_lab_.assign(nc * 81 * 3, 0.0f);
    acc_cdot_w_.assign(nc, 0.0f);

    acc_spire_lab_.assign(nc * kNumAzBins * kNumSpireOffsets * 3, 0.0f);
    acc_spire_bg_.assign(nc * kNumAzBins * kNumSpireOffsets, 0.0f);
    acc_spire_w_.assign(nc * kNumAzBins, 0.0f);

    scratch_slot_min_d_.assign(ns, 50.0f);
    scratch_slot_occ_.assign(ns, -20.0f);
    scratch_slot_ll_.assign(ns, std::array<float, 5>{-50.0f, -50.0f, -50.0f, -50.0f, -50.0f});
    scratch_slot_w_.assign(ns, 1.0f);
    scratch_route_ll_.assign(nr, std::array<float, 5>{0.0f, 0.0f, 0.0f, 0.0f, 0.0f});

    has_valid_protos_ = false;
    plastic_protos_ = kInitialPlasticLab;
    cached_stations_.assign(nc, StationPrediction{});
    cached_routes_.assign(nr, RoutePrediction{});
    prev_route_colors_.assign(nr, PlayerColor::None);
    route_stable_streak_.assign(nr, 0);
}

float Engine::compute_sharpness(
    std::span<const std::uint8_t> pixels,
    std::uint32_t width,
    std::uint32_t height,
    std::uint32_t stride,
    std::uint32_t bpp
) noexcept {
    // Fast strided Tenengrad / Sobel gradient sharpness across interior 70% ROI (<0.2 ms)
    const std::uint32_t x0 = width / 6;
    const std::uint32_t x1 = width - width / 6;
    const std::uint32_t y0 = height / 6;
    const std::uint32_t y1 = height - height / 6;
    const std::uint8_t* base = pixels.data();

    double grad_sq_sum = 0.0;
    std::uint32_t count = 0;
    for (std::uint32_t y = y0; y + 2 < y1; y += 4) {
        const std::uint8_t* r_up = base + static_cast<std::size_t>(y - 1) * stride;
        const std::uint8_t* r_md = base + static_cast<std::size_t>(y) * stride;
        const std::uint8_t* r_dn = base + static_cast<std::size_t>(y + 1) * stride;
        for (std::uint32_t x = x0; x + 2 < x1; x += 4) {
            const std::size_t off = static_cast<std::size_t>(x) * bpp + 1;  // Green channel approximates luminance cleanly
            const int gx = static_cast<int>(r_md[off + bpp]) - static_cast<int>(r_md[off - bpp]);
            const int gy = static_cast<int>(r_dn[off]) - static_cast<int>(r_up[off]);
            grad_sq_sum += static_cast<double>(gx * gx + gy * gy);
            ++count;
        }
    }
    return (count > 0) ? static_cast<float>(std::sqrt(grad_sq_sum / static_cast<double>(count))) : 0.0f;
}

ScanStatus Engine::ingest_frame(
    std::span<const std::uint8_t> pixels,
    std::uint32_t width,
    std::uint32_t height,
    std::uint32_t row_stride,
    PixelFormat fmt,
    const CameraPose& pose
) {
    const auto t_start = std::chrono::steady_clock::now();
    ++frames_seen_;

    const std::uint32_t bpp = (fmt == PixelFormat::BGRA32 || fmt == PixelFormat::RGBA32) ? 4U : 3U;
    const bool swap_rb = (fmt == PixelFormat::RGB24 || fmt == PixelFormat::RGBA32);
    const std::uint32_t stride = (row_stride == 0) ? (width * bpp) : row_stride;

    auto make_status = [&](FrameDecision dec) -> ScanStatus {
        const std::size_t ns = slots_.size();
        const std::size_t nr = routes_.size();
        const std::size_t nc = cities_.size();

        std::uint32_t covered_slots = 0;
        std::array<std::uint32_t, 4> missing_quad{0, 0, 0, 0};  // NW, NE, SW, SE
        for (std::size_t s = 0; s < ns; ++s) {
            if (acc_zh_w_[s] > 0.08f && acc_z0_top_w_[s] > 0.02f) {
                ++covered_slots;
            } else {
                const bool east = (slots_[s].x_px >= static_cast<float>(canon_w_) * 0.5f);
                const bool south = (slots_[s].y_px >= static_cast<float>(canon_h_) * 0.5f);
                missing_quad[(south ? 2U : 0U) + (east ? 1U : 0U)] += 1;
            }
        }
        const float slot_cov_pct = 100.0f * static_cast<float>(covered_slots) / static_cast<float>(ns);

        // Targeted 3D multi-angle lock on occluded city dots!
        std::uint32_t occ_total = 0;
        std::uint32_t occ_locked = 0;
        for (std::size_t c = 0; c < nc; ++c) {
            const auto& st = cached_stations_[c];
            if (st.dot_diff >= 55.0f) {
                ++occ_total;
                // Check angular separation across populated 60-deg azimuth bins
                bool has_opposing_3d = (st.azimuth_sectors >= 3);
                if (!has_opposing_3d && st.azimuth_sectors >= 2) {
                    int first_b = -1;
                    for (int b = 0; b < 6; ++b) {
                        if (acc_spire_w_[c * 6 + static_cast<std::size_t>(b)] > 0.1f) {
                            if (first_b < 0) {
                                first_b = b;
                            } else {
                                const int gap = std::min(std::abs(b - first_b), 6 - std::abs(b - first_b));
                                if (gap >= 2 && (st.spire_score >= 36.5f || st.spire_score <= 32.0f)) {
                                    has_opposing_3d = true;
                                }
                            }
                        }
                    }
                }
                if (has_opposing_3d) {
                    ++occ_locked;
                }
            }
        }

        std::uint32_t stable_routes = 0;
        for (std::size_t r = 0; r < nr; ++r) {
            float min_route_zh_w = 1e9f;
            for (std::uint32_t k = 0; k < routes_[r].slot_count; ++k) {
                min_route_zh_w = std::min(min_route_zh_w, acc_zh_w_[routes_[r].slot_begin + k]);
            }
            const bool streak_ok = (cached_routes_[r].confidence >= 0.72f && route_stable_streak_[r] >= 2);
            const bool multiview_ok = (min_route_zh_w >= 0.85f && cached_routes_[r].confidence >= 0.72f);
            if (streak_ok || multiview_ok) {
                ++stable_routes;
            }
        }
        const float route_stab_pct = 100.0f * static_cast<float>(stable_routes) / static_cast<float>(nr);

        const bool ready = (keyframes_.size() >= 3)
            && (slot_cov_pct >= 99.0f)
            && (occ_total > 0 && occ_locked == occ_total)
            && (route_stab_pct >= 95.0f);

        std::string guide;
        if (dec == FrameDecision::RejectedMotionBlur) {
            guide = "Hold steadier — motion blur rejected.";
        } else if (ready) {
            guide = "Enough data collected — 100% board & 3D station lock ready to score!";
        } else if (slot_cov_pct < 99.0f) {
            constexpr std::array<std::string_view, 4> kQNames = {"NW (UK/France)", "NE (Baltics/Russia)", "SW (Iberia/Italy)", "SE (Balkans/Turkey)"};
            const auto max_it = std::max_element(missing_quad.begin(), missing_quad.end());
            const std::size_t q_idx = static_cast<std::size_t>(std::distance(missing_quad.begin(), max_it));
            guide = std::format("Pan camera over {} ({:.0f}% of board slots covered).", kQNames[q_idx], slot_cov_pct);
        } else if (occ_locked < occ_total) {
            guide = std::format("Sweep from an opposing angle to 3D-confirm stations ({}/{} occluded cities locked).", occ_locked, occ_total);
        } else {
            guide = std::format("Capture 1 more steady angle to confirm route consensus ({:.0f}% stable).", route_stab_pct);
        }

        const auto t_now = std::chrono::steady_clock::now();
        const float ms = std::chrono::duration<float, std::milli>(t_now - t_start).count();

        ScanStatus status;
        status.decision = dec;
        status.process_ms = ms;
        status.frames_seen = frames_seen_;
        status.keyframes_fused = static_cast<std::uint32_t>(keyframes_.size());
        status.slot_coverage_pct = slot_cov_pct;
        status.occluded_cities_total = occ_total;
        status.occluded_cities_locked = occ_locked;
        status.route_stability_pct = route_stab_pct;
        status.ready_to_score = ready;
        status.guidance = std::move(guide);
        return status;
    };

    // 1. Camera center C = -R^T * t (in board cm) & viewing elevation/azimuth
    const auto& R = pose.R;
    const auto& t = pose.t;
    const std::array<float, 3> C_cm = {
        -(R[0] * t[0] + R[3] * t[1] + R[6] * t[2]),
        -(R[1] * t[0] + R[4] * t[1] + R[7] * t[2]),
        -(R[2] * t[0] + R[5] * t[1] + R[8] * t[2]),
    };
    const float dx_c = C_cm[0] - 39.5f;
    const float dy_c = C_cm[1] - 26.5f;
    const float elev_rad = std::atan2(std::abs(C_cm[2]), std::sqrt(dx_c * dx_c + dy_c * dy_c));
    const float elev_deg = elev_rad * (180.0f / std::numbers::pi_v<float>);
    const float azim_deg = std::atan2(dy_c, dx_c) * (180.0f / std::numbers::pi_v<float>);

    if (elev_deg < 22.0f) {
        auto st = make_status(FrameDecision::RejectedLowAngle);
        st.elevation_deg = elev_deg;
        st.azimuth_deg = azim_deg;
        return st;
    }

    // 2. Fast Sharpness Gate (<0.2 ms): reject motion-blurred frames
    const float sharpness = compute_sharpness(pixels, width, height, stride, bpp);
    if (sharpness < 11.5f) {
        auto st = make_status(FrameDecision::RejectedMotionBlur);
        st.sharpness_score = sharpness;
        st.elevation_deg = elev_deg;
        st.azimuth_deg = azim_deg;
        return st;
    }

    const float fx = pose.K[0];
    const float fy = pose.K[4];
    const float cx_k = pose.K[2];
    const float cy_k = pose.K[5];
    const float max_u = static_cast<float>(width) - 3.0f;
    const float max_v = static_cast<float>(height) - 3.0f;

    // Optical-axis board intersection (Z = 0) to distinguish true duplicate stills from panned close-ups
    const float dx_cam = (static_cast<float>(width) * 0.5f - cx_k) / fx;
    const float dy_cam = (static_cast<float>(height) * 0.5f - cy_k) / fy;
    const float dwx = R[0] * dx_cam + R[3] * dy_cam + R[6];
    const float dwy = R[1] * dx_cam + R[4] * dy_cam + R[7];
    const float dwz = R[2] * dx_cam + R[5] * dy_cam + R[8];
    const float lam_look = (std::abs(dwz) > 1e-4f) ? (-C_cm[2] / dwz) : 0.0f;
    const std::array<float, 2> look_xy_cm = {C_cm[0] + lam_look * dwx, C_cm[1] + lam_look * dwy};

    auto project_pt = [&](float X, float Y, float Z, float& u_out, float& v_out) noexcept -> bool {
        const float xc = R[0] * X + R[1] * Y + R[2] * Z + t[0];
        const float yc = R[3] * X + R[4] * Y + R[5] * Z + t[1];
        const float zc = R[6] * X + R[7] * Y + R[8] * Z + t[2];
        if (zc <= 1.0f) {
            return false;
        }
        const float inv_z = 1.0f / zc;
        u_out = xc * inv_z * fx + cx_k;
        v_out = yc * inv_z * fy + cy_k;
        return (u_out >= 2.0f && u_out < max_u && v_out >= 2.0f && v_out < max_v);
    };

    auto project_unchecked = [&](float X, float Y, float Z, float& u_out, float& v_out) noexcept {
        const float xc = R[0] * X + R[1] * Y + R[2] * Z + t[0];
        const float yc = R[3] * X + R[4] * Y + R[5] * Z + t[1];
        const float zc = R[6] * X + R[7] * Y + R[8] * Z + t[2];
        const float inv_z = 1.0f / zc;
        u_out = xc * inv_z * fx + cx_k;
        v_out = yc * inv_z * fy + cy_k;
    };

    const bool is_south = (C_cm[1] > 35.0f);
    const bool is_north = (C_cm[1] < 15.0f && elev_deg > 30.0f);

    // 3. Spatial + Angular Novelty Check across all 300 slot centers & 47 city centers (<0.01 ms)
    std::uint32_t vis_slots = 0;
    std::uint32_t newly_covered_slots = 0;
    std::uint32_t new_hemi_slots = 0;
    for (std::size_t s = 0; s < slots_.size(); ++s) {
        float u = 0.0f, v = 0.0f;
        if (project_pt(slots_[s].x_px / px_per_cm_, slots_[s].y_px / px_per_cm_, -0.25f, u, v)) {
            ++vis_slots;
            if (acc_zh_w_[s] < 0.25f || (elev_deg >= 46.0f && acc_z0_top_w_[s] < 0.20f)) {
                ++newly_covered_slots;
            }
            if ((is_south && acc_z0_south_w_[s] < 0.10f) || (is_north && acc_z0_north_w_[s] < 0.10f)) {
                ++new_hemi_slots;
            }
        }
    }
    if (vis_slots < 8) {
        auto st = make_status(FrameDecision::RejectedNoBoardOverlap);
        st.sharpness_score = sharpness;
        st.elevation_deg = elev_deg;
        st.azimuth_deg = azim_deg;
        return st;
    }

    std::uint32_t new_city_az_sectors = 0;
    if (elev_deg >= 30.0f) {
        for (std::size_t c = 0; c < cities_.size(); ++c) {
            float u = 0.0f, v = 0.0f;
            const float cx_cm = cities_[c].x_px / px_per_cm_;
            const float cy_cm = cities_[c].y_px / px_per_cm_;
            if (project_pt(cx_cm, cy_cm, -1.70f, u, v)) {
                const float laz = std::atan2(C_cm[1] - cy_cm, C_cm[0] - cx_cm) * (180.0f / std::numbers::pi_v<float>);
                int bin = static_cast<int>(std::floor((laz + 180.0f) / 60.0f)) % 6;
                if (bin < 0) bin += 6;
                if (acc_spire_w_[c * 6 + static_cast<std::size_t>(bin)] < 0.1f) {
                    ++new_city_az_sectors;
                }
            }
        }
    }

    bool exact_dup_view = false;
    bool same_angle_panned = false;
    for (const auto& kf : keyframes_) {
        const float dpx = C_cm[0] - kf.cam_pos_cm[0];
        const float dpy = C_cm[1] - kf.cam_pos_cm[1];
        const float dpz = C_cm[2] - kf.cam_pos_cm[2];
        const float d_pos = std::sqrt(dpx * dpx + dpy * dpy + dpz * dpz);

        float d_az = std::fmod(azim_deg - kf.azim_deg + 180.0f, 360.0f);
        if (d_az < 0.0f) d_az += 360.0f;
        d_az = std::abs(d_az - 180.0f);
        const float d_el = std::abs(elev_deg - kf.elev_deg);

        if (d_pos < 7.5f && d_az < 10.0f && d_el < 6.0f) {
            const float dlx = look_xy_cm[0] - kf.look_xy_cm[0];
            const float dly = look_xy_cm[1] - kf.look_xy_cm[1];
            const float d_look = std::sqrt(dlx * dlx + dly * dly);
            if (d_look < 8.0f) {
                exact_dup_view = true;
                break;
            }
            same_angle_panned = true;
        }
    }

    if (exact_dup_view || (same_angle_panned && newly_covered_slots < 4 && new_hemi_slots < 6 && new_city_az_sectors == 0)) {
        auto st = make_status(FrameDecision::SkippedRedundantView);
        st.sharpness_score = sharpness;
        st.elevation_deg = elev_deg;
        st.azimuth_deg = azim_deg;
        return st;
    }

    // 4. Session-pooled White-Balance estimation from visible uncovered calibration anchors
    const std::uint8_t* raw_ptr = pixels.data();
    std::array<float, 6> r_b{}, r_g{}, r_r{};
    std::size_t valid_anc = 0;
    std::array<float, 81> ab_buf{}, ag_buf{}, ar_buf{};

    for (const auto& anc : anchors_) {
        std::size_t cnt = 0;
        for (std::size_t k = 0; k < 81; ++k) {
            float u = 0.0f, v = 0.0f;
            if (project_pt(anc.pts_xy_cm[k * 2 + 0], anc.pts_xy_cm[k * 2 + 1], 0.0f, u, v)) {
                float sb = 0.0f, sg = 0.0f, sr = 0.0f;
                sample_bilinear_bgr(raw_ptr, stride, bpp, swap_rb, u, v, sb, sg, sr);
                ab_buf[cnt] = sb; ag_buf[cnt] = sg; ar_buf[cnt] = sr;
                ++cnt;
            }
        }
        if (cnt >= 35) {
            const float mb = fast_median(std::span<float>(ab_buf.data(), cnt));
            const float mg = fast_median(std::span<float>(ag_buf.data(), cnt));
            const float mr = fast_median(std::span<float>(ar_buf.data(), cnt));
            if ((mb + mg + mr) * (1.0f / 3.0f) > 20.0f && valid_anc < 6) {
                r_b[valid_anc] = anc.ref_bgr[0] / std::max(mb, 1.0f);
                r_g[valid_anc] = anc.ref_bgr[1] / std::max(mg, 1.0f);
                r_r[valid_anc] = anc.ref_bgr[2] / std::max(mr, 1.0f);
                ++valid_anc;
            }
        }
    }

    std::array<float, 3> wb_gain = session_wb_gain_;
    if (valid_anc > 0) {
        const std::array<float, 3> local_wb = {
            std::clamp(fast_median(std::span<float>(r_b.data(), valid_anc)), 0.70f, 1.45f),
            std::clamp(fast_median(std::span<float>(r_g.data(), valid_anc)), 0.70f, 1.45f),
            std::clamp(fast_median(std::span<float>(r_r.data(), valid_anc)), 0.70f, 1.45f),
        };
        if (valid_anc >= 3) {
            if (session_wb_conf_ > 0.0f) {
                for (std::size_t i = 0; i < 3; ++i) {
                    wb_gain[i] = 0.75f * local_wb[i] + 0.25f * session_wb_gain_[i];
                }
            } else {
                wb_gain = local_wb;
            }
            session_wb_gain_ = wb_gain;
            session_wb_conf_ = 1.0f;
        } else if (session_wb_conf_ > 0.0f) {
            for (std::size_t i = 0; i < 3; ++i) {
                wb_gain[i] = 0.20f * local_wb[i] + 0.80f * session_wb_gain_[i];
            }
        } else {
            wb_gain = local_wb;
        }
    }

    // 5. Fused Single-Pass 3D Projection + Bilinear Sample + Lab Grading + Accumulation (Zero Heap Allocations!)
    const float sin_el = std::sin(elev_rad);
    const bool use_z0_top = (elev_deg >= 46.0f) || (keyframes_.empty() && elev_deg >= 32.0f);
    const float w_top = (elev_deg >= 46.0f) ? std::pow(sin_el, 5.0f) : (0.25f * std::pow(sin_el, 6.0f));
    const float w_hemi = sin_el * sin_el;
    const bool use_zh = (elev_deg >= 28.0f);
    const float w_zh = std::pow(sin_el, 3.5f);

    for (std::size_t s = 0; s < slots_.size(); ++s) {
        const auto& sl = slots_[s];
        float u0 = 0.0f, v0 = 0.0f, u1 = 0.0f, v1 = 0.0f, u2 = 0.0f, v2 = 0.0f, u3 = 0.0f, v3 = 0.0f;

        // Convex planar quad check: if all 4 corners have zc > 1 and project in-bounds, every interior sample is guaranteed valid!
        if (use_z0_top || is_south || is_north) {
            const bool z0_in = project_pt(sl.z0_xy_cm[0], sl.z0_xy_cm[1], 0.0f, u0, v0)
                && project_pt(sl.z0_xy_cm[21 * 2], sl.z0_xy_cm[21 * 2 + 1], 0.0f, u1, v1)
                && project_pt(sl.z0_xy_cm[(23 * 22) * 2], sl.z0_xy_cm[(23 * 22) * 2 + 1], 0.0f, u2, v2)
                && project_pt(sl.z0_xy_cm[(23 * 22 + 21) * 2], sl.z0_xy_cm[(23 * 22 + 21) * 2 + 1], 0.0f, u3, v3);

            if (z0_in) {
                if (use_z0_top) {
                    float* dst_top = acc_z0_top_lab_.data() + s * (24 * 22 * 3);
                    float* dst_hemi = (is_south ? acc_z0_south_lab_.data() : (is_north ? acc_z0_north_lab_.data() : nullptr));
                    if (dst_hemi != nullptr) {
                        dst_hemi += s * (12 * 18 * 3);
                    }
                    std::size_t hk = 0;
                    for (int ry = 0; ry < 24; ++ry) {
                        for (int rx = 0; rx < 22; ++rx) {
                            const std::size_t k = static_cast<std::size_t>(ry * 22 + rx);
                            float u = 0.0f, v = 0.0f, sb = 0.0f, sg = 0.0f, sr = 0.0f;
                            project_unchecked(sl.z0_xy_cm[k * 2 + 0], sl.z0_xy_cm[k * 2 + 1], 0.0f, u, v);
                            sample_bilinear_bgr(raw_ptr, stride, bpp, swap_rb, u, v, sb, sg, sr);
                            const auto lab = grade_and_to_lab(sb, sg, sr, wb_gain);
                            dst_top[k * 3 + 0] += w_top * lab[0];
                            dst_top[k * 3 + 1] += w_top * lab[1];
                            dst_top[k * 3 + 2] += w_top * lab[2];
                            if (dst_hemi != nullptr && ry >= 6 && ry < 18 && rx >= 2 && rx < 20) {
                                dst_hemi[hk++] += w_hemi * lab[0];
                                dst_hemi[hk++] += w_hemi * lab[1];
                                dst_hemi[hk++] += w_hemi * lab[2];
                            }
                        }
                    }
                    acc_z0_top_w_[s] += w_top;
                    z0_top_dirty_[s] = 1;
                    zh_dirty_[s] = 1;
                    if (is_south) acc_z0_south_w_[s] += w_hemi;
                    if (is_north) acc_z0_north_w_[s] += w_hemi;
                } else {
                    // Oblique hemisphere-only update: sample ONLY the 12x18 interior core (59% fewer points!)
                    float* dst_hemi = (is_south ? acc_z0_south_lab_.data() : acc_z0_north_lab_.data()) + s * (12 * 18 * 3);
                    std::size_t hk = 0;
                    for (int ry = 6; ry < 18; ++ry) {
                        for (int rx = 2; rx < 20; ++rx) {
                            const std::size_t k = static_cast<std::size_t>(ry * 22 + rx);
                            float u = 0.0f, v = 0.0f, sb = 0.0f, sg = 0.0f, sr = 0.0f;
                            project_unchecked(sl.z0_xy_cm[k * 2 + 0], sl.z0_xy_cm[k * 2 + 1], 0.0f, u, v);
                            sample_bilinear_bgr(raw_ptr, stride, bpp, swap_rb, u, v, sb, sg, sr);
                            const auto lab = grade_and_to_lab(sb, sg, sr, wb_gain);
                            dst_hemi[hk++] += w_hemi * lab[0];
                            dst_hemi[hk++] += w_hemi * lab[1];
                            dst_hemi[hk++] += w_hemi * lab[2];
                        }
                    }
                    if (is_south) acc_z0_south_w_[s] += w_hemi;
                    if (is_north) acc_z0_north_w_[s] += w_hemi;
                    zh_dirty_[s] = 1;
                }
            }
        }

        if (use_zh) {
            const bool zh_in = project_pt(sl.zh_xy_cm[0], sl.zh_xy_cm[1], -0.50f, u0, v0)
                && project_pt(sl.zh_xy_cm[15 * 2], sl.zh_xy_cm[15 * 2 + 1], -0.50f, u1, v1)
                && project_pt(sl.zh_xy_cm[(16 * 16) * 2], sl.zh_xy_cm[(16 * 16) * 2 + 1], -0.50f, u2, v2)
                && project_pt(sl.zh_xy_cm[(16 * 16 + 15) * 2], sl.zh_xy_cm[(16 * 16 + 15) * 2 + 1], -0.50f, u3, v3);

            if (zh_in) {
                float* dst = acc_zh_lab_.data() + s * (17 * 16 * 3);
                for (std::size_t k = 0; k < 17 * 16; ++k) {
                    float u = 0.0f, v = 0.0f, sb = 0.0f, sg = 0.0f, sr = 0.0f;
                    project_unchecked(sl.zh_xy_cm[k * 2 + 0], sl.zh_xy_cm[k * 2 + 1], -0.50f, u, v);
                    sample_bilinear_bgr(raw_ptr, stride, bpp, swap_rb, u, v, sb, sg, sr);
                    const auto lab = grade_and_to_lab(sb, sg, sr, wb_gain);
                    dst[k * 3 + 0] += w_zh * lab[0];
                    dst[k * 3 + 1] += w_zh * lab[1];
                    dst[k * 3 + 2] += w_zh * lab[2];
                }
                acc_zh_w_[s] += w_zh;
                zh_dirty_[s] = 1;
            }
        }
    }

    // 6. City dot z=0 & 6-sector 3D Station Spire sampling (require elev >= 30 deg for clean spire rays)
    const float Hc = std::abs(C_cm[2]);
    const float w_sp = std::max(0.25f, sin_el);
    const float w_cd = std::pow(sin_el, 5.0f);

    for (std::size_t c = 0; c < cities_.size(); ++c) {
        if (elev_deg >= 44.0f) {
            float u0 = 0.0f, v0 = 0.0f, u1 = 0.0f, v1 = 0.0f, u2 = 0.0f, v2 = 0.0f, u3 = 0.0f, v3 = 0.0f;
            const auto& cd_xy = city_dot_xy_cm_[c];
            const bool dot_in = project_pt(cd_xy[0], cd_xy[1], 0.0f, u0, v0)
                && project_pt(cd_xy[8 * 2], cd_xy[8 * 2 + 1], 0.0f, u1, v1)
                && project_pt(cd_xy[72 * 2], cd_xy[72 * 2 + 1], 0.0f, u2, v2)
                && project_pt(cd_xy[80 * 2], cd_xy[80 * 2 + 1], 0.0f, u3, v3);
            if (dot_in) {
                float* dst = acc_cdot_lab_.data() + c * (81 * 3);
                for (std::size_t k = 0; k < 81; ++k) {
                    float u = 0.0f, v = 0.0f, sb = 0.0f, sg = 0.0f, sr = 0.0f;
                    project_unchecked(cd_xy[k * 2 + 0], cd_xy[k * 2 + 1], 0.0f, u, v);
                    sample_bilinear_bgr(raw_ptr, stride, bpp, swap_rb, u, v, sb, sg, sr);
                    const auto lab = grade_and_to_lab(sb, sg, sr, wb_gain);
                    dst[k * 3 + 0] += w_cd * lab[0];
                    dst[k * 3 + 1] += w_cd * lab[1];
                    dst[k * 3 + 2] += w_cd * lab[2];
                }
                acc_cdot_w_[c] += w_cd;
            }
        }

        if (elev_deg < 30.0f) {
            continue;
        }

        const float cx_cm = cities_[c].x_px / px_per_cm_;
        const float cy_cm = cities_[c].y_px / px_per_cm_;
        float u_test = 0.0f, v_test = 0.0f;
        if (!project_pt(cx_cm, cy_cm, -1.70f, u_test, v_test)) {
            continue;
        }

        std::array<float, kNumSpireOffsets * 3> off_mean_lab{};
        std::array<float, kNumSpireOffsets> off_bg_diff{};
        bool spire_ok = true;

        for (std::size_t oi = 0; oi < kNumSpireOffsets && spire_ok; ++oi) {
            const float X_sp = spire_center_xy_cm_[c][oi * 2 + 0];
            const float Y_sp = spire_center_xy_cm_[c][oi * 2 + 1];

            float acc_L = 0.0f, acc_a = 0.0f, acc_b = 0.0f, acc_bgd = 0.0f;
            for (std::size_t hi = 0; hi < 3; ++hi) {
                const float h_cm = kSpireHeightsCm[hi];
                float sum_b = 0.0f, sum_g = 0.0f, sum_r = 0.0f;
                for (std::size_t pi = 0; pi < 9; ++pi) {
                    const std::size_t flat = oi * 9 + pi;
                    float u = 0.0f, v = 0.0f;
                    if (!project_pt(spire_sub_xy_cm_[c][flat * 2 + 0], spire_sub_xy_cm_[c][flat * 2 + 1], -h_cm, u, v)) {
                        spire_ok = false;
                        break;
                    }
                    float sb = 0.0f, sg = 0.0f, sr = 0.0f;
                    sample_bilinear_bgr(raw_ptr, stride, bpp, swap_rb, u, v, sb, sg, sr);
                    sum_b += sb; sum_g += sg; sum_r += sr;
                }
                if (!spire_ok) break;
                const auto h_lab = grade_and_to_lab(sum_b * (1.0f / 9.0f), sum_g * (1.0f / 9.0f), sum_r * (1.0f / 9.0f), wb_gain);
                acc_L += h_lab[0]; acc_a += h_lab[1]; acc_b += h_lab[2];

                // Exact 3D ray-board background Lab lookup on half-res reference map
                const float scale = h_cm / std::max(Hc - h_cm, 1.0f);
                const int x_half = static_cast<int>(std::lround(((X_sp + scale * (X_sp - C_cm[0])) * px_per_cm_) * 0.5f));
                const int y_half = static_cast<int>(std::lround(((Y_sp + scale * (Y_sp - C_cm[1])) * px_per_cm_) * 0.5f));
                float bgL = 145.0f, bga = 142.0f, bgb = 165.0f;  // Off-board wood table Lab
                if (x_half >= 0 && x_half < static_cast<int>(ref_half_w_) &&
                    y_half >= 0 && y_half < static_cast<int>(ref_half_h_)) {
                    const std::size_t r_off = (static_cast<std::size_t>(y_half) * ref_half_w_ + static_cast<std::size_t>(x_half)) * 3;
                    bgL = static_cast<float>(ref_half_lab_[r_off + 0]);
                    bga = static_cast<float>(ref_half_lab_[r_off + 1]);
                    bgb = static_cast<float>(ref_half_lab_[r_off + 2]);
                }
                const float d0 = h_lab[0] - bgL, d1 = h_lab[1] - bga, d2 = h_lab[2] - bgb;
                acc_bgd += std::sqrt(d0 * d0 + d1 * d1 + d2 * d2);
            }
            off_mean_lab[oi * 3 + 0] = acc_L * (1.0f / 3.0f);
            off_mean_lab[oi * 3 + 1] = acc_a * (1.0f / 3.0f);
            off_mean_lab[oi * 3 + 2] = acc_b * (1.0f / 3.0f);
            off_bg_diff[oi] = acc_bgd * (1.0f / 3.0f);
        }

        if (spire_ok) {
            const float laz = std::atan2(C_cm[1] - cy_cm, C_cm[0] - cx_cm) * (180.0f / std::numbers::pi_v<float>);
            int bin = static_cast<int>(std::floor((laz + 180.0f) / 60.0f)) % 6;
            if (bin < 0) bin += 6;
            const std::size_t cb = c * kNumAzBins + static_cast<std::size_t>(bin);
            float* dst_l = acc_spire_lab_.data() + cb * (kNumSpireOffsets * 3);
            float* dst_b = acc_spire_bg_.data() + cb * kNumSpireOffsets;
            for (std::size_t i = 0; i < kNumSpireOffsets * 3; ++i) dst_l[i] += w_sp * off_mean_lab[i];
            for (std::size_t i = 0; i < kNumSpireOffsets; ++i) dst_b[i] += w_sp * off_bg_diff[i];
            acc_spire_w_[cb] += w_sp;
        }
    }

    keyframes_.push_back(AcceptedView{C_cm, look_xy_cm, elev_deg, azim_deg, newly_covered_slots});
    update_inference_cache();

    auto st = make_status(FrameDecision::AcceptedKeyframe);
    st.sharpness_score = sharpness;
    st.elevation_deg = elev_deg;
    st.azimuth_deg = azim_deg;
    return st;
}

void Engine::update_inference_cache() {
    const std::size_t ns = slots_.size();
    const std::size_t nc = cities_.size();
    const std::size_t nr = routes_.size();

    // 1. Per-slot micro-aligned (+-4px) z=0 Lab diff & luminance NCC (recomputed ONLY for slots updated this frame!)
    for (std::size_t s = 0; s < ns; ++s) {
        if (z0_top_dirty_[s] == 0) continue;
        z0_top_dirty_[s] = 0;
        const float wz = acc_z0_top_w_[s];
        if (wz <= 1e-5f) continue;
        const float inv_w = 1.0f / wz;
        const float* src = acc_z0_top_lab_.data() + s * (24 * 22 * 3);
        const auto& sl = slots_[s];

        float best_d = 999.0f;
        float best_n = -1.0f;
        for (int r_off : {0, 2, 4, 6, 8}) {
            float sum_d = 0.0f;
            std::size_t ck = 0;
            for (int ry = 3; ry < 13; ++ry) {
                for (int rx = 2; rx < 20; ++rx) {
                    const std::size_t si = (static_cast<std::size_t>(r_off + ry) * 22 + static_cast<std::size_t>(rx)) * 3;
                    const float dL = (src[si + 0] * inv_w - sl.ref_core_lab[ck]) * 0.72f;
                    const float da = (src[si + 1] * inv_w - sl.ref_core_lab[ck + 1]) * 1.35f;
                    const float db = (src[si + 2] * inv_w - sl.ref_core_lab[ck + 2]) * 1.35f;
                    ck += 3;
                    sum_d += std::sqrt(dL * dL + da * da + db * db);
                }
            }
            best_d = std::min(best_d, sum_d * (1.0f / 180.0f));

            float sum_oL = 0.0f;
            std::array<float, 16 * 22> oL{};
            for (int ry = 0; ry < 16; ++ry) {
                for (int rx = 0; rx < 22; ++rx) {
                    const float val = src[(static_cast<std::size_t>(r_off + ry) * 22 + static_cast<std::size_t>(rx)) * 3] * inv_w;
                    oL[static_cast<std::size_t>(ry * 22 + rx)] = val;
                    sum_oL += val;
                }
            }
            const float mean_oL = sum_oL * (1.0f / 352.0f);
            float dot = 0.0f, norm_sq = 0.0f;
            for (std::size_t i = 0; i < 352; ++i) {
                const float zm = oL[i] - mean_oL;
                dot += zm * sl.ref_L_unit[i];
                norm_sq += zm * zm;
            }
            const float ncc = dot / (std::sqrt(norm_sq) + 1e-6f);
            best_n = std::max(best_n, ncc);
        }
        cached_min_z0_diff_[s] = best_d;
        cached_max_ncc_[s] = best_n;
    }

    auto make_proto_c = [](const std::array<std::array<float, 3>, 5>& pr) noexcept -> std::array<float, 4> {
        std::array<float, 4> pc{};
        for (std::size_t i = 0; i < 4; ++i) {
            const float da = pr[i][1] - 128.0f;
            const float db = pr[i][2] - 128.0f;
            pc[i] = std::sqrt(da * da + db * db);
        }
        return pc;
    };

    // 2. Online refinement of 5 player plastic CIE Lab prototypes from clearly occupied gray slots
    auto protos = kInitialPlasticLab;
    const auto init_pc = make_proto_c(protos);
    std::array<std::array<float, 128>, 5> bL{}, ba{}, bb{};
    std::array<std::size_t, 5> b_cnt{0, 0, 0, 0, 0};
    std::array<float, 40> lL{}, la{}, lb{}, rL{}, ra{}, rb{};

    for (std::size_t s = 0; s < ns; ++s) {
        if (routes_[slots_[s].route_idx].track_color != TrackColor::Gray) continue;
        if (acc_zh_w_[s] <= 1e-5f || cached_max_ncc_[s] >= 0.35f || cached_min_z0_diff_[s] <= 24.0f) continue;

        const float inv_w = 1.0f / acc_zh_w_[s];
        const float* zh = acc_zh_lab_.data() + s * (17 * 16 * 3);
        std::size_t lk = 0, rk = 0;
        for (int ry = 6; ry < 11; ++ry) {
            for (int rx = 0; rx < 16; ++rx) {
                const std::size_t idx = (static_cast<std::size_t>(ry) * 16 + static_cast<std::size_t>(rx)) * 3;
                if (rx < 8) {
                    lL[lk] = zh[idx + 0] * inv_w;
                    la[lk] = zh[idx + 1] * inv_w;
                    lb[lk] = zh[idx + 2] * inv_w;
                    ++lk;
                } else {
                    rL[rk] = zh[idx + 0] * inv_w;
                    ra[rk] = zh[idx + 1] * inv_w;
                    rb[rk] = zh[idx + 2] * inv_w;
                    ++rk;
                }
            }
        }
        sort40(lL); sort40(la); sort40(lb);
        sort40(rL); sort40(ra); sort40(rb);
        const std::array<float, 3> med = {
            median_of_two_sorted40(lL, rL),
            median_of_two_sorted40(la, ra),
            median_of_two_sorted40(lb, rb),
        };
        const auto d5 = plastic_color_distances(med, protos, init_pc);
        const auto min_it = std::min_element(d5.begin(), d5.end());
        if (*min_it < 28.0f) {
            const std::size_t ci = static_cast<std::size_t>(std::distance(d5.begin(), min_it));
            const std::size_t idx = b_cnt[ci];
            if (idx < 128) {
                bL[ci][idx] = med[0];
                ba[ci][idx] = med[1];
                bb[ci][idx] = med[2];
                b_cnt[ci] = idx + 1;
            }
        }
    }
    for (std::size_t ci = 0; ci < 5; ++ci) {
        if (b_cnt[ci] >= 4) {
            protos[ci][0] = 0.75f * fast_median(std::span<float>(bL[ci].data(), b_cnt[ci])) + 0.25f * protos[ci][0];
            protos[ci][1] = 0.75f * fast_median(std::span<float>(ba[ci].data(), b_cnt[ci])) + 0.25f * protos[ci][1];
            protos[ci][2] = 0.75f * fast_median(std::span<float>(bb[ci].data(), b_cnt[ci])) + 0.25f * protos[ci][2];
        }
    }

    float max_proto_shift = has_valid_protos_ ? 0.0f : 999.0f;
    if (has_valid_protos_) {
        for (std::size_t ci = 0; ci < 5; ++ci) {
            for (std::size_t ch = 0; ch < 3; ++ch) {
                max_proto_shift = std::max(max_proto_shift, std::abs(protos[ci][ch] - plastic_protos_[ci][ch]));
            }
        }
    }
    plastic_protos_ = protos;
    has_valid_protos_ = true;
    const bool recompute_all_slots = (max_proto_shift > 1.25f);
    const auto proto_c = make_proto_c(protos);

    // 3. 3D Multi-Azimuth Spire Station Detection across all 47 cities
    for (std::size_t c = 0; c < nc; ++c) {
        float dot_d = 65.0f;
        if (acc_cdot_w_[c] > 1e-5f) {
            const float inv_w = 1.0f / acc_cdot_w_[c];
            const float* cd = acc_cdot_lab_.data() + c * (81 * 3);
            const auto& ref_cd = cities_[c].ref_dot_lab;
            float max_d_sq = 0.0f;
            for (std::size_t k = 0; k < 81; ++k) {
                const float d0 = cd[k * 3 + 0] * inv_w - ref_cd[k * 3 + 0];
                const float d1 = cd[k * 3 + 1] * inv_w - ref_cd[k * 3 + 1];
                const float d2 = cd[k * 3 + 2] * inv_w - ref_cd[k * 3 + 2];
                max_d_sq = std::max(max_d_sq, d0 * d0 + d1 * d1 + d2 * d2);
            }
            dot_d = std::sqrt(max_d_sq);
        }

        std::array<std::size_t, 6> active_bins{};
        std::size_t nb = 0;
        for (std::size_t b = 0; b < kNumAzBins; ++b) {
            if (acc_spire_w_[c * kNumAzBins + b] > 0.1f) {
                active_bins[nb++] = b;
            }
        }

        StationPrediction sp;
        sp.city_id = cities_[c].id;
        sp.dot_diff = dot_d;
        sp.azimuth_sectors = static_cast<std::uint32_t>(nb);

        if (nb >= 2) {
            float best_score = -1e9f;
            std::size_t best_col = 0;
            float best_min_bg = 0.0f;

            for (std::size_t oi = 0; oi < kNumSpireOffsets; ++oi) {
                std::array<std::array<float, 3>, 6> sec_labs{};
                float min_bg = 1e9f;
                for (std::size_t bi = 0; bi < nb; ++bi) {
                    const std::size_t cb = c * kNumAzBins + active_bins[bi];
                    const float inv_w = 1.0f / acc_spire_w_[cb];
                    const float* sl = acc_spire_lab_.data() + (cb * kNumSpireOffsets + oi) * 3;
                    sec_labs[bi] = {sl[0] * inv_w, sl[1] * inv_w, sl[2] * inv_w};
                    min_bg = std::min(min_bg, acc_spire_bg_[cb * kNumSpireOffsets + oi] * inv_w);
                }

                float max_cross_sq = 0.0f;
                for (std::size_t i = 0; i < nb; ++i) {
                    for (std::size_t j = i + 1; j < nb; ++j) {
                        const float d0 = sec_labs[i][0] - sec_labs[j][0];
                        const float d1 = sec_labs[i][1] - sec_labs[j][1];
                        const float d2 = sec_labs[i][2] - sec_labs[j][2];
                        max_cross_sq = std::max(max_cross_sq, d0 * d0 + d1 * d1 + d2 * d2);
                    }
                }
                const float max_cross = std::sqrt(max_cross_sq);

                std::array<float, 5> worst_cd{0, 0, 0, 0, 0};
                std::array<float, 5> sum_cd{0, 0, 0, 0, 0};
                for (std::size_t bi = 0; bi < nb; ++bi) {
                    const auto cd5 = plastic_color_distances(sec_labs[bi], protos, proto_c);
                    for (std::size_t col = 0; col < 5; ++col) {
                        worst_cd[col] = std::max(worst_cd[col], cd5[col]);
                        sum_cd[col] += cd5[col];
                    }
                }

                const float bg_bonus = std::min(min_bg, 36.0f) - 22.0f;
                for (std::size_t col = 0; col < 5; ++col) {
                    const float mean_cd = sum_cd[col] / static_cast<float>(nb);
                    const float sc = 48.0f + 0.75f * bg_bonus - 0.90f * worst_cd[col] - 0.45f * mean_cd - 0.60f * max_cross;
                    if (sc > best_score) {
                        best_score = sc;
                        best_col = col;
                        best_min_bg = min_bg;
                    }
                }
            }

            sp.spire_score = best_score;
            if (best_score > 34.0f && dot_d > 55.0f && best_min_bg > 18.0f) {
                sp.has_station = true;
                sp.color = static_cast<PlayerColor>(best_col + 1);
            }
        }
        cached_stations_[c] = std::move(sp);
    }

    // 4. Slot & Route Classification across all 300 slots and 101 routes (Zero Heap Allocations!)
    for (std::size_t s = 0; s < ns; ++s) {
        scratch_slot_w_[s] = 1.0f;
        if (acc_zh_w_[s] <= 1e-5f) continue;

        // Down-weight slots within 28px of detected stations
        for (std::size_t c = 0; c < nc; ++c) {
            if (cached_stations_[c].has_station) {
                const float dx = slots_[s].x_px - cities_[c].x_px;
                const float dy = slots_[s].y_px - cities_[c].y_px;
                if (dx * dx + dy * dy < 28.0f * 28.0f) {
                    scratch_slot_w_[s] = 0.35f;
                    break;
                }
            }
        }

        if (!recompute_all_slots && zh_dirty_[s] == 0) {
            continue;
        }
        zh_dirty_[s] = 0;

        float par_z0 = 18.0f;
        if (acc_z0_south_w_[s] > 0.1f && acc_z0_north_w_[s] > 0.1f) {
            const float isw = 1.0f / acc_z0_south_w_[s];
            const float inw = 1.0f / acc_z0_north_w_[s];
            const float* sp = acc_z0_south_lab_.data() + s * (12 * 18 * 3);
            const float* np = acc_z0_north_lab_.data() + s * (12 * 18 * 3);
            float psum = 0.0f;
            for (std::size_t k = 0; k < 12 * 18; ++k) {
                const float d0 = sp[k * 3 + 0] * isw - np[k * 3 + 0] * inw;
                const float d1 = sp[k * 3 + 1] * isw - np[k * 3 + 1] * inw;
                const float d2 = sp[k * 3 + 2] * isw - np[k * 3 + 2] * inw;
                psum += std::sqrt(d0 * d0 + d1 * d1 + d2 * d2);
            }
            par_z0 = psum * (1.0f / 216.0f);
        }

        const float inv_zh = 1.0f / acc_zh_w_[s];
        const float* zh = acc_zh_lab_.data() + s * (17 * 16 * 3);

        float best_fit = 1e9f;
        float best_min_d = 50.0f;
        std::array<float, 5> min_q = {1e9f, 1e9f, 1e9f, 1e9f, 1e9f};

        for (std::size_t si = 0; si < 9; ++si) {
            if (!slots_[s].allowed_shifts[si]) continue;
            const int r0 = kShiftRowStarts[si];
            std::size_t lk = 0, rk = 0;
            float sum0 = 0, sum1 = 0, sum2 = 0, sq0 = 0, sq1 = 0, sq2 = 0;

            for (int ry = r0; ry < r0 + 5; ++ry) {
                for (int rx = 0; rx < 16; ++rx) {
                    const std::size_t idx = (static_cast<std::size_t>(ry) * 16 + static_cast<std::size_t>(rx)) * 3;
                    const float v0 = zh[idx + 0] * inv_zh;
                    const float v1 = zh[idx + 1] * inv_zh;
                    const float v2 = zh[idx + 2] * inv_zh;
                    if (rx < 8) {
                        lL[lk] = v0; la[lk] = v1; lb[lk] = v2; ++lk;
                    } else {
                        rL[rk] = v0; ra[rk] = v1; rb[rk] = v2; ++rk;
                    }
                    sum0 += v0; sum1 += v1; sum2 += v2;
                    sq0 += v0 * v0; sq1 += v1 * v1; sq2 += v2 * v2;
                }
            }

            const float std0 = std::sqrt(std::max(0.0f, sq0 * (1.0f / 80.0f) - (sum0 * (1.0f / 80.0f)) * (sum0 * (1.0f / 80.0f))));
            const float std1 = std::sqrt(std::max(0.0f, sq1 * (1.0f / 80.0f) - (sum1 * (1.0f / 80.0f)) * (sum1 * (1.0f / 80.0f))));
            const float std2 = std::sqrt(std::max(0.0f, sq2 * (1.0f / 80.0f) - (sum2 * (1.0f / 80.0f)) * (sum2 * (1.0f / 80.0f))));
            const float agg_std = (std0 + std1 + std2) * (1.0f / 3.0f);

            sort40(lL); sort40(la); sort40(lb);
            sort40(rL); sort40(ra); sort40(rb);

            const std::array<float, 3> med_left  = {0.5f * (lL[19] + lL[20]), 0.5f * (la[19] + la[20]), 0.5f * (lb[19] + lb[20])};
            const std::array<float, 3> med_right = {0.5f * (rL[19] + rL[20]), 0.5f * (ra[19] + ra[20]), 0.5f * (rb[19] + rb[20])};
            const std::array<float, 3> med_full  = {
                median_of_two_sorted40(lL, rL),
                median_of_two_sorted40(la, ra),
                median_of_two_sorted40(lb, rb),
            };

            const auto df = plastic_color_distances(med_full, protos, proto_c);
            const auto dl = plastic_color_distances(med_left, protos, proto_c);
            const auto dr = plastic_color_distances(med_right, protos, proto_c);

            const float min_d = *std::min_element(df.begin(), df.end());
            const float abs_sh = std::abs(kLateralShiftsPx[si]);
            const float fit = min_d + 0.30f * agg_std + 0.14f * abs_sh;
            if (fit < best_fit) {
                best_fit = fit;
                best_min_d = min_d;
            }

            const float sh_pen = 0.08f * abs_sh;
            for (std::size_t col = 0; col < 5; ++col) {
                const float best_d_col = std::min({df[col], dl[col] + 1.5f, dr[col] + 1.5f}) + sh_pen;
                min_q[col] = std::min(min_q[col], best_d_col);
            }
        }

        std::array<float, 5> best_ll{};
        for (std::size_t col = 0; col < 5; ++col) {
            const float q = min_q[col] * (1.0f / 14.0f);
            best_ll[col] = -12.0f * std::log1p(q * q);
        }

        const float par_term = std::clamp((par_z0 - 18.0f) * 0.35f, -4.0f, 7.0f);
        scratch_slot_min_d_[s] = best_min_d;
        scratch_slot_occ_[s] = (cached_min_z0_diff_[s] - 22.5f) * 1.15f
                             + (0.72f - cached_max_ncc_[s]) * 38.0f
                             + (20.0f - best_min_d) * 0.60f
                             + par_term;
        scratch_slot_ll_[s] = best_ll;
    }

    // Pool routes + enforce Double-Route Same-Color Exclusivity (stack-allocated occ_w up to max route length 8)
    for (std::size_t r = 0; r < nr; ++r) {
        const auto& rt = routes_[r];
        const std::uint32_t s0 = rt.slot_begin;
        const std::uint32_t L = rt.slot_count;

        std::array<std::pair<float, float>, 12> occ_w{};
        std::uint32_t clearly_empty = 0;
        std::array<float, 5> col_sum{0, 0, 0, 0, 0};
        float w_sum = 0.0f;

        for (std::uint32_t k = 0; k < L; ++k) {
            const std::size_t si = s0 + k;
            occ_w[k] = {scratch_slot_occ_[si], scratch_slot_w_[si]};
            const bool is_bare = (scratch_slot_occ_[si] < -14.0f)
                && (cached_max_ncc_[si] > 0.65f || (cached_min_z0_diff_[si] < 18.5f && scratch_slot_min_d_[si] > 30.0f));
            if (is_bare) {
                ++clearly_empty;
            }
            for (std::size_t c = 0; c < 5; ++c) {
                col_sum[c] += scratch_slot_w_[si] * scratch_slot_ll_[si][c];
            }
            w_sum += scratch_slot_w_[si];
        }
        std::sort(occ_w.begin(), occ_w.begin() + L, [](const auto& a, const auto& b) { return a.first < b.first; });

        float r_occ = 0.0f;
        if (L >= 4) {
            float num = 0.0f, den = 0.0f;
            for (std::uint32_t k = 1; k + 1 < L; ++k) {
                num += occ_w[k].first * occ_w[k].second;
                den += occ_w[k].second;
            }
            r_occ = num / std::max(den, 1e-5f);
        } else if (L == 3) {
            r_occ = occ_w[1].first;
        } else {
            r_occ = (L == 2)
                ? ((occ_w[0].first * occ_w[0].second + occ_w[1].first * occ_w[1].second) / std::max(w_sum, 1e-5f))
                : occ_w[0].first;
        }

        std::array<float, 5> cs{};
        for (std::size_t c = 0; c < 5; ++c) {
            cs[c] = col_sum[c] / std::max(w_sum, 1e-5f);
        }
        scratch_route_ll_[r] = cs;

        const auto max_it = std::max_element(cs.begin(), cs.end());
        const std::size_t best_c = static_cast<std::size_t>(std::distance(cs.begin(), max_it));
        auto sorted_cs = cs;
        std::sort(sorted_cs.begin(), sorted_cs.end(), std::greater<float>());
        const float margin = sorted_cs[0] - sorted_cs[1];

        const bool maj_occ = (static_cast<float>(clearly_empty) < static_cast<float>(L) * 0.5f);
        const bool is_occ = maj_occ && (r_occ > 0.0f) && (cs[best_c] > -18.0f);

        const float conf_occ = 1.0f / (1.0f + std::exp(-std::abs(r_occ) / 4.5f));
        const float conf_col = 1.0f / (1.0f + std::exp(-margin / 2.5f));

        RoutePrediction rp;
        rp.route_id = rt.id;
        rp.city_a = cities_[static_cast<std::size_t>(rt.city_a)].id;
        rp.city_b = cities_[static_cast<std::size_t>(rt.city_b)].id;
        rp.length = rt.length;
        rp.points = rt.points;
        rp.occupied = is_occ;
        rp.color = is_occ ? static_cast<PlayerColor>(best_c + 1) : PlayerColor::None;
        rp.occupancy_score = r_occ;
        rp.confidence = conf_occ * (is_occ ? conf_col : 1.0f);
        cached_routes_[r] = std::move(rp);
    }

    // Double-route exclusivity
    for (std::size_t r = 0; r < nr; ++r) {
        const int p = routes_[r].partner_route;
        if (p > static_cast<int>(r)) {
            auto& r1 = cached_routes_[r];
            auto& r2 = cached_routes_[static_cast<std::size_t>(p)];
            if (r1.occupied && r2.occupied && r1.color == r2.color) {
                float best_ll = -1e9f;
                std::size_t bc1 = 0, bc2 = 1;
                for (std::size_t c1 = 0; c1 < 5; ++c1) {
                    for (std::size_t c2 = 0; c2 < 5; ++c2) {
                        if (c1 == c2) continue;
                        const float ll = scratch_route_ll_[r][c1] + scratch_route_ll_[static_cast<std::size_t>(p)][c2];
                        if (ll > best_ll) {
                            best_ll = ll;
                            bc1 = c1;
                            bc2 = c2;
                        }
                    }
                }
                r1.color = static_cast<PlayerColor>(bc1 + 1);
                r2.color = static_cast<PlayerColor>(bc2 + 1);
            }
        }
    }

    // Update temporal stability streaks
    for (std::size_t r = 0; r < nr; ++r) {
        if (cached_routes_[r].color == prev_route_colors_[r]) {
            route_stable_streak_[r] = static_cast<std::uint8_t>(std::min<int>(255, route_stable_streak_[r] + 1));
        } else {
            prev_route_colors_[r] = cached_routes_[r].color;
            route_stable_streak_[r] = 1;
        }
    }
}

std::int32_t Engine::compute_longest_path(PlayerColor color, const std::vector<RoutePrediction>& rpreds) const {
    struct Edge {
        int to;
        int len;
        int id;
    };
    std::vector<std::vector<Edge>> adj(cities_.size());
    int edge_cnt = 0;
    for (std::size_t r = 0; r < routes_.size(); ++r) {
        if (rpreds[r].occupied && rpreds[r].color == color) {
            const int u = routes_[r].city_a;
            const int v = routes_[r].city_b;
            adj[static_cast<std::size_t>(u)].push_back({v, routes_[r].length, edge_cnt});
            adj[static_cast<std::size_t>(v)].push_back({u, routes_[r].length, edge_cnt});
            ++edge_cnt;
        }
    }
    if (edge_cnt == 0) return 0;

    std::int32_t best = 0;
    std::uint64_t used_mask = 0;

    auto dfs = [&](auto&& self, int u, std::int32_t cur_len) -> void {
        if (cur_len > best) best = cur_len;
        for (const auto& e : adj[static_cast<std::size_t>(u)]) {
            const std::uint64_t bit = (1ULL << e.id);
            if ((used_mask & bit) == 0ULL) {
                used_mask |= bit;
                self(self, e.to, cur_len + e.len);
                used_mask &= ~bit;
            }
        }
    };

    for (std::size_t c = 0; c < cities_.size(); ++c) {
        if (!adj[c].empty()) {
            dfs(dfs, static_cast<int>(c), 0);
        }
    }
    return best;
}

TicketMatch Engine::match_ticket_ocr(std::string_view raw_ocr_text) const {
    TicketMatch out{};
    if (tickets_.empty() || raw_ocr_text.empty()) {
        return out;
    }

    // 1. Fold UTF-8 European diacritics (Á, Ü, Ø, Ş, etc.) to uppercase ASCII & extract word + point tokens
    std::vector<std::string> words;
    std::vector<int> numbers;
    std::string cur_w;
    int cur_num = -1;

    auto flush_word = [&]() {
        if (cur_w.size() >= 3) {
            // Normalize 1901 physical card & serif OCR spelling aliases
            if (cur_w == "ZAGRAB") cur_w = "ZAGREB";
            else if (cur_w == "ANCORA") cur_w = "ANGORA";
            else if (cur_w == "DANZIC") cur_w = "DANZIG";
            else if (cur_w == "CONSTANTINOPEL") cur_w = "CONSTANTINOPLE";
            else if (cur_w == "PETROCRAD") cur_w = "PETROGRAD";
            else if (cur_w == "MOSCOW" || cur_w == "MOSKOW") cur_w = "MOSKVA";
            else if (cur_w == "LISBON") cur_w = "LISBOA";
            else if (cur_w == "MUNICH") cur_w = "MUNCHEN";
            else if (cur_w == "VIENNA") cur_w = "WIEN";
            else if (cur_w == "COPENHAGEN") cur_w = "KOBENHAVN";
            else if (cur_w == "ATHENS") cur_w = "ATHINA";
            else if (cur_w == "ROME") cur_w = "ROMA";
            else if (cur_w == "VENICE") cur_w = "VENEZIA";
            else if (cur_w == "WARSAW") cur_w = "WARSZAWA";
            else if (cur_w == "BUCHAREST") cur_w = "BUCURESTI";
            else if (cur_w == "KIEV") cur_w = "KYIV";
            words.push_back(cur_w);
        }
        cur_w.clear();
    };
    auto flush_num = [&]() {
        if (cur_num >= 5 && cur_num <= 25) {
            numbers.push_back(cur_num);
        }
        cur_num = -1;
    };

    for (std::size_t i = 0; i < raw_ocr_text.size(); ++i) {
        const auto b0 = static_cast<unsigned char>(raw_ocr_text[i]);
        if (b0 < 0x80U) {
            if ((b0 >= 'A' && b0 <= 'Z') || (b0 >= 'a' && b0 <= 'z')) {
                flush_num();
                const char up = (b0 >= 'a') ? static_cast<char>(b0 - 'a' + 'A') : static_cast<char>(b0);
                cur_w.push_back(up);
            } else if (b0 >= '0' && b0 <= '9') {
                flush_word();
                cur_num = (cur_num < 0) ? (b0 - '0') : (cur_num * 10 + (b0 - '0'));
            } else {
                flush_word();
                flush_num();
            }
        } else if (b0 == 0xC3U && i + 1 < raw_ocr_text.size()) {
            flush_num();
            const auto b1 = static_cast<unsigned char>(raw_ocr_text[++i]);
            const unsigned char lo = b1 & 0xDFU;  // map lowercase 0xA0..0xBF -> 0x80..0x9F
            if (lo >= 0x80U && lo <= 0x85U) cur_w.push_back('A');
            else if (lo == 0x87U) cur_w.push_back('C');
            else if (lo >= 0x88U && lo <= 0x8BU) cur_w.push_back('E');
            else if (lo >= 0x8CU && lo <= 0x8FU) cur_w.push_back('I');
            else if (lo == 0x91U) cur_w.push_back('N');
            else if ((lo >= 0x92U && lo <= 0x96U) || lo == 0x98U) cur_w.push_back('O');
            else if (lo >= 0x99U && lo <= 0x9CU) cur_w.push_back('U');
            else if (lo == 0x9DU || b1 == 0xBFU) cur_w.push_back('Y');
        } else if ((b0 == 0xC4U || b0 == 0xC5U) && i + 1 < raw_ocr_text.size()) {
            flush_num();
            const auto b1 = static_cast<unsigned char>(raw_ocr_text[++i]);
            if (b0 == 0xC4U) {
                if (b1 <= 0x85U) cur_w.push_back('A');
                else if (b1 >= 0x86U && b1 <= 0x8DU) cur_w.push_back('C');
                else if (b1 >= 0x8EU && b1 <= 0x91U) cur_w.push_back('D');
                else if (b1 >= 0x92U && b1 <= 0x9BU) cur_w.push_back('E');
                else if (b1 >= 0x9CU && b1 <= 0xA3U) cur_w.push_back('G');
                else if (b1 >= 0xA8U && b1 <= 0xB1U) cur_w.push_back('I');
            } else {
                if (b1 == 0x81U || b1 == 0x82U) cur_w.push_back('L');
                else if (b1 >= 0x83U && b1 <= 0x88U) cur_w.push_back('N');
                else if (b1 >= 0x9AU && b1 <= 0xA1U) cur_w.push_back('S');
                else if (b1 >= 0xA2U && b1 <= 0xA5U) cur_w.push_back('T');
                else if (b1 >= 0xB9U && b1 <= 0xBEU) cur_w.push_back('Z');
            }
        } else {
            flush_word();
            flush_num();
        }
    }
    flush_word();
    flush_num();

    if (words.size() < 2) {
        return out;
    }

    auto edit_similarity = [](std::string_view a, std::string_view b) noexcept -> float {
        const std::size_t m = a.size();
        const std::size_t n = b.size();
        if (m == 0 || n == 0 || m > 24 || n > 24) return 0.0f;
        std::array<int, 25> dp{};
        for (std::size_t j = 0; j <= n; ++j) dp[j] = static_cast<int>(j);
        for (std::size_t i = 1; i <= m; ++i) {
            int prev = dp[0];
            dp[0] = static_cast<int>(i);
            for (std::size_t j = 1; j <= n; ++j) {
                const int tmp = dp[j];
                const int cost = (a[i - 1] == b[j - 1]) ? 0 : 1;
                dp[j] = std::min({dp[j] + 1, dp[j - 1] + 1, prev + cost});
                prev = tmp;
            }
        }
        const float max_l = static_cast<float>(std::max(m, n));
        return 1.0f - static_cast<float>(dp[n]) / max_l;
    };

    // Precompute similarity matrix (words x 47 cities)
    const std::size_t nw = std::min<std::size_t>(words.size(), 16);
    const std::size_t nc = city_names_upper_.size();
    std::vector<float> sim_mat(nw * nc, 0.0f);
    for (std::size_t wi = 0; wi < nw; ++wi) {
        for (std::size_t ci = 0; ci < nc; ++ci) {
            sim_mat[wi * nc + ci] = edit_similarity(words[wi], city_names_upper_[ci]);
        }
    }

    float best_total = -1.0f;
    const TicketSpec* best_tk = nullptr;

    for (const auto& tk : tickets_) {
        const auto ca = static_cast<std::size_t>(tk.city_a);
        const auto cb = static_cast<std::size_t>(tk.city_b);
        float best_pair_sim = -1.0f;
        for (std::size_t w1 = 0; w1 < nw; ++w1) {
            const float s1 = sim_mat[w1 * nc + ca];
            if (s1 < 0.64f) continue;
            for (std::size_t w2 = 0; w2 < nw; ++w2) {
                if (w1 == w2) continue;
                const float s2 = sim_mat[w2 * nc + cb];
                if (s2 < 0.64f) continue;
                best_pair_sim = std::max(best_pair_sim, 0.5f * (s1 + s2));
            }
        }
        if (best_pair_sim < 0.0f) continue;

        float bonus = 0.0f;
        if (!numbers.empty()) {
            const bool exact_pts = (std::find(numbers.begin(), numbers.end(), tk.points) != numbers.end());
            bonus = exact_pts ? 0.12f : -0.06f;
        }
        const float sc = best_pair_sim + bonus;
        if (sc > best_total) {
            best_total = sc;
            best_tk = &tk;
        }
    }

    if (best_tk != nullptr && best_total >= 0.72f) {
        out.ticket_index = static_cast<std::int32_t>(best_tk->index);
        out.ticket_id = best_tk->id;
        out.city_a = cities_[static_cast<std::size_t>(best_tk->city_a)].id;
        out.city_b = cities_[static_cast<std::size_t>(best_tk->city_b)].id;
        out.points = best_tk->points;
        out.is_long_route = best_tk->is_long_route;
        out.confidence = std::clamp(best_total, 0.0f, 1.0f);
    }
    return out;
}

GameResult Engine::compute_result() const {
    GameResult res;
    res.stations = cached_stations_;
    res.routes = cached_routes_;

    const std::size_t nc = cities_.size();
    auto uf_find = [](std::array<int, 64>& p, int x) noexcept -> int {
        while (p[static_cast<std::size_t>(x)] != x) {
            p[static_cast<std::size_t>(x)] = p[static_cast<std::size_t>(p[static_cast<std::size_t>(x)])];
            x = p[static_cast<std::size_t>(x)];
        }
        return x;
    };
    auto uf_unite = [&](std::array<int, 64>& p, int a, int b) noexcept {
        const int ra = uf_find(p, a);
        const int rb = uf_find(p, b);
        if (ra != rb) {
            p[static_cast<std::size_t>(ra)] = rb;
        }
    };

    std::int32_t max_lp = 0;
    for (std::size_t i = 0; i < 5; ++i) {
        const auto pcol = static_cast<PlayerColor>(i + 1);
        auto& ps = res.players[i];
        ps.color = pcol;

        std::array<int, 64> base_uf{};
        for (std::size_t c = 0; c < nc && c < 64; ++c) {
            base_uf[c] = static_cast<int>(c);
        }

        for (std::size_t r = 0; r < cached_routes_.size(); ++r) {
            const auto& rp = cached_routes_[r];
            if (rp.occupied && rp.color == pcol) {
                ps.routes_claimed += 1;
                ps.trains_used += rp.length;
                ps.route_points += rp.points;
                uf_unite(base_uf, routes_[r].city_a, routes_[r].city_b);
            }
        }

        std::vector<int> st_city_idxs;
        for (std::size_t c = 0; c < cached_stations_.size(); ++c) {
            if (cached_stations_[c].has_station && cached_stations_[c].color == pcol) {
                ps.stations_placed.push_back(cached_stations_[c].city_id);
                if (st_city_idxs.size() < 3) {
                    st_city_idxs.push_back(static_cast<int>(c));
                }
            }
        }
        ps.station_points = std::max(0, 3 - static_cast<int>(ps.stations_placed.size())) * 4;
        ps.longest_path_cars = compute_longest_path(pcol, cached_routes_);
        max_lp = std::max(max_lp, ps.longest_path_cars);
        ps.total_board_points = ps.route_points + ps.station_points;

        // Exact Optimal Europe Station Route-Borrowing Solver:
        // Each placed station may borrow at most ONE single incident opponent-claimed route for all held tickets.
        const auto& held = player_tickets_[i];
        if (!held.empty()) {
            std::vector<std::vector<int>> cand_borrows(st_city_idxs.size());
            for (std::size_t sk = 0; sk < st_city_idxs.size(); ++sk) {
                cand_borrows[sk].push_back(-1);  // No borrow option
                const int sc = st_city_idxs[sk];
                for (std::size_t r = 0; r < cached_routes_.size(); ++r) {
                    if (cached_routes_[r].occupied && cached_routes_[r].color != pcol) {
                        if (routes_[r].city_a == sc || routes_[r].city_b == sc) {
                            cand_borrows[sk].push_back(static_cast<int>(r));
                        }
                    }
                }
            }

            std::int32_t best_net_pts = -100000;
            int best_borrows_used = 99;
            std::array<int, 3> cur_choice{-1, -1, -1};
            std::array<int, 3> best_choice{-1, -1, -1};
            std::array<int, 64> best_uf = base_uf;

            auto search_borrows = [&](auto&& self, std::size_t depth) -> void {
                if (depth == st_city_idxs.size()) {
                    auto uf = base_uf;
                    int used = 0;
                    for (std::size_t k = 0; k < depth; ++k) {
                        const int r_idx = cur_choice[k];
                        if (r_idx >= 0) {
                            uf_unite(uf, routes_[static_cast<std::size_t>(r_idx)].city_a, routes_[static_cast<std::size_t>(r_idx)].city_b);
                            ++used;
                        }
                    }
                    std::int32_t net = 0;
                    for (const std::uint32_t ti : held) {
                        const auto& tk = tickets_[ti];
                        const bool ok = (uf_find(uf, tk.city_a) == uf_find(uf, tk.city_b));
                        net += ok ? tk.points : -tk.points;
                    }
                    if (net > best_net_pts || (net == best_net_pts && used < best_borrows_used)) {
                        best_net_pts = net;
                        best_borrows_used = used;
                        best_choice = cur_choice;
                        best_uf = uf;
                    }
                    return;
                }
                for (const int r_idx : cand_borrows[depth]) {
                    cur_choice[depth] = r_idx;
                    self(self, depth + 1);
                }
            };
            search_borrows(search_borrows, 0);

            for (std::size_t sk = 0; sk < st_city_idxs.size(); ++sk) {
                const int r_idx = best_choice[sk];
                if (r_idx >= 0) {
                    const auto& rt = routes_[static_cast<std::size_t>(r_idx)];
                    const int sc = st_city_idxs[sk];
                    const int other_c = (rt.city_a == sc) ? rt.city_b : rt.city_a;
                    ps.station_borrows.push_back(StationBorrow{
                        cities_[static_cast<std::size_t>(sc)].id,
                        rt.id,
                        cached_routes_[static_cast<std::size_t>(r_idx)].color,
                        cities_[static_cast<std::size_t>(other_c)].id,
                    });
                }
            }

            auto direct_uf = base_uf;
            for (const std::uint32_t ti : held) {
                const auto& tk = tickets_[ti];
                const bool direct_ok = (uf_find(direct_uf, tk.city_a) == uf_find(direct_uf, tk.city_b));
                const bool final_ok = (uf_find(best_uf, tk.city_a) == uf_find(best_uf, tk.city_b));
                if (final_ok) {
                    ps.tickets_completed += 1;
                }
                const std::int32_t sp = final_ok ? tk.points : -tk.points;
                ps.ticket_points += sp;
                ps.tickets.push_back(EvaluatedTicket{
                    tk.index,
                    tk.id,
                    cities_[static_cast<std::size_t>(tk.city_a)].id,
                    cities_[static_cast<std::size_t>(tk.city_b)].id,
                    tk.points,
                    tk.is_long_route,
                    final_ok,
                    (!direct_ok && final_ok),
                    sp,
                });
            }
        }
    }

    for (auto& ps : res.players) {
        if (max_lp > 0 && ps.longest_path_cars == max_lp) {
            ps.european_express_bonus = 10;
            ps.total_board_points += 10;
        }
        ps.final_score = ps.total_board_points + ps.ticket_points;
    }

    // Official Europe Rulebook Tie-Breaker Ranking:
    // 1. Highest final_score -> 2. Most tickets_completed -> 3. Fewest stations_placed -> 4. European Express bonus
    std::array<std::size_t, 5> order = {0, 1, 2, 3, 4};
    auto tie_key = [&](std::size_t idx) noexcept {
        const auto& p = res.players[idx];
        return std::tuple<std::int32_t, std::int32_t, std::int32_t, std::int32_t>{
            p.final_score,
            p.tickets_completed,
            -static_cast<std::int32_t>(p.stations_placed.size()),
            p.european_express_bonus,
        };
    };
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return tie_key(a) > tie_key(b); });
    for (std::size_t rk = 0; rk < 5; ++rk) {
        if (rk > 0 && tie_key(order[rk]) == tie_key(order[rk - 1])) {
            res.players[order[rk]].rank = res.players[order[rk - 1]].rank;
        } else {
            res.players[order[rk]].rank = static_cast<std::int32_t>(rk + 1);
        }
    }

    return res;
}

}  // namespace ttr
