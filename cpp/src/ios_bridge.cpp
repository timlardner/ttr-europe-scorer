#include "ttr/ios_bridge.h"
#include "ttr/engine.hpp"

#include <algorithm>
#include <cstring>
#include <format>
#include <memory>
#include <string>

struct TtrEngineHandle {
    ttr::Engine engine;
    std::string last_json;
    std::string catalog_json;

    explicit TtrEngineHandle(ttr::Engine&& e) : engine(std::move(e)) {}
};

extern "C" {

TtrEngineHandle* ttr_engine_create(const char* ttrb_path) {
    if (ttrb_path == nullptr) return nullptr;
    auto loaded = ttr::Engine::load_from_file(ttrb_path);
    if (!loaded.has_value()) {
        return nullptr;
    }
    return new TtrEngineHandle(std::move(*loaded));
}

void ttr_engine_destroy(TtrEngineHandle* handle) {
    delete handle;
}

void ttr_engine_reset(TtrEngineHandle* handle) {
    if (handle != nullptr) {
        handle->engine.reset();
    }
}

TtrScanStatusC ttr_engine_ingest_bgra_frame(
    TtrEngineHandle* handle,
    const uint8_t* bgra_base_addr,
    uint32_t width,
    uint32_t height,
    uint32_t bytes_per_row,
    const float* K_row_major9,
    const float* R_row_major9,
    const float* t_cm3
) {
    TtrScanStatusC out{};
    if (handle == nullptr || bgra_base_addr == nullptr) {
        return out;
    }

    ttr::CameraPose pose{};
    std::copy_n(K_row_major9, 9, pose.K.begin());
    std::copy_n(R_row_major9, 9, pose.R.begin());
    std::copy_n(t_cm3, 3, pose.t.begin());

    const std::size_t total_bytes = static_cast<std::size_t>(bytes_per_row) * height;
    const auto st = handle->engine.ingest_frame(
        std::span<const std::uint8_t>(bgra_base_addr, total_bytes),
        width,
        height,
        bytes_per_row,
        ttr::PixelFormat::BGRA32,
        pose
    );

    out.decision = static_cast<uint8_t>(st.decision);
    out.ready_to_score = st.ready_to_score ? 1U : 0U;
    out.sharpness_score = st.sharpness_score;
    out.elevation_deg = st.elevation_deg;
    out.azimuth_deg = st.azimuth_deg;
    out.process_ms = st.process_ms;
    out.frames_seen = st.frames_seen;
    out.keyframes_fused = st.keyframes_fused;
    out.slot_coverage_pct = st.slot_coverage_pct;
    out.occluded_cities_total = st.occluded_cities_total;
    out.occluded_cities_locked = st.occluded_cities_locked;
    out.route_stability_pct = st.route_stability_pct;

    const std::size_t copy_len = std::min<std::size_t>(st.guidance.size(), sizeof(out.guidance) - 1);
    std::memcpy(out.guidance, st.guidance.data(), copy_len);
    out.guidance[copy_len] = '\0';
    return out;
}

const char* ttr_engine_ticket_catalog_json(TtrEngineHandle* handle) {
    if (handle == nullptr) return "[]";
    if (!handle->catalog_json.empty()) {
        return handle->catalog_json.c_str();
    }
    const auto& cities = handle->engine.cities();
    const auto& tickets = handle->engine.tickets();
    std::string js = "[\n";
    for (std::size_t i = 0; i < tickets.size(); ++i) {
        const auto& tk = tickets[i];
        const auto& ca = cities[static_cast<std::size_t>(tk.city_a)];
        const auto& cb = cities[static_cast<std::size_t>(tk.city_b)];
        js += std::format(
            "  {{\"index\": {}, \"id\": \"{}\", \"city_a\": \"{}\", \"city_b\": \"{}\", "
            "\"points\": {}, \"is_long_route\": {}, \"ax\": {:.1f}, \"ay\": {:.1f}, \"bx\": {:.1f}, \"by\": {:.1f}}}{}\n",
            tk.index, tk.id, ca.id, cb.id, tk.points, tk.is_long_route ? "true" : "false",
            ca.x_px, ca.y_px, cb.x_px, cb.y_px,
            (i + 1 < tickets.size()) ? "," : ""
        );
    }
    js += "]";
    handle->catalog_json = std::move(js);
    return handle->catalog_json.c_str();
}

int32_t ttr_engine_match_ticket_ocr(
    TtrEngineHandle* handle,
    const char* raw_ocr_text,
    float* out_confidence
) {
    if (out_confidence != nullptr) *out_confidence = 0.0f;
    if (handle == nullptr || raw_ocr_text == nullptr) return -1;
    const auto m = handle->engine.match_ticket_ocr(raw_ocr_text);
    if (out_confidence != nullptr) *out_confidence = m.confidence;
    return m.ticket_index;
}

void ttr_engine_set_player_tickets(
    TtrEngineHandle* handle,
    uint8_t player_color,
    const uint32_t* ticket_indices,
    uint32_t count
) {
    if (handle == nullptr || player_color < 1 || player_color > 5) return;
    if (ticket_indices == nullptr || count == 0) {
        handle->engine.set_player_tickets(static_cast<ttr::PlayerColor>(player_color), {});
        return;
    }
    handle->engine.set_player_tickets(
        static_cast<ttr::PlayerColor>(player_color),
        std::span<const std::uint32_t>(ticket_indices, count)
    );
}

void ttr_engine_clear_tickets(TtrEngineHandle* handle) {
    if (handle != nullptr) {
        handle->engine.clear_tickets();
    }
}

const char* ttr_engine_export_json(TtrEngineHandle* handle) {
    if (handle == nullptr) return "{}";
    const auto res = handle->engine.compute_result();

    std::string js = "{\n  \"players\": [\n";
    for (std::size_t i = 0; i < res.players.size(); ++i) {
        const auto& p = res.players[i];
        std::string st_arr = "[";
        for (std::size_t k = 0; k < p.stations_placed.size(); ++k) {
            if (k > 0) st_arr += ", ";
            st_arr += std::format("\"{}\"", p.stations_placed[k]);
        }
        st_arr += "]";

        std::string br_arr = "[";
        for (std::size_t k = 0; k < p.station_borrows.size(); ++k) {
            if (k > 0) br_arr += ", ";
            const auto& b = p.station_borrows[k];
            br_arr += std::format(
                "{{\"station\": \"{}\", \"route_id\": \"{}\", \"from_player\": \"{}\", \"to_city\": \"{}\"}}",
                b.station_city, b.borrowed_route_id, ttr::player_color_name(b.borrowed_from), b.connected_to_city
            );
        }
        br_arr += "]";

        std::string tk_arr = "[";
        for (std::size_t k = 0; k < p.tickets.size(); ++k) {
            if (k > 0) tk_arr += ", ";
            const auto& t = p.tickets[k];
            tk_arr += std::format(
                "{{\"id\": \"{}\", \"city_a\": \"{}\", \"city_b\": \"{}\", \"points\": {}, "
                "\"long\": {}, \"completed\": {}, \"via_station\": {}, \"signed_pts\": {}}}",
                t.ticket_id, t.city_a, t.city_b, t.points,
                t.is_long_route ? "true" : "false",
                t.completed ? "true" : "false",
                t.used_station_borrow ? "true" : "false",
                t.signed_points
            );
        }
        tk_arr += "]";

        js += std::format(
            "    {{\"rank\": {}, \"color\": \"{}\", \"routes\": {}, \"trains_used\": {}, \"stations\": {}, "
            "\"route_pts\": {}, \"station_pts\": {}, \"longest_path\": {}, \"express_bonus\": {}, "
            "\"board_pts\": {}, \"tickets_completed\": {}, \"ticket_pts\": {}, \"final_score\": {}, "
            "\"station_borrows\": {}, \"tickets\": {}}}{}\n",
            p.rank, ttr::player_color_name(p.color), p.routes_claimed, p.trains_used, st_arr,
            p.route_points, p.station_points, p.longest_path_cars, p.european_express_bonus,
            p.total_board_points, p.tickets_completed, p.ticket_points, p.final_score,
            br_arr, tk_arr,
            (i + 1 < res.players.size()) ? "," : ""
        );
    }
    js += "  ]\n}";
    handle->last_json = std::move(js);
    return handle->last_json.c_str();
}

}  // extern "C"
