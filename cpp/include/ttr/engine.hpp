#pragma once

#include <array>
#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ttr {

enum class PlayerColor : std::uint8_t {
    None   = 0,
    Blue   = 1,
    Green  = 2,
    Yellow = 3,
    Red    = 4,
    Black  = 5,
};

[[nodiscard]] constexpr std::string_view player_color_name(PlayerColor c) noexcept {
    switch (c) {
        case PlayerColor::None:   return "none";
        case PlayerColor::Blue:   return "blue";
        case PlayerColor::Green:  return "green";
        case PlayerColor::Yellow: return "yellow";
        case PlayerColor::Red:    return "red";
        case PlayerColor::Black:  return "black";
    }
    return "unknown";
}

enum class TrackColor : std::uint8_t {
    Gray   = 0,
    Blue   = 1,
    Green  = 2,
    Yellow = 3,
    Red    = 4,
    Black  = 5,
    White  = 6,
    Orange = 7,
    Pink   = 8,
};

enum class PixelFormat : std::uint8_t {
    BGR24  = 0,
    BGRA32 = 1,  // Native iOS CVPixelBuffer format (kCVPixelFormatType_32BGRA)
    RGB24  = 2,
    RGBA32 = 3,
};

enum class FrameDecision : std::uint8_t {
    AcceptedKeyframe       = 0,
    RejectedMotionBlur     = 1,
    RejectedLowAngle       = 2,
    RejectedNoBoardOverlap = 3,
    SkippedRedundantView   = 4,
};

[[nodiscard]] constexpr std::string_view decision_name(FrameDecision d) noexcept {
    switch (d) {
        case FrameDecision::AcceptedKeyframe:       return "ACCEPTED_KEYFRAME";
        case FrameDecision::RejectedMotionBlur:     return "REJECTED_BLUR";
        case FrameDecision::RejectedLowAngle:       return "REJECTED_LOW_ANGLE";
        case FrameDecision::RejectedNoBoardOverlap: return "REJECTED_OFF_BOARD";
        case FrameDecision::SkippedRedundantView:   return "SKIPPED_REDUNDANT";
    }
    return "UNKNOWN";
}

struct CameraPose {
    std::array<float, 9> K{};  // Row-major 3x3 camera intrinsics (px)
    std::array<float, 9> R{};  // Row-major 3x3 world-board (cm) -> camera rotation
    std::array<float, 3> t{};  // 3x1 world-board (cm) -> camera translation
};

struct ScanStatus {
    FrameDecision decision{FrameDecision::RejectedNoBoardOverlap};
    float sharpness_score{0.0f};
    float elevation_deg{0.0f};
    float azimuth_deg{0.0f};
    float process_ms{0.0f};

    std::uint32_t frames_seen{0};
    std::uint32_t keyframes_fused{0};

    float slot_coverage_pct{0.0f};         // % of 300 slots observed sharply
    std::uint32_t occluded_cities_total{0};
    std::uint32_t occluded_cities_locked{0};
    float route_stability_pct{0.0f};       // % of 101 routes confident & stable across updates

    bool ready_to_score{false};            // True when enough multi-view data has been collected
    std::string guidance{};
};

struct CitySpec {
    std::string id;
    float x_px{0.0f};
    float y_px{0.0f};
    std::array<float, 81 * 3> ref_dot_lab{};
};

struct RouteSpec {
    std::string id;
    std::int32_t city_a{0};
    std::int32_t city_b{0};
    std::int32_t length{0};
    std::int32_t points{0};
    TrackColor track_color{TrackColor::Gray};
    bool is_tunnel{false};
    std::int32_t locomotives{0};
    std::int32_t partner_route{-1};
    std::int32_t shift_dir_limit{0};  // -1: shifts <= +2px, +1: shifts >= -2px, 0: all
    std::uint32_t slot_begin{0};
    std::uint32_t slot_count{0};
};

struct TicketSpec {
    std::uint32_t index{0};
    std::string id;
    std::int32_t city_a{0};
    std::int32_t city_b{0};
    std::int32_t points{0};
    bool is_long_route{false};
};

struct TicketMatch {
    std::int32_t ticket_index{-1};
    std::string ticket_id;
    std::string city_a;
    std::string city_b;
    std::int32_t points{0};
    bool is_long_route{false};
    float confidence{0.0f};
};

struct StationBorrow {
    std::string station_city;
    std::string borrowed_route_id;
    PlayerColor borrowed_from{PlayerColor::None};
    std::string connected_to_city;
};

struct EvaluatedTicket {
    std::uint32_t ticket_index{0};
    std::string ticket_id;
    std::string city_a;
    std::string city_b;
    std::int32_t points{0};
    bool is_long_route{false};
    bool completed{false};
    bool used_station_borrow{false};
    std::int32_t signed_points{0};
};

struct StationPrediction {
    std::string city_id;
    bool has_station{false};
    PlayerColor color{PlayerColor::None};
    float spire_score{0.0f};
    float dot_diff{0.0f};
    std::uint32_t azimuth_sectors{0};
};

struct RoutePrediction {
    std::string route_id;
    std::string city_a;
    std::string city_b;
    std::int32_t length{0};
    std::int32_t points{0};
    bool occupied{false};
    PlayerColor color{PlayerColor::None};
    float occupancy_score{0.0f};
    float confidence{0.0f};
};

struct PlayerSummary {
    PlayerColor color{PlayerColor::None};
    std::int32_t routes_claimed{0};
    std::int32_t trains_used{0};
    std::vector<std::string> stations_placed;
    std::vector<StationBorrow> station_borrows;
    std::vector<EvaluatedTicket> tickets;
    std::int32_t route_points{0};
    std::int32_t station_points{0};
    std::int32_t longest_path_cars{0};
    std::int32_t european_express_bonus{0};
    std::int32_t total_board_points{0};
    std::int32_t tickets_completed{0};
    std::int32_t ticket_points{0};
    std::int32_t final_score{0};
    std::int32_t rank{1};
};

struct GameResult {
    std::vector<StationPrediction> stations;
    std::vector<RoutePrediction> routes;
    std::array<PlayerSummary, 5> players;  // Indexed 0..4 for Blue, Green, Yellow, Red, Black
};

class Engine {
public:
    [[nodiscard]] static std::expected<Engine, std::string> load_from_file(std::string_view ttrb_path);

    void reset() noexcept;
    void clear_tickets() noexcept;
    void set_player_tickets(PlayerColor player, std::span<const std::uint32_t> ticket_indices);

    [[nodiscard]] TicketMatch match_ticket_ocr(std::string_view raw_ocr_text) const;

    [[nodiscard]] ScanStatus ingest_frame(
        std::span<const std::uint8_t> pixels,
        std::uint32_t width,
        std::uint32_t height,
        std::uint32_t row_stride,
        PixelFormat fmt,
        const CameraPose& pose
    );

    [[nodiscard]] GameResult compute_result() const;

    [[nodiscard]] const std::vector<CitySpec>& cities() const noexcept { return cities_; }
    [[nodiscard]] const std::vector<RouteSpec>& routes() const noexcept { return routes_; }
    [[nodiscard]] const std::vector<TicketSpec>& tickets() const noexcept { return tickets_; }

private:
    Engine() = default;

    struct AnchorSpec {
        float x{0.0f}, y{0.0f}, w{0.0f}, h{0.0f};
        std::array<float, 3> ref_bgr{};
        std::array<float, 81 * 2> pts_xy_cm{};
    };

    struct SlotSpec {
        std::uint32_t route_idx{0};
        float x_px{0.0f};
        float y_px{0.0f};
        float angle_deg{0.0f};
        std::array<bool, 9> allowed_shifts{};
        std::array<float, 16 * 22> ref_L_unit{};
        std::array<float, 10 * 18 * 3> ref_core_lab{};
        std::array<float, 24 * 22 * 2> z0_xy_cm{};
        std::array<float, 17 * 16 * 2> zh_xy_cm{};
    };

    struct AcceptedView {
        std::array<float, 3> cam_pos_cm{};
        std::array<float, 2> look_xy_cm{};
        float elev_deg{0.0f};
        float azim_deg{0.0f};
        std::uint32_t newly_covered_slots{0};
    };

    void init_color_tables() noexcept;
    [[nodiscard]] std::array<float, 3> grade_and_to_lab(float b_raw, float g_raw, float r_raw, const std::array<float, 3>& wb_gain) const noexcept;
    [[nodiscard]] static float compute_sharpness(std::span<const std::uint8_t> pixels, std::uint32_t width, std::uint32_t height, std::uint32_t stride, std::uint32_t bpp) noexcept;
    void update_inference_cache();
    [[nodiscard]] std::int32_t compute_longest_path(PlayerColor color, const std::vector<RoutePrediction>& rpreds) const;

    std::uint32_t canon_w_{1510};
    std::uint32_t canon_h_{1000};
    float px_per_cm_{1510.0f / 79.0f};

    std::uint32_t ref_half_w_{755};
    std::uint32_t ref_half_h_{500};
    std::vector<std::uint8_t> ref_half_lab_;  // (500 * 755 * 3)
    std::array<float, 30> w_poly_{};          // (10 x 3) row-major

    std::vector<AnchorSpec> anchors_;
    std::vector<CitySpec> cities_;
    std::vector<RouteSpec> routes_;
    std::vector<SlotSpec> slots_;
    std::vector<TicketSpec> tickets_;
    std::vector<std::string> city_names_upper_;
    std::array<std::vector<std::uint32_t>, 5> player_tickets_{};

    // Precomputed L1-cached lookup tables for zero-pow/zero-cbrt sRGB -> CIE Lab
    std::array<float, 256> srgb_to_lin_{};
    std::array<float, 2049> xyz_cbrt_lut_{};  // t in [0, 1.25] -> f(t)

    // Precomputed 3D city dot & spire XY offsets in cm
    std::vector<std::array<float, 81 * 2>> city_dot_xy_cm_;
    std::vector<std::array<float, 21 * 2>> spire_center_xy_cm_;
    std::vector<std::array<float, 21 * 9 * 2>> spire_sub_xy_cm_;

    // O(1)-memory running multi-view accumulators (zero per-frame heap allocation!)
    std::uint32_t frames_seen_{0};
    std::vector<AcceptedView> keyframes_;
    std::array<float, 3> session_wb_gain_{1.0f, 1.0f, 1.0f};
    float session_wb_conf_{0.0f};

    std::vector<float> acc_z0_top_lab_;    // num_slots * 24 * 22 * 3
    std::vector<float> acc_z0_top_w_;      // num_slots
    std::vector<std::uint8_t> z0_top_dirty_;
    std::vector<float> cached_min_z0_diff_;
    std::vector<float> cached_max_ncc_;

    std::vector<float> acc_z0_south_lab_;  // num_slots * 12 * 18 * 3
    std::vector<float> acc_z0_south_w_;    // num_slots
    std::vector<float> acc_z0_north_lab_;  // num_slots * 12 * 18 * 3
    std::vector<float> acc_z0_north_w_;    // num_slots

    std::vector<float> acc_zh_lab_;        // num_slots * 17 * 16 * 3
    std::vector<float> acc_zh_w_;          // num_slots
    std::vector<std::uint8_t> zh_dirty_;

    std::vector<float> acc_cdot_lab_;      // num_cities * 81 * 3
    std::vector<float> acc_cdot_w_;        // num_cities

    static constexpr std::uint32_t kNumAzBins = 6;
    static constexpr std::uint32_t kNumSpireOffsets = 21;
    std::vector<float> acc_spire_lab_;     // num_cities * 6 * 21 * 3
    std::vector<float> acc_spire_bg_;      // num_cities * 6 * 21
    std::vector<float> acc_spire_w_;       // num_cities * 6

    // Preallocated scratch buffers & cached incremental predictions
    std::vector<float> scratch_slot_min_d_;
    std::vector<float> scratch_slot_occ_;
    std::vector<std::array<float, 5>> scratch_slot_ll_;
    std::vector<float> scratch_slot_w_;
    std::vector<std::array<float, 5>> scratch_route_ll_;

    bool has_valid_protos_{false};
    std::array<std::array<float, 3>, 5> plastic_protos_{};
    std::vector<StationPrediction> cached_stations_;
    std::vector<RoutePrediction> cached_routes_;
    std::vector<PlayerColor> prev_route_colors_;
    std::vector<std::uint8_t> route_stable_streak_;
};

}  // namespace ttr
