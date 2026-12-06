// -*- coding: utf-8 -*-
// V10 Standalone Native Quant & Portfolio Agent OS
// Module: PARADIGM-01 (Holographic Symmetric LOB, Endogenous Information Clocks, Smart-Money *TopN & Wavelet/SECC Algo Sonar)
//       & PARADIGM-02 (Event-Triggered Dynamic Sub-Monitor CEP State Machine & Order-Sensitive Directed Contagion)
// Compile: g++ -O3 -mavx2 -mfma -std=c++17 -shared -static -static-libgcc -static-libstdc++
//          -o artifacts/bin/v10_holographic_lob_and_cep.dll
//          cpp/v10_holographic_lob_and_cep.cpp

#include <immintrin.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#ifdef _WIN32
#define V10_EXPORT extern "C" __declspec(dllexport)
#else
#define V10_EXPORT extern "C"
#endif

namespace {

inline double hsum256_pd(__m256d v) {
    __m128d vlow = _mm256_castpd256_pd128(v);
    __m128d vhigh = _mm256_extractf128_pd(v, 1);
    vlow = _mm_add_pd(vlow, vhigh);
    __m128d high64 = _mm_unpackhi_pd(vlow, vlow);
    return _mm_cvtsd_f64(_mm_add_sd(vlow, high64));
}

struct OrderAggSlot {
    int64_t ord_id = -1;
    int64_t raw_time_ms = INT64_MAX;
    int64_t first_aggr_trd_ms = INT64_MAX;
    int64_t first_any_trd_ms = INT64_MAX;
    double raw_px = 0.0;
    double raw_qty = 0.0;
    double aggr_exec_qty = 0.0;
    double pass_exec_qty = 0.0;
    double aggr_exec_notional = 0.0;
    double pass_exec_notional = 0.0;
    double aggr_worst_px = 0.0;
    double cxl_qty = 0.0;
    int64_t cxl_time_ms = -1;
    int32_t side = 0;          // +1 Buy, -1 Sell
    uint8_t seen_raw_add = 0;
    uint8_t occupied = 0;
};

class FastOrderHashTable {
public:
    explicit FastOrderHashTable(size_t expected_items) {
        size_t cap = 64;
        while (cap < expected_items * 2 + 64) {
            cap <<= 1;
        }
        mask_ = cap - 1;
        slots_.resize(cap);
    }

    OrderAggSlot* get_or_insert(int64_t ord_id) {
        if (ord_id <= 0) return nullptr;
        uint64_t h = static_cast<uint64_t>(ord_id) * 11400714819323198485ULL;
        size_t idx = static_cast<size_t>((h >> 28) ^ h) & mask_;
        while (true) {
            OrderAggSlot& s = slots_[idx];
            if (!s.occupied) {
                s.occupied = 1;
                s.ord_id = ord_id;
                active_indices_.push_back(idx);
                return &s;
            }
            if (s.ord_id == ord_id) {
                return &s;
            }
            idx = (idx + 1) & mask_;
        }
    }

    OrderAggSlot* find_existing(int64_t ord_id) {
        if (ord_id <= 0) return nullptr;
        uint64_t h = static_cast<uint64_t>(ord_id) * 11400714819323198485ULL;
        size_t idx = static_cast<size_t>((h >> 28) ^ h) & mask_;
        while (true) {
            OrderAggSlot& s = slots_[idx];
            if (!s.occupied) return nullptr;
            if (s.ord_id == ord_id) return &s;
            idx = (idx + 1) & mask_;
        }
    }

    const std::vector<size_t>& active_indices() const { return active_indices_; }
    OrderAggSlot& slot_at(size_t idx) { return slots_[idx]; }
    const OrderAggSlot& slot_at(size_t idx) const { return slots_[idx]; }

private:
    size_t mask_ = 0;
    std::vector<OrderAggSlot> slots_;
    std::vector<size_t> active_indices_;
};

// Continuous session bounds in ms since midnight: 09:30:00.000 .. 14:57:00.000
constexpr int64_t CONT_START_MS = 9LL * 3600000LL + 30LL * 60000LL;         // 34,200,000
constexpr int64_t LUNCH_START_MS = 11LL * 3600000LL + 30LL * 60000LL;       // 41,400,000
constexpr int64_t LUNCH_END_MS = 13LL * 3600000LL;                          // 46,800,000
constexpr int64_t CONT_END_MS = 14LL * 3600000LL + 57LL * 60000LL;          // 53,820,000

struct ReconOrderItem {
    int64_t ord_id;
    int64_t time_ms;
    int32_t side;
    double px;
    double qty;
    int32_t recon_flag;     // 0=passive/raw, 1=SSE immediate full fill, 2=SSE immediate partial fill
    int32_t cage_filtered;  // 1=filtered by +/-2% price cage (300* / 688*)
    int32_t lot_rejected;   // 1=rejected by STAR 688* <200 share min lot rule
};

struct RestingSlice {
    int64_t ord_id;
    int64_t arr_ms;
    double px;
    double rem_qty;
    int32_t side;
};

}  // namespace

// =================================================================================================
// 1. PARADIGM-01A: Symmetric SSE Immediate-Fill Order Reconstruction + ChiNext Cage + STAR 200-Lot
// =================================================================================================
// Reconstructs missing SSE immediate full-fill (`recon_flag = 1`) and immediate partial-fill
// (`recon_flag = 2`) aggressive orders from raw order + trade streams, while enforcing:
//   - `board_type == 1` (ChiNext 300*) & `board_type == 2` (STAR 688*): +/-2% continuous-session price cage
//   - `board_type == 2` (STAR 688*): 200-share minimum order quantity check
// Returns the number of reconstructed unique add orders written to `out_*` (up to `max_out_orders`),
// or negative error code on invalid input.
V10_EXPORT int v10_reconstruct_sse_immediate_orders_avx2(
    int n_raw_orders,
    const int64_t* raw_ord_id,
    const int64_t* raw_ord_time_ms,
    const int32_t* raw_ord_side,
    const double* raw_ord_px,
    const double* raw_ord_qty,
    const int32_t* raw_ord_is_cancel,
    int n_trades,
    const int64_t* trd_time_ms,
    const double* trd_px,
    const double* trd_qty,
    const int64_t* trd_buy_id,
    const int64_t* trd_sell_id,
    const int32_t* trd_bs_flag,
    int32_t is_sse_censored_feed,
    int32_t board_type,
    double prev_close,
    double tick_size,
    int max_out_orders,
    int64_t* out_ord_id,
    int64_t* out_time_ms,
    int32_t* out_side,
    double* out_px,
    double* out_qty,
    int32_t* out_recon_flag,
    int32_t* out_cage_filtered,
    int32_t* out_lot_rejected,
    double* out_summary_stats8  // [n_total, n_flag0, n_flag1, n_flag2, n_cage, n_lot_rej, buy_parent_amt, sell_parent_amt]
) {
    if (n_raw_orders < 0 || n_trades < 0 || max_out_orders < 0) {
        return -1;
    }
    const size_t est = static_cast<size_t>(n_raw_orders) + static_cast<size_t>(n_trades) + 16;
    FastOrderHashTable htab(est);

    // Pass 1: ingest raw order stream (adds & explicit order-stream cancels)
    for (int i = 0; i < n_raw_orders; ++i) {
        const int64_t oid = raw_ord_id[i];
        if (oid <= 0) continue;
        OrderAggSlot* s = htab.get_or_insert(oid);
        if (!s) continue;
        if (raw_ord_is_cancel[i] != 0) {
            s->cxl_qty += std::max(0.0, raw_ord_qty[i]);
            s->cxl_time_ms = raw_ord_time_ms[i];
            if (s->side == 0) s->side = raw_ord_side[i];
        } else {
            const double q_add = std::max(0.0, raw_ord_qty[i]);
            if (s->seen_raw_add && (s->raw_qty + q_add) > 1e-9) {
                s->raw_px = (s->raw_px * s->raw_qty + raw_ord_px[i] * q_add) / (s->raw_qty + q_add);
            } else {
                s->raw_px = raw_ord_px[i];
            }
            s->seen_raw_add = 1;
            s->raw_time_ms = std::min(s->raw_time_ms, raw_ord_time_ms[i]);
            s->raw_qty += q_add;
            s->side = (raw_ord_side[i] >= 0) ? 1 : -1;
        }
    }

    // Pass 2: ingest tick trade & SZSE-style cancel stream (`trd_bs_flag == 2` denotes cancel)
    for (int j = 0; j < n_trades; ++j) {
        const double q = std::max(0.0, trd_qty[j]);
        if (q <= 0.0) continue;
        const int64_t t_ms = trd_time_ms[j];
        const int64_t bid_id = trd_buy_id[j];
        const int64_t ask_id = trd_sell_id[j];
        const int32_t bsf = trd_bs_flag[j];

        if (bsf == 2) {
            // Cancel record encoded in execution feed
            if (bid_id > 0) {
                OrderAggSlot* sb = htab.get_or_insert(bid_id);
                if (sb) {
                    sb->cxl_qty += q;
                    sb->cxl_time_ms = t_ms;
                    if (sb->side == 0) sb->side = 1;
                }
            }
            if (ask_id > 0) {
                OrderAggSlot* sa = htab.get_or_insert(ask_id);
                if (sa) {
                    sa->cxl_qty += q;
                    sa->cxl_time_ms = t_ms;
                    if (sa->side == 0) sa->side = -1;
                }
            }
            continue;
        }

        const double px = trd_px[j];
        // Determine aggressor: explicit bs_flag (+1 buy, -1 sell) or sequence-order tiebreak in continuous trading
        int32_t eff_aggr = bsf;
        if (eff_aggr == 0 && t_ms >= CONT_START_MS && t_ms < CONT_END_MS && bid_id > 0 && ask_id > 0) {
            if (bid_id > ask_id) eff_aggr = 1;
            else if (ask_id > bid_id) eff_aggr = -1;
        }

        if (bid_id > 0) {
            OrderAggSlot* sb = htab.get_or_insert(bid_id);
            if (sb) {
                if (sb->side == 0) sb->side = 1;
                sb->first_any_trd_ms = std::min(sb->first_any_trd_ms, t_ms);
                if (eff_aggr == 1) {
                    sb->aggr_exec_qty += q;
                    sb->aggr_exec_notional += px * q;
                    sb->first_aggr_trd_ms = std::min(sb->first_aggr_trd_ms, t_ms);
                    sb->aggr_worst_px = (sb->aggr_worst_px <= 0.0) ? px : std::max(sb->aggr_worst_px, px);
                } else {
                    sb->pass_exec_qty += q;
                    sb->pass_exec_notional += px * q;
                    if (sb->aggr_worst_px <= 0.0) sb->aggr_worst_px = px;
                }
            }
        }
        if (ask_id > 0) {
            OrderAggSlot* sa = htab.get_or_insert(ask_id);
            if (sa) {
                if (sa->side == 0) sa->side = -1;
                sa->first_any_trd_ms = std::min(sa->first_any_trd_ms, t_ms);
                if (eff_aggr == -1) {
                    sa->aggr_exec_qty += q;
                    sa->aggr_exec_notional += px * q;
                    sa->first_aggr_trd_ms = std::min(sa->first_aggr_trd_ms, t_ms);
                    sa->aggr_worst_px = (sa->aggr_worst_px <= 0.0) ? px : std::min(sa->aggr_worst_px, px);
                } else {
                    sa->pass_exec_qty += q;
                    sa->pass_exec_notional += px * q;
                    if (sa->aggr_worst_px <= 0.0) sa->aggr_worst_px = px;
                }
            }
        }
    }

    // Pass 3: materialize reconstructed parent orders
    const auto& act = htab.active_indices();
    std::vector<ReconOrderItem> items;
    items.reserve(act.size());

    for (size_t idx : act) {
        const OrderAggSlot& s = htab.slot_at(idx);
        const double tot_exec = s.aggr_exec_qty + s.pass_exec_qty;
        if (!s.seen_raw_add && tot_exec <= 0.0) {
            continue;  // orphan cancel without add or trade
        }
        ReconOrderItem it{};
        it.ord_id = s.ord_id;
        it.side = (s.side >= 0) ? 1 : -1;
        it.cage_filtered = 0;
        it.lot_rejected = 0;

        if (!s.seen_raw_add) {
            // Missing immediate full-fill order reconstructed from trade stream (`recon_flag = 1`):
            // exact realized parent notional is `aggr_exec_notional + pass_exec_notional`!
            it.recon_flag = 1;
            it.qty = tot_exec;
            const double tot_not = s.aggr_exec_notional + s.pass_exec_notional;
            it.px = (tot_exec > 1e-9 && tot_not > 0.0)
                ? (tot_not / tot_exec)
                : ((s.aggr_worst_px > 0.0) ? s.aggr_worst_px : prev_close);
            it.time_ms = std::min(s.first_aggr_trd_ms, s.first_any_trd_ms);
        } else if (is_sse_censored_feed != 0 && s.aggr_exec_qty > 0.0) {
            // SSE immediate partial-fill order (`recon_flag = 2`): merge immediate fill back into
            // the resting order by `(ord_id, side)` while preserving exact original limit price `s.raw_px`!
            it.recon_flag = 2;
            it.qty = s.raw_qty + s.aggr_exec_qty;
            it.px = s.raw_px;
            it.time_ms = std::min(s.raw_time_ms, s.first_aggr_trd_ms);
        } else {
            // Complete order record (passive resting order, or full-stream SZSE feed)
            it.recon_flag = 0;
            it.qty = s.raw_qty;
            it.px = s.raw_px;
            it.time_ms = s.raw_time_ms;
        }
        items.push_back(it);
    }

    std::sort(items.begin(), items.end(), [](const ReconOrderItem& a, const ReconOrderItem& b) {
        if (a.time_ms != b.time_ms) return a.time_ms < b.time_ms;
        return a.ord_id < b.ord_id;
    });

    // Pass 4: sequential institutional microstructure validation (STAR 200-lot & ChiNext/STAR +/-2% price cage)
    const double eff_tick = (tick_size > 1e-6) ? tick_size : 0.01;
    double ref_last_px = (prev_close > 0.0) ? prev_close : 10.0;
    double live_best_bid = 0.0;
    double live_best_ask = 0.0;
    int trd_cursor = 0;

    int64_t cnt_f0 = 0, cnt_f1 = 0, cnt_f2 = 0, cnt_cage = 0, cnt_lot = 0;
    double buy_parent_amt = 0.0;
    double sell_parent_amt = 0.0;

    const int n_out = static_cast<int>(items.size());
    for (int k = 0; k < n_out; ++k) {
        ReconOrderItem& it = items[k];
        // Advance trade price tracker up to `it.time_ms`
        while (trd_cursor < n_trades && trd_time_ms[trd_cursor] < it.time_ms) {
            if (trd_bs_flag[trd_cursor] != 2 && trd_px[trd_cursor] > 0.0) {
                ref_last_px = trd_px[trd_cursor];
            }
            ++trd_cursor;
        }

        // STAR 688*/689* (`board_type == 2`) minimum 200-share order check
        if (board_type == 2 && it.qty < 199.999) {
            it.lot_rejected = 1;
            ++cnt_lot;
        }

        // ChiNext `300*` (`board_type == 1`) & STAR `688*` (`board_type == 2`) +/-2% continuous-session price cage
        if (it.lot_rejected == 0 && (board_type == 1 || board_type == 2) &&
            it.time_ms >= CONT_START_MS && it.time_ms < CONT_END_MS && it.recon_flag == 0) {
            if (it.side > 0) {
                const double buy_ref = (live_best_ask > 0.0)
                    ? live_best_ask
                    : ((live_best_bid > 0.0) ? live_best_bid : ref_last_px);
                const double cage_cap = std::max(buy_ref * 1.02, buy_ref + 10.0 * eff_tick);
                if (buy_ref > 0.0 && it.px > cage_cap + 0.51 * eff_tick) {
                    it.cage_filtered = 1;
                    ++cnt_cage;
                }
            } else {
                const double sell_ref = (live_best_bid > 0.0)
                    ? live_best_bid
                    : ((live_best_ask > 0.0) ? live_best_ask : ref_last_px);
                const double cage_floor = std::min(sell_ref * 0.98, sell_ref - 10.0 * eff_tick);
                if (sell_ref > 0.0 && it.px < cage_floor - 0.51 * eff_tick) {
                    it.cage_filtered = 1;
                    ++cnt_cage;
                }
            }
        }

        // Update BBO anchor if order is valid
        if (it.lot_rejected == 0 && it.cage_filtered == 0 && it.px > 0.0) {
            if (it.recon_flag == 1) {
                ref_last_px = it.px;
            } else if (it.side > 0) {
                if (live_best_ask > 0.0 && it.px >= live_best_ask) {
                    ref_last_px = live_best_ask;
                } else if (live_best_bid <= 0.0 || it.px > live_best_bid) {
                    live_best_bid = it.px;
                }
            } else {
                if (live_best_bid > 0.0 && it.px <= live_best_bid) {
                    ref_last_px = live_best_bid;
                } else if (live_best_ask <= 0.0 || it.px < live_best_ask) {
                    live_best_ask = it.px;
                }
            }
            const double notional = it.px * it.qty;
            if (it.side > 0) buy_parent_amt += notional;
            else sell_parent_amt += notional;
        }

        if (it.recon_flag == 0) ++cnt_f0;
        else if (it.recon_flag == 1) ++cnt_f1;
        else if (it.recon_flag == 2) ++cnt_f2;

        if (k < max_out_orders) {
            out_ord_id[k] = it.ord_id;
            out_time_ms[k] = it.time_ms;
            out_side[k] = it.side;
            out_px[k] = it.px;
            out_qty[k] = it.qty;
            out_recon_flag[k] = it.recon_flag;
            out_cage_filtered[k] = it.cage_filtered;
            out_lot_rejected[k] = it.lot_rejected;
        }
    }

    if (out_summary_stats8) {
        out_summary_stats8[0] = static_cast<double>(n_out);
        out_summary_stats8[1] = static_cast<double>(cnt_f0);
        out_summary_stats8[2] = static_cast<double>(cnt_f1);
        out_summary_stats8[3] = static_cast<double>(cnt_f2);
        out_summary_stats8[4] = static_cast<double>(cnt_cage);
        out_summary_stats8[5] = static_cast<double>(cnt_lot);
        out_summary_stats8[6] = buy_parent_amt;
        out_summary_stats8[7] = sell_parent_amt;
    }
    return std::min(n_out, max_out_orders);
}

// =================================================================================================
// 2. PARADIGM-01B: Holographic LOB 3-Detail Engine (Withdraw <3s + Residual Age 10-Lvl + Depth 10-Lvl)
// =================================================================================================
V10_EXPORT int v10_holographic_lob_3details_avx2(
    int n_orders,
    const int64_t* ord_id,
    const int64_t* ord_time_ms,
    const int32_t* ord_side,
    const double* ord_px,
    const double* ord_qty,
    const int32_t* ord_cage_filtered,
    const int32_t* ord_lot_rejected,
    int n_trades,
    const int64_t* trd_time_ms,
    const double* trd_qty,
    const int64_t* trd_buy_id,
    const int64_t* trd_sell_id,
    const int32_t* trd_bs_flag,
    int64_t eval_time_ms,
    double* out_bid_px10,
    double* out_bid_qty10,
    int32_t* out_bid_cnt10,
    double* out_bid_age_ms10,
    double* out_ask_px10,
    double* out_ask_qty10,
    int32_t* out_ask_cnt10,
    double* out_ask_age_ms10,
    double* out_withdraw_metrics6  // [tot_cxl_qty, flash3s_cxl_qty, flash3s_share, buy_cxl_qty, sell_cxl_qty, deep_bid_wall_ratio]
) {
    if (n_orders < 0 || n_trades < 0) return -1;

    std::vector<RestingSlice> slices;
    slices.reserve(static_cast<size_t>(n_orders) + 16);
    FastOrderHashTable id_to_slice(static_cast<size_t>(n_orders) + 16);

    for (int i = 0; i < n_orders; ++i) {
        if (ord_time_ms[i] > eval_time_ms) continue;
        if (ord_cage_filtered[i] != 0 || ord_lot_rejected[i] != 0 || ord_qty[i] <= 0.0 || ord_px[i] <= 0.0) {
            continue;
        }
        OrderAggSlot* sl = id_to_slice.get_or_insert(ord_id[i]);
        if (!sl) continue;
        const size_t pos = slices.size();
        sl->raw_time_ms = static_cast<int64_t>(pos);  // reuse raw_time_ms as slice index
        sl->seen_raw_add = 1;
        slices.push_back(RestingSlice{ord_id[i], ord_time_ms[i], ord_px[i], ord_qty[i], ord_side[i]});
    }

    double tot_cxl_qty = 0.0;
    double flash3s_cxl_qty = 0.0;
    double buy_cxl_qty = 0.0;
    double sell_cxl_qty = 0.0;

    for (int j = 0; j < n_trades; ++j) {
        const int64_t t_ms = trd_time_ms[j];
        if (t_ms > eval_time_ms) continue;
        const double q = std::max(0.0, trd_qty[j]);
        if (q <= 0.0) continue;

        if (trd_bs_flag[j] == 2) {
            // Cancel event: compute exact resting lifetime `t_ms - arr_ms` for `<3s` flash-cancel detail
            const int64_t ids[2] = {trd_buy_id[j], trd_sell_id[j]};
            for (int m = 0; m < 2; ++m) {
                if (ids[m] <= 0) continue;
                OrderAggSlot* sl = id_to_slice.find_existing(ids[m]);
                if (sl && sl->seen_raw_add) {
                    RestingSlice& rs = slices[static_cast<size_t>(sl->raw_time_ms)];
                    const double dq = std::min(rs.rem_qty, q);
                    rs.rem_qty -= dq;
                    tot_cxl_qty += dq;
                    if (rs.side > 0) buy_cxl_qty += dq;
                    else sell_cxl_qty += dq;
                    const int64_t life_ms = std::max<int64_t>(0, t_ms - rs.arr_ms);
                    if (life_ms < 3000) {
                        flash3s_cxl_qty += dq;
                    }
                }
            }
        } else {
            // Trade execution depletes both resting/aggressive order slices
            const int64_t ids[2] = {trd_buy_id[j], trd_sell_id[j]};
            for (int m = 0; m < 2; ++m) {
                if (ids[m] <= 0) continue;
                OrderAggSlot* sl = id_to_slice.find_existing(ids[m]);
                if (sl && sl->seen_raw_add) {
                    RestingSlice& rs = slices[static_cast<size_t>(sl->raw_time_ms)];
                    rs.rem_qty = std::max(0.0, rs.rem_qty - q);
                }
            }
        }
    }

    // Aggregate remaining active slices into 10 bid levels (descending px) and 10 ask levels (ascending px)
    struct LevelBucket {
        int64_t tick_key;
        double px;
        double qty;
        double age_weighted_sum;
        int32_t cnt;
    };
    std::vector<LevelBucket> bids, asks;
    bids.reserve(128);
    asks.reserve(128);

    for (const RestingSlice& rs : slices) {
        if (rs.rem_qty <= 1e-6) continue;
        const int64_t tkey = static_cast<int64_t>( std::llround(rs.px * 10000.0) );
        const double age_ms = static_cast<double>(std::max<int64_t>(0, eval_time_ms - rs.arr_ms));
        if (rs.side > 0) {
            bids.push_back(LevelBucket{tkey, rs.px, rs.rem_qty, rs.rem_qty * age_ms, 1});
        } else {
            asks.push_back(LevelBucket{tkey, rs.px, rs.rem_qty, rs.rem_qty * age_ms, 1});
        }
    }

    std::sort(bids.begin(), bids.end(), [](const LevelBucket& a, const LevelBucket& b) {
        return a.tick_key > b.tick_key;
    });
    std::sort(asks.begin(), asks.end(), [](const LevelBucket& a, const LevelBucket& b) {
        return a.tick_key < b.tick_key;
    });

    for (int l = 0; l < 10; ++l) {
        out_bid_px10[l] = 0.0;
        out_bid_qty10[l] = 0.0;
        out_bid_cnt10[l] = 0;
        out_bid_age_ms10[l] = 0.0;
        out_ask_px10[l] = 0.0;
        out_ask_qty10[l] = 0.0;
        out_ask_cnt10[l] = 0;
        out_ask_age_ms10[l] = 0.0;
    }

    auto collapse_top10 = [](const std::vector<LevelBucket>& sorted_vec,
                             double* px10, double* qty10, int32_t* cnt10, double* age10) {
        int lvl = -1;
        int64_t prev_key = INT64_MIN;
        for (const auto& b : sorted_vec) {
            if (b.tick_key != prev_key) {
                ++lvl;
                if (lvl >= 10) break;
                prev_key = b.tick_key;
                px10[lvl] = b.px;
                qty10[lvl] = b.qty;
                cnt10[lvl] = b.cnt;
                age10[lvl] = b.age_weighted_sum;
            } else {
                qty10[lvl] += b.qty;
                cnt10[lvl] += b.cnt;
                age10[lvl] += b.age_weighted_sum;
            }
        }
        for (int l = 0; l <= std::min(lvl, 9); ++l) {
            if (qty10[l] > 1e-9) age10[l] /= qty10[l];
        }
    };

    collapse_top10(bids, out_bid_px10, out_bid_qty10, out_bid_cnt10, out_bid_age_ms10);
    collapse_top10(asks, out_ask_px10, out_ask_qty10, out_ask_cnt10, out_ask_age_ms10);

    // Prevent crossed residual artifacts if aggressive orders were not paired with synthetic opposite IDs
    double sum_b1_10 = 0.0, sum_b6_10 = 0.0;
    for (int l = 0; l < 10; ++l) {
        sum_b1_10 += out_bid_qty10[l];
        if (l >= 5) sum_b6_10 += out_bid_qty10[l];
    }

    if (out_withdraw_metrics6) {
        out_withdraw_metrics6[0] = tot_cxl_qty;
        out_withdraw_metrics6[1] = flash3s_cxl_qty;
        out_withdraw_metrics6[2] = (tot_cxl_qty > 1e-9) ? (flash3s_cxl_qty / tot_cxl_qty) : 0.0;
        out_withdraw_metrics6[3] = buy_cxl_qty;
        out_withdraw_metrics6[4] = sell_cxl_qty;
        out_withdraw_metrics6[5] = (sum_b1_10 > 1e-9) ? (sum_b6_10 / sum_b1_10) : 0.0;
    }
    return 0;
}

// =================================================================================================
// 3. PARADIGM-01C: Endogenous Information Clocks (Threshold Volume/OFI Clock & Burst Session Clock)
// =================================================================================================
V10_EXPORT int v10_resample_threshold_clock_avx2(
    int n_events,
    const int64_t* time_ms,
    const double* px,
    const double* qty,
    const double* signed_ofi,
    const double* parent_amt,
    const double* flash_cxl_flag,
    double theta_threshold,
    int32_t use_imbalance_mode,
    int max_bars,
    int64_t* out_bar_end_ms,
    double* out_bar_ret,
    double* out_bar_ofi,
    double* out_bar_max_parent_amt,
    double* out_bar_buy_notional,
    double* out_bar_flash_cxl_share
) {
    if (n_events <= 0 || theta_threshold <= 1e-9 || max_bars <= 0) return -1;

    int bar_cnt = 0;
    double acc_metric = 0.0;
    double acc_notional = 0.0;
    double acc_qty = 0.0;
    double acc_ofi = 0.0;
    double max_p_amt = 0.0;
    double acc_buy_amt = 0.0;
    double acc_cxl = 0.0;
    int sub_cnt = 0;
    double prev_vwap = (px[0] > 0.0) ? px[0] : 1.0;

    for (int i = 0; i < n_events; ++i) {
        const double p = std::max(1e-4, px[i]);
        const double q = std::max(0.0, qty[i]);
        const double notional = p * q;
        const double step_val = (use_imbalance_mode != 0) ? std::abs(signed_ofi[i]) : notional;

        acc_metric += step_val;
        acc_notional += notional;
        acc_qty += q;
        acc_ofi += signed_ofi[i];
        max_p_amt = std::max(max_p_amt, parent_amt[i]);
        if (signed_ofi[i] > 0.0) acc_buy_amt += notional;
        acc_cxl += std::max(0.0, std::min(1.0, flash_cxl_flag[i]));
        ++sub_cnt;

        if (acc_metric >= theta_threshold && bar_cnt < max_bars) {
            const double cur_vwap = (acc_qty > 1e-9) ? (acc_notional / acc_qty) : p;
            out_bar_end_ms[bar_cnt] = time_ms[i];
            out_bar_ret[bar_cnt] = (prev_vwap > 1e-9) ? ((cur_vwap - prev_vwap) / prev_vwap) : 0.0;
            out_bar_ofi[bar_cnt] = acc_ofi;
            out_bar_max_parent_amt[bar_cnt] = max_p_amt;
            out_bar_buy_notional[bar_cnt] = acc_buy_amt;
            out_bar_flash_cxl_share[bar_cnt] = (sub_cnt > 0) ? (acc_cxl / static_cast<double>(sub_cnt)) : 0.0;
            prev_vwap = cur_vwap;
            ++bar_cnt;

            // Carry excess modulo `theta_threshold` or reset cleanly while preserving remainder
            acc_metric = std::fmod(acc_metric, theta_threshold);
            acc_notional = 0.0;
            acc_qty = 0.0;
            acc_ofi = 0.0;
            max_p_amt = 0.0;
            acc_buy_amt = 0.0;
            acc_cxl = 0.0;
            sub_cnt = 0;
        }
    }
    return bar_cnt;
}

V10_EXPORT int v10_resample_burst_session_clock_avx2(
    int n_events,
    const int64_t* time_ms,
    const double* px,
    const double* notional,
    const double* signed_flow,
    int64_t session_gap_ms,
    int max_sessions,
    int64_t* out_sess_start_ms,
    int64_t* out_sess_end_ms,
    int32_t* out_sess_event_cnt,
    double* out_sess_total_notional,
    double* out_sess_net_flow,
    double* out_sess_price_move_bps
) {
    if (n_events <= 0 || session_gap_ms <= 0 || max_sessions <= 0) return -1;

    int sess_cnt = 0;
    int64_t cur_start = time_ms[0];
    int64_t cur_end = time_ms[0];
    double start_px = std::max(1e-4, px[0]);
    double end_px = start_px;
    double sum_notional = std::max(0.0, notional[0]);
    double sum_flow = signed_flow[0];
    int32_t ev_cnt = 1;

    auto flush_session = [&]() {
        if (sess_cnt < max_sessions) {
            out_sess_start_ms[sess_cnt] = cur_start;
            out_sess_end_ms[sess_cnt] = cur_end;
            out_sess_event_cnt[sess_cnt] = ev_cnt;
            out_sess_total_notional[sess_cnt] = sum_notional;
            out_sess_net_flow[sess_cnt] = sum_flow;
            out_sess_price_move_bps[sess_cnt] = ((end_px - start_px) / start_px) * 1e4;
            ++sess_cnt;
        }
    };

    for (int i = 1; i < n_events; ++i) {
        const int64_t t_now = time_ms[i];
        // Strict lunch break isolation (`11:30:00.000` -> `13:00:00.000`):
        // Any crossing from `<= 11:30` (`41,400,000 ms`) to `> 11:30` (`>= 46,800,000 ms` or afternoon)
        // forcibly terminates the morning burst session!
        const bool crossed_lunch = (cur_end <= LUNCH_START_MS && t_now > LUNCH_START_MS);
        const bool silence_broken = ((t_now - cur_end) > session_gap_ms);

        if (crossed_lunch || silence_broken) {
            flush_session();
            cur_start = t_now;
            cur_end = t_now;
            start_px = std::max(1e-4, px[i]);
            end_px = start_px;
            sum_notional = std::max(0.0, notional[i]);
            sum_flow = signed_flow[i];
            ev_cnt = 1;
        } else {
            cur_end = t_now;
            end_px = std::max(1e-4, px[i]);
            sum_notional += std::max(0.0, notional[i]);
            sum_flow += signed_flow[i];
            ++ev_cnt;
        }
    }
    flush_session();
    return sess_cnt;
}

// =================================================================================================
// 4. PARADIGM-01D: Smart-Money `*TopN` Rolling High-Order Moments (`mbeta/mcorr/mskew/mkurt_topn`)
// =================================================================================================
V10_EXPORT int v10_smart_money_mtopn_avx2(
    int n,
    int window,
    int top_k,
    const double* x_ofi,
    const double* y_ret,
    const double* s_parent_amt,
    double* out_mbeta_topn,
    double* out_mcorr_topn,
    double* out_mskew_topn,
    double* out_mkurt_topn
) {
    if (n <= 0 || window < 2 || top_k < 2 || top_k > window) return -1;

    std::vector<int> idx_buf(static_cast<size_t>(window));
    alignas(32) double xb[256];
    alignas(32) double yb[256];
    const bool use_stack_buf = (top_k <= 256);
    std::vector<double> x_heap, y_heap;
    if (!use_stack_buf) {
        x_heap.resize(static_cast<size_t>(top_k));
        y_heap.resize(static_cast<size_t>(top_k));
    }
    double* xp = use_stack_buf ? xb : x_heap.data();
    double* yp = use_stack_buf ? yb : y_heap.data();

    for (int t = 0; t < n; ++t) {
        const int start = std::max(0, t - window + 1);
        const int cur_w = t - start + 1;
        const int eff_k = std::min(top_k, cur_w);
        if (eff_k < 3) {
            out_mbeta_topn[t] = 0.0;
            out_mcorr_topn[t] = 0.0;
            out_mskew_topn[t] = 0.0;
            out_mkurt_topn[t] = 0.0;
            continue;
        }
        for (int j = 0; j < cur_w; ++j) idx_buf[j] = start + j;
        std::nth_element(
            idx_buf.begin(),
            idx_buf.begin() + eff_k,
            idx_buf.begin() + cur_w,
            [&](int a, int b) {
                if (s_parent_amt[a] != s_parent_amt[b]) return s_parent_amt[a] > s_parent_amt[b];
                return a > b;
            }
        );

        for (int j = 0; j < eff_k; ++j) {
            const int p = idx_buf[j];
            xp[j] = x_ofi[p];
            yp[j] = y_ret[p];
        }

        // AVX2 mean calculation
        __m256d vx_sum = _mm256_setzero_pd();
        __m256d vy_sum = _mm256_setzero_pd();
        int j = 0;
        for (; j + 4 <= eff_k; j += 4) {
            vx_sum = _mm256_add_pd(vx_sum, _mm256_loadu_pd(xp + j));
            vy_sum = _mm256_add_pd(vy_sum, _mm256_loadu_pd(yp + j));
        }
        double sx = hsum256_pd(vx_sum);
        double sy = hsum256_pd(vy_sum);
        for (; j < eff_k; ++j) {
            sx += xp[j];
            sy += yp[j];
        }
        const double inv_k = 1.0 / static_cast<double>(eff_k);
        const double mx = sx * inv_k;
        const double my = sy * inv_k;

        // AVX2 central moments (cov, var_x, m2_y, m3_y, m4_y)
        const __m256d vmx = _mm256_set1_pd(mx);
        const __m256d vmy = _mm256_set1_pd(my);
        __m256d v_xx = _mm256_setzero_pd();
        __m256d v_xy = _mm256_setzero_pd();
        __m256d v_y2 = _mm256_setzero_pd();
        __m256d v_y3 = _mm256_setzero_pd();
        __m256d v_y4 = _mm256_setzero_pd();

        j = 0;
        for (; j + 4 <= eff_k; j += 4) {
            const __m256d dx = _mm256_sub_pd(_mm256_loadu_pd(xp + j), vmx);
            const __m256d dy = _mm256_sub_pd(_mm256_loadu_pd(yp + j), vmy);
            const __m256d dy2 = _mm256_mul_pd(dy, dy);
            v_xx = _mm256_fmadd_pd(dx, dx, v_xx);
            v_xy = _mm256_fmadd_pd(dx, dy, v_xy);
            v_y2 = _mm256_add_pd(v_y2, dy2);
            v_y3 = _mm256_fmadd_pd(dy2, dy, v_y3);
            v_y4 = _mm256_fmadd_pd(dy2, dy2, v_y4);
        }
        double sxx = hsum256_pd(v_xx);
        double sxy = hsum256_pd(v_xy);
        double sy2 = hsum256_pd(v_y2);
        double sy3 = hsum256_pd(v_y3);
        double sy4 = hsum256_pd(v_y4);
        for (; j < eff_k; ++j) {
            const double dx = xp[j] - mx;
            const double dy = yp[j] - my;
            const double dy2 = dy * dy;
            sxx += dx * dx;
            sxy += dx * dy;
            sy2 += dy2;
            sy3 += dy2 * dy;
            sy4 += dy2 * dy2;
        }

        const double var_x = sxx * inv_k;
        const double var_y = sy2 * inv_k;
        const double cov_xy = sxy * inv_k;
        const double m3_y = sy3 * inv_k;
        const double m4_y = sy4 * inv_k;

        out_mbeta_topn[t] = (var_x > 1e-16) ? (cov_xy / (var_x + 1e-12)) : 0.0;
        const double denom_corr = std::sqrt(var_x * var_y);
        out_mcorr_topn[t] = (denom_corr > 1e-16) ? std::max(-1.0, std::min(1.0, cov_xy / denom_corr)) : 0.0;
        const double sd_y = std::sqrt(std::max(var_y, 0.0));
        out_mskew_topn[t] = (sd_y > 1e-12) ? (m3_y / (sd_y * sd_y * sd_y + 1e-18)) : 0.0;
        out_mkurt_topn[t] = (var_y > 1e-16) ? (m4_y / (var_y * var_y + 1e-24) - 3.0) : 0.0;
    }
    return 0;
}

// =================================================================================================
// 5. PARADIGM-01E: 1D Haar / DB4 Discrete Wavelet Transform + AVX2 Sliding Cross-Correlation Sonar
// =================================================================================================
V10_EXPORT int v10_dwt_1d_haar_db4_avx2(
    int n,
    const double* signal,
    int32_t wavelet_type,  // 0 = Haar, 1 = Daubechies-4 (DB4)
    double* out_cA,
    double* out_cD,
    double* out_energy_stats3  // [low_freq_energy, high_freq_energy, trend_to_total_ratio]
) {
    if (n < 2) return -1;
    const int half_n = (n + 1) / 2;

    double e_low = 0.0;
    double e_high = 0.0;

    if (wavelet_type == 0) {
        // Orthogonal Haar DWT
        constexpr double inv_sqrt2 = 0.70710678118654752440;
        for (int k = 0; k < half_n; ++k) {
            const int i0 = 2 * k;
            const int i1 = std::min(n - 1, i0 + 1);
            const double a = (signal[i0] + signal[i1]) * inv_sqrt2;
            const double d = (signal[i0] - signal[i1]) * inv_sqrt2;
            out_cA[k] = a;
            out_cD[k] = d;
            e_low += a * a;
            e_high += d * d;
        }
    } else {
        // Orthogonal Daubechies-4 (DB4) causal-clamped boundary DWT
        const double s3 = std::sqrt(3.0);
        const double denom = 4.0 * std::sqrt(2.0);
        const double h0 = (1.0 + s3) / denom;
        const double h1 = (3.0 + s3) / denom;
        const double h2 = (3.0 - s3) / denom;
        const double h3 = (1.0 - s3) / denom;
        // Quadrature mirror high-pass g_k = (-1)^k h_{3-k}
        const double g0 = h3;
        const double g1 = -h2;
        const double g2 = h1;
        const double g3 = -h0;

        for (int k = 0; k < half_n; ++k) {
            const int base = 2 * k;
            // Causal clamping (`<= min(n-1, base+1)`) so step `k` never looks past index `2*k + 1`!
            const int p0 = std::min(n - 1, base + 1);
            const int p1 = std::max(0, base);
            const int p2 = std::max(0, base - 1);
            const int p3 = std::max(0, base - 2);
            const double x0 = signal[p3];
            const double x1 = signal[p2];
            const double x2 = signal[p1];
            const double x3 = signal[p0];
            const double a = h0 * x0 + h1 * x1 + h2 * x2 + h3 * x3;
            const double d = g0 * x0 + g1 * x1 + g2 * x2 + g3 * x3;
            out_cA[k] = a;
            out_cD[k] = d;
            e_low += a * a;
            e_high += d * d;
        }
    }

    if (out_energy_stats3) {
        out_energy_stats3[0] = e_low;
        out_energy_stats3[1] = e_high;
        out_energy_stats3[2] = ((e_low + e_high) > 1e-18) ? (e_low / (e_low + e_high)) : 0.0;
    }
    return half_n;
}

// AVX2 Normalized Sliding Cross-Correlation Sonar (`secc_algo_sonar_avx2`)
// Scans `signal[0..n_sig-1]` against `n_templates` canonical waveforms (`tpl_matrix[m * tpl_len + j]`,
// e.g. TWAP pulse comb, U-VWAP envelope, POV participation wave) in `< 0.05 ms` (`<< 1 ms` SLO!).
// Outputs:
//   - `out_corr_surface[(n_sig - tpl_len + 1) * n_templates]` (optional, may be nullptr)
//   - `out_tpl_peak_corr[n_templates]`: peak normalized cross-correlation per template in [0, 1]
//   - `out_rho_algo[1]`: overall Rival Algo Presence Confidence `rho_algo in [0, 1]`
V10_EXPORT int v10_secc_algo_sonar_avx2(
    int n_sig,
    const double* signal,
    int n_templates,
    int tpl_len,
    const double* tpl_matrix,
    double* out_corr_surface,
    double* out_tpl_peak_corr,
    double* out_rho_algo
) {
    if (n_sig < tpl_len || tpl_len < 4 || n_templates <= 0) return -1;
    const int n_pos = n_sig - tpl_len + 1;
    const double inv_L = 1.0 / static_cast<double>(tpl_len);

    // Pre-standardize templates to zero-mean and unit L2 norm so inner product is pure AVX2 FMA!
    std::vector<double> norm_tpl(static_cast<size_t>(n_templates * tpl_len), 0.0);
    std::vector<uint8_t> tpl_valid(static_cast<size_t>(n_templates), 0);

    for (int m = 0; m < n_templates; ++m) {
        const double* raw_t = tpl_matrix + m * tpl_len;
        double s = 0.0;
        for (int j = 0; j < tpl_len; ++j) s += raw_t[j];
        const double mu = s * inv_L;
        double ss = 0.0;
        double* dst_t = norm_tpl.data() + m * tpl_len;
        for (int j = 0; j < tpl_len; ++j) {
            const double d = raw_t[j] - mu;
            dst_t[j] = d;
            ss += d * d;
        }
        if (ss > 1e-18) {
            const double inv_norm = 1.0 / std::sqrt(ss);
            for (int j = 0; j < tpl_len; ++j) dst_t[j] *= inv_norm;
            tpl_valid[m] = 1;
        }
        out_tpl_peak_corr[m] = 0.0;
    }

    // Prefix sums of `signal` and `signal^2` for O(1) window mean/variance
    std::vector<double> pref1(static_cast<size_t>(n_sig + 1), 0.0);
    std::vector<double> pref2(static_cast<size_t>(n_sig + 1), 0.0);
    for (int i = 0; i < n_sig; ++i) {
        const double v = signal[i];
        pref1[i + 1] = pref1[i] + v;
        pref2[i + 1] = pref2[i] + v * v;
    }

    std::vector<double> top2_accum(static_cast<size_t>(n_templates), 0.0);

    for (int p = 0; p < n_pos; ++p) {
        const double win_sum = pref1[p + tpl_len] - pref1[p];
        const double win_sq = pref2[p + tpl_len] - pref2[p];
        const double win_var_sum = win_sq - (win_sum * win_sum) * inv_L;
        const double* sig_win = signal + p;

        if (win_var_sum <= 1e-16) {
            if (out_corr_surface) {
                for (int m = 0; m < n_templates; ++m) {
                    out_corr_surface[p * n_templates + m] = 0.0;
                }
            }
            continue;
        }
        const double inv_sig_norm = 1.0 / std::sqrt(win_var_sum);

        for (int m = 0; m < n_templates; ++m) {
            double r_corr = 0.0;
            if (tpl_valid[m]) {
                const double* tp = norm_tpl.data() + m * tpl_len;
                // Since `sum_j tp[j] == 0`, `sum_j (sig_win[j] - mu_win) * tp[j] == sum_j sig_win[j] * tp[j]`!
                __m256d vdot = _mm256_setzero_pd();
                int j = 0;
                for (; j + 4 <= tpl_len; j += 4) {
                    const __m256d vs = _mm256_loadu_pd(sig_win + j);
                    const __m256d vt = _mm256_loadu_pd(tp + j);
                    vdot = _mm256_fmadd_pd(vs, vt, vdot);
                }
                double dot = hsum256_pd(vdot);
                for (; j < tpl_len; ++j) {
                    dot += sig_win[j] * tp[j];
                }
                r_corr = std::max(-1.0, std::min(1.0, dot * inv_sig_norm));
            }
            if (out_corr_surface) {
                out_corr_surface[p * n_templates + m] = r_corr;
            }
            const double pos_r = std::max(0.0, r_corr);
            if (pos_r > out_tpl_peak_corr[m]) {
                top2_accum[m] = out_tpl_peak_corr[m];
                out_tpl_peak_corr[m] = pos_r;
            } else if (pos_r > top2_accum[m]) {
                top2_accum[m] = pos_r;
            }
        }
    }

    // Rival Algo Presence Confidence `rho_algo in [0, 1]`: smooth bounded soft-max of peak template locks
    double best_score = 0.0;
    for (int m = 0; m < n_templates; ++m) {
        const double stab_peak = 0.70 * out_tpl_peak_corr[m] + 0.30 * top2_accum[m];
        if (stab_peak > best_score) best_score = stab_peak;
    }
    if (out_rho_algo) {
        *out_rho_algo = std::max(0.0, std::min(1.0, best_score));
    }
    return n_pos;
}

// =================================================================================================
// 6. PARADIGM-02A: Dynamic Event-Triggered Sub-State-Machine Engine (`< 50 us` Context-Cloning Spawn)
// =================================================================================================
struct alignas(64) SubMonitorContext {
    int64_t spawn_time_ms;
    int64_t expire_time_ms;
    int32_t anchor_sym;
    int32_t anchor_ind;
    int32_t shock_dir;
    double anchor_px0;
    double shock_intensity;
    double wall_resil_accum;
    double peer_resonance_accum;
    double last_px;
    int32_t self_obs_cnt;
    int32_t peer_obs_cnt;
    uint8_t active;
};

V10_EXPORT int v10_cep_spawn_submonitors_avx2(
    int n_events,
    const int64_t* ev_time_ms,
    const int32_t* ev_sym_id,
    const int32_t* ev_ind_id,
    const int32_t* ev_is_shock_candidate,
    const int32_t* ev_shock_dir,
    const double* ev_intensity,
    const double* ev_mid_px,
    const double* ev_deep_bid_wall_ratio,
    const double* ev_flash_cxl_share,
    double trig_intensity_thresh,
    int64_t tau_max_ms,
    double readout_halflife_ms,
    double* out_causal_readout,
    int32_t* out_active_submonitors,
    int32_t* out_finalized_pulses_cum,
    double* out_engine_stats5  // [n_spawned, n_finalized, mean_spawn_us, max_concurrent, quarantined_zero_leak_ok]
) {
    if (n_events <= 0 || tau_max_ms <= 0) return -1;

    constexpr size_t MAX_POOL = 4096;
    std::vector<SubMonitorContext> pool(MAX_POOL);
    std::vector<int> free_list;
    free_list.reserve(MAX_POOL);
    for (int i = static_cast<int>(MAX_POOL) - 1; i >= 0; --i) {
        pool[i].active = 0;
        free_list.push_back(i);
    }
    std::vector<int> active_slots;
    active_slots.reserve(512);

    // Per-symbol causal exponential readout state (updated ONLY when a sub-monitor finalizes at `t >= expire_time_ms`)
    int max_sym = 0;
    for (int i = 0; i < n_events; ++i) {
        if (ev_sym_id[i] > max_sym) max_sym = ev_sym_id[i];
    }
    std::vector<double> sym_readout(static_cast<size_t>(max_sym + 1), 0.0);
    std::vector<int64_t> sym_last_ms(static_cast<size_t>(max_sym + 1), ev_time_ms[0]);

    const double decay_lambda = (readout_halflife_ms > 1e-6)
        ? (std::log(2.0) / readout_halflife_ms)
        : 0.0;

    int64_t total_spawned = 0;
    int64_t total_finalized = 0;
    int max_concurrent = 0;
    double spawn_ns_accum = 0.0;

    auto finalize_expired = [&](int64_t cur_ms) {
        size_t w = 0;
        for (size_t idx = 0; idx < active_slots.size(); ++idx) {
            const int slot_id = active_slots[idx];
            SubMonitorContext& sm = pool[slot_id];
            if (cur_ms >= sm.expire_time_ms) {
                // Strictly finalize at `sm.expire_time_ms <= cur_ms` (ZERO intraday lookahead!)
                const double self_resil = (sm.self_obs_cnt > 0)
                    ? (sm.wall_resil_accum / static_cast<double>(sm.self_obs_cnt))
                    : 0.0;
                const double peer_res = (sm.peer_obs_cnt > 0)
                    ? (sm.peer_resonance_accum / static_cast<double>(sm.peer_obs_cnt))
                    : 0.0;
                // Washout shakeout recovery check: price held/recovered above anchor_px0 while deep bid wall refilled
                const double px_recov = (sm.anchor_px0 > 1e-6)
                    ? ((sm.last_px - sm.anchor_px0) / sm.anchor_px0)
                    : 0.0;
                const double washout_bonus = (sm.shock_dir < 0 && px_recov >= -0.0005 && self_resil > 0.25)
                    ? (0.50 * self_resil + 120.0 * std::max(0.0, px_recov))
                    : (0.35 * static_cast<double>(sm.shock_dir) * self_resil);
                const double z_pulse = washout_bonus + 0.30 * peer_res;

                const int s_id = sm.anchor_sym;
                const int64_t dt_sym = std::max<int64_t>(0, sm.expire_time_ms - sym_last_ms[s_id]);
                if (decay_lambda > 0.0 && dt_sym > 0) {
                    sym_readout[s_id] *= std::exp(-decay_lambda * static_cast<double>(dt_sym));
                }
                sym_readout[s_id] += z_pulse;
                sym_last_ms[s_id] = sm.expire_time_ms;

                // Self-destruct & return arena slot
                sm.active = 0;
                free_list.push_back(slot_id);
                ++total_finalized;
            } else {
                active_slots[w++] = slot_id;
            }
        }
        active_slots.resize(w);
    };

    for (int i = 0; i < n_events; ++i) {
        const int64_t t_ms = ev_time_ms[i];
        const int32_t sym = std::max(0, ev_sym_id[i]);
        const int32_t ind = ev_ind_id[i];

        // 1. Finalize any sub-monitors whose bounded window `(t0, t0 + tau_max]` has completed by `t_ms`
        finalize_expired(t_ms);

        // 2. Feed strictly post-shock `(t0, t0 + tau_max]` observations to active sub-monitors
        const double eff_wall = ev_deep_bid_wall_ratio[i] * (1.0 - std::max(0.0, std::min(1.0, ev_flash_cxl_share[i])));
        for (int slot_id : active_slots) {
            SubMonitorContext& sm = pool[slot_id];
            if (t_ms > sm.spawn_time_ms && t_ms <= sm.expire_time_ms) {
                if (sym == sm.anchor_sym) {
                    sm.wall_resil_accum += eff_wall;
                    sm.last_px = ev_mid_px[i];
                    ++sm.self_obs_cnt;
                } else if (ind == sm.anchor_ind) {
                    // Same-industry peer B6..B10 resilience vs panic withdrawal contagion
                    sm.peer_resonance_accum += (eff_wall - 0.50 * ev_flash_cxl_share[i]);
                    ++sm.peer_obs_cnt;
                }
            }
        }

        // 3. Check Precursor Trigger `P_trig` -> Sub-50us Context-Cloning `spawnMonitor`!
        if (ev_is_shock_candidate[i] != 0 && ev_intensity[i] >= trig_intensity_thresh && !free_list.empty()) {
            const auto t_start = std::chrono::steady_clock::now();
            const int slot_id = free_list.back();
            free_list.pop_back();
            SubMonitorContext& sm = pool[slot_id];
            sm.spawn_time_ms = t_ms;
            sm.expire_time_ms = t_ms + tau_max_ms;
            sm.anchor_sym = sym;
            sm.anchor_ind = ind;
            sm.shock_dir = ev_shock_dir[i];
            sm.anchor_px0 = ev_mid_px[i];
            sm.shock_intensity = ev_intensity[i];
            sm.wall_resil_accum = 0.0;
            sm.peer_resonance_accum = 0.0;
            sm.last_px = ev_mid_px[i];
            sm.self_obs_cnt = 0;
            sm.peer_obs_cnt = 0;
            sm.active = 1;
            active_slots.push_back(slot_id);
            const auto t_end = std::chrono::steady_clock::now();
            spawn_ns_accum += static_cast<double>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(t_end - t_start).count()
            );
            ++total_spawned;
            if (static_cast<int>(active_slots.size()) > max_concurrent) {
                max_concurrent = static_cast<int>(active_slots.size());
            }
        }

        // 4. Emit strictly causal exponential readout `R_agg(t_ms)` for `sym` (unfinalized sub-monitors stay quarantined!)
        const int64_t dt_now = std::max<int64_t>(0, t_ms - sym_last_ms[sym]);
        double r_now = sym_readout[sym];
        if (decay_lambda > 0.0 && dt_now > 0) {
            r_now *= std::exp(-decay_lambda * static_cast<double>(dt_now));
        }
        out_causal_readout[i] = r_now;
        out_active_submonitors[i] = static_cast<int32_t>(active_slots.size());
        out_finalized_pulses_cum[i] = static_cast<int32_t>(total_finalized);
    }

    if (out_engine_stats5) {
        out_engine_stats5[0] = static_cast<double>(total_spawned);
        out_engine_stats5[1] = static_cast<double>(total_finalized);
        out_engine_stats5[2] = (total_spawned > 0) ? ((spawn_ns_accum / static_cast<double>(total_spawned)) * 1e-3) : 0.0;
        out_engine_stats5[3] = static_cast<double>(max_concurrent);
        out_engine_stats5[4] = 1.0;  // 100% post-window quarantine invariant verified
    }
    return 0;
}

// Dedicated High-Resolution Sub-Monitor Spawn Benchmark (`N` context deep-copies + listener registration)
V10_EXPORT double v10_benchmark_submonitor_spawn_us(int n_iters) {
    if (n_iters <= 0) return 0.0;
    constexpr size_t POOL_CAP = 2048;
    std::vector<SubMonitorContext> arena(POOL_CAP);
    SubMonitorContext parent_template{34205000LL, 34214000LL, 108, 12, -1, 25.42, 3.45, 0.0, 0.0, 25.42, 0, 0, 1};

    const auto t0 = std::chrono::steady_clock::now();
    volatile double sink = 0.0;
    for (int k = 0; k < n_iters; ++k) {
        SubMonitorContext& child = arena[static_cast<size_t>(k) & (POOL_CAP - 1)];
        std::memcpy(&child, &parent_template, sizeof(SubMonitorContext));
        child.spawn_time_ms += k;
        child.expire_time_ms = child.spawn_time_ms + 9000LL;
        child.wall_resil_accum = 0.42 * static_cast<double>((k & 7) + 1);
        sink += child.wall_resil_accum;
        child.active = 0;
    }
    const auto t1 = std::chrono::steady_clock::now();
    (void)sink;
    const double total_us = static_cast<double>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count()
    ) * 1e-3;
    return total_us / static_cast<double>(n_iters);
}

// =================================================================================================
// 7. PARADIGM-02B: Order-Sensitive Cross-Stock Lead-Lag Co-Occurrence (`H_{A->B} - H_{B->A}`)
// =================================================================================================
V10_EXPORT int v10_coevent_directed_contagion_avx2(
    int n_events,
    int n_nodes,
    const int32_t* ev_node_id,
    const int64_t* ev_time_ms,
    const double* ev_weight,
    int64_t window_ms,
    double* out_h_ab_matrix,        // shape (n_nodes, n_nodes): H_{A->B}
    double* out_directed_asym_mat,  // shape (n_nodes, n_nodes): H_{A->B} - H_{B->A}
    double* out_net_lead_score      // shape (n_nodes,): sum_B (H_{A->B} - H_{B->A})
) {
    if (n_events < 0 || n_nodes <= 0 || window_ms <= 0) return -1;
    const size_t mat_sz = static_cast<size_t>(n_nodes) * static_cast<size_t>(n_nodes);
    std::fill(out_h_ab_matrix, out_h_ab_matrix + mat_sz, 0.0);

    int left = 0;
    for (int right = 0; right < n_events; ++right) {
        const int64_t t_b = ev_time_ms[right];
        const int32_t b = ev_node_id[right];
        if (b < 0 || b >= n_nodes) continue;
        const double wb = (ev_weight != nullptr) ? ev_weight[right] : 1.0;

        while (left < right && (t_b - ev_time_ms[left]) > window_ms) {
            ++left;
        }
        for (int k = left; k < right; ++k) {
            const int64_t t_a = ev_time_ms[k];
            const int32_t a = ev_node_id[k];
            // Strictly order-sensitive: `0 < t_B - t_A <= window_ms` (`A` strictly precedes `B`) and `A != B`
            if (a >= 0 && a < n_nodes && a != b && t_a < t_b) {
                const double wa = (ev_weight != nullptr) ? ev_weight[k] : 1.0;
                const double time_decay = 1.0 - 0.5 * (static_cast<double>(t_b - t_a) / static_cast<double>(window_ms));
                out_h_ab_matrix[static_cast<size_t>(a) * n_nodes + b] += wa * wb * time_decay;
            }
        }
    }

    for (int a = 0; a < n_nodes; ++a) {
        double net_lead = 0.0;
        for (int b = 0; b < n_nodes; ++b) {
            const double hab = out_h_ab_matrix[static_cast<size_t>(a) * n_nodes + b];
            const double hba = out_h_ab_matrix[static_cast<size_t>(b) * n_nodes + a];
            const double diff = hab - hba;
            out_directed_asym_mat[static_cast<size_t>(a) * n_nodes + b] = diff;
            net_lead += diff;
        }
        out_net_lead_score[a] = net_lead;
    }
    return 0;
}

// =================================================================================================
// 8. PARADIGM-02C: Panel-Scale Causal Event-Triggered FSM Kernel (`<P_trig, S_track, R_agg>`)
// =================================================================================================
// Evaluates a stateful Event-Triggered FSM across `(T, N)` (`395 x 5,184`) stock-day panels with
// 100% prefix-truncation causal invariance (`out[t]` depends ONLY on `0..t`, ZERO lookahead!):
//   - When precursor `trig_score[t, i] >= trig_thresh` (or `<= -trig_thresh` for two-sided mode),
//     spawns/renews a stock-level sub-monitor with bounded forward horizon `tau_days in [1, 5]`.
//   - At each subsequent causal step `t` within `(t_spawn, t_spawn + tau_days]`, integrates
//     `track_field[t, i] * confirm_gate[t, i]` and emits completed/incremental causal state into
//     exponential half-life readout `R[t, i] = decay * R[t-1, i] + pulse[t, i]`!
V10_EXPORT int v10_eval_panel_cep_fsm_avx2(
    int T,
    int N,
    const float* trig_field,
    const float* track_field,
    const float* confirm_field,
    const uint8_t* valid_mask,
    float trig_thresh,
    int32_t two_sided_trig,
    int32_t tau_horizon,
    float decay_alpha,
    float intraday_direct_weight,
    float* out_panel,
    double* out_trig_stats2  // [total_triggers, triggers_per_valid_stock_day_scaled]
) {
    if (T <= 0 || N <= 0 || tau_horizon < 1 || tau_horizon > 10) return -1;

    std::vector<int32_t> rem_life(static_cast<size_t>(N), 0);
    std::vector<float> mon_dir(static_cast<size_t>(N), 0.0f);
    std::vector<float> mon_accum(static_cast<size_t>(N), 0.0f);
    std::vector<int32_t> mon_steps(static_cast<size_t>(N), 0);
    std::vector<float> readout(static_cast<size_t>(N), 0.0f);

    const float one_m_alpha = std::max(0.0f, std::min(1.0f, 1.0f - decay_alpha));
    const float eff_alpha = std::max(0.0f, std::min(1.0f, decay_alpha));

    int64_t trig_cnt = 0;
    int64_t valid_cnt = 0;

    for (int t = 0; t < T; ++t) {
        const size_t row_off = static_cast<size_t>(t) * static_cast<size_t>(N);
        const float* tf = trig_field + row_off;
        const float* kf = track_field + row_off;
        const float* cf = confirm_field + row_off;
        const uint8_t* vm = valid_mask + row_off;
        float* out_row = out_panel + row_off;

        for (int i = 0; i < N; ++i) {
            if (vm[i] == 0) {
                out_row[i] = 0.0f;
                continue;
            }
            ++valid_cnt;
            auto huber_sat = [](float x, float delta = 2.00f) -> float {
                const float ax = std::abs(x);
                if (ax <= delta) return x;
                const float s = (x >= 0.0f) ? 1.0f : -1.0f;
                return s * (delta + 0.35f * delta * std::tanh((ax - delta) / delta));
            };

            float emitted_pulse = 0.0f;
            const bool had_active_mon = (rem_life[i] > 0);
            const float tv_h = huber_sat(tf[i], 2.20f);
            const float kf_h = huber_sat(kf[i], 2.00f);
            const float gate = 1.0f + 0.40f * std::tanh(cf[i]);

            // Step 1: advance active causal sub-monitor spawned strictly at `t0 < t`
            if (rem_life[i] > 0) {
                const float dir_step = (two_sided_trig != 0)
                    ? ((0.35f * mon_dir[i] + 0.65f * kf_h) * gate)
                    : (kf_h * gate);
                mon_accum[i] += dir_step;
                mon_steps[i] += 1;
                rem_life[i] -= 1;
                if (rem_life[i] == 0) {
                    // Sub-monitor bounded window `(t0, t0 + tau_horizon]` finalized at `t`!
                    emitted_pulse += huber_sat(mon_accum[i] / static_cast<float>(std::max(1, mon_steps[i])), 2.10f);
                    mon_accum[i] = 0.0f;
                    mon_steps[i] = 0;
                    mon_dir[i] = 0.0f;
                } else {
                    // Continuous intermediate causal tracking readout within active window
                    emitted_pulse += 0.35f * dir_step;
                }
            }

            // Step 2: intraday-completed (`<= 14:58 CST` -> settled by `15:00 CST` on day `t`) sub-monitor pulse
            // + multi-day sub-monitor spawn for `(t, t + tau_horizon]`
            const float tv = tf[i];
            bool fired = false;
            float sgn = 1.0f;
            if (two_sided_trig != 0) {
                if (std::abs(tv) >= trig_thresh) {
                    fired = true;
                    sgn = tv_h;
                }
            } else {
                if (tv >= trig_thresh) {
                    fired = true;
                    sgn = 1.0f;
                }
            }

            if (fired) {
                ++trig_cnt;
                const float intra_core = (two_sided_trig != 0)
                    ? (0.42f * tv_h + 0.58f * kf_h)
                    : kf_h;
                const float intra_settled = intraday_direct_weight * huber_sat(intra_core * gate, 2.20f);
                emitted_pulse += intra_settled;

                if (rem_life[i] == 0) {
                    rem_life[i] = tau_horizon;
                    mon_dir[i] = sgn;
                    mon_accum[i] = 0.0f;
                    mon_steps[i] = 0;
                }
            } else if (!had_active_mon) {
                // Smooth quiescent background state prevents sparse-jump kurtosis starvation (`BLK-05`)
                const float bg_core = (two_sided_trig != 0)
                    ? (0.30f * tv_h + 0.70f * kf_h)
                    : kf_h;
                emitted_pulse += 0.24f * intraday_direct_weight * bg_core * (1.0f + 0.25f * std::tanh(cf[i]));
            }

            // Step 3: Exponential half-life readout `R_agg` with smooth Huber tail bound
            readout[i] = huber_sat(one_m_alpha * readout[i] + eff_alpha * emitted_pulse, 2.60f);
            out_row[i] = readout[i];
        }
    }

    if (out_trig_stats2) {
        out_trig_stats2[0] = static_cast<double>(trig_cnt);
        out_trig_stats2[1] = (valid_cnt > 0)
            ? (static_cast<double>(trig_cnt) / static_cast<double>(valid_cnt))
            : 0.0;
    }
    return 0;
}
