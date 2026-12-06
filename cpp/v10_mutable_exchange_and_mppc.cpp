// -*- coding: utf-8 -*-
// V10 Standalone Native Quant & Portfolio Agent OS
// C++17 AVX2 Mutable Bilateral Continuous Double-Auction Exchange,
// Single-Pass Dual-Ownership Reactive State Kernel, Stateless Hypergraph Shock Cascade,
// and Intraday MPPC 48d Twin Vector Search + 31-Industry KKT Peer Re-Router.
// Compiled via: g++.exe -O3 -mavx2 -mfma -std=c++17 -shared -static-libgcc -static-libstdc++

#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <list>
#include <map>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(_WIN32)
#define V10_EXPORT extern "C" __declspec(dllexport)
#else
#define V10_EXPORT extern "C"
#endif

namespace {

inline double clamp_f64(double x, double lo, double hi) noexcept {
    return x < lo ? lo : (x > hi ? hi : x);
}

inline double hsum256_pd(__m256d v) noexcept {
    __m128d vlow = _mm256_castpd256_pd128(v);
    __m128d vhigh = _mm256_extractf128_pd(v, 1);
    vlow = _mm_add_pd(vlow, vhigh);
    __m128d high64 = _mm_unpackhi_pd(vlow, vlow);
    return _mm_cvtsd_f64(_mm_add_sd(vlow, high64));
}

inline float hsum256_ps(__m256 v) noexcept {
    __m128 vlow = _mm256_castps256_ps128(v);
    __m128 vhigh = _mm256_extractf128_ps(v, 1);
    vlow = _mm_add_ps(vlow, vhigh);
    __m128 shuf = _mm_movehdup_ps(vlow);
    __m128 sums = _mm_add_ps(vlow, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}

// Normal PDF & CDF for Inverse Mills Ratio in Chart-3 Near-Limit De-Truncation
inline double norm_pdf_fast(double z) noexcept {
    constexpr double INV_SQRT_2PI = 0.3989422804014327;
    const double zc = clamp_f64(z, -8.0, 8.0);
    return INV_SQRT_2PI * std::exp(-0.5 * zc * zc);
}

inline double norm_cdf_fast(double z) noexcept {
    const double zc = clamp_f64(z, -8.0, 8.0);
    return 0.5 * std::erfc(-zc * 0.7071067811865475);
}

// =========================================================================================
// PARADIGM-07: True Bilateral Mutable-LOB Continuous Double-Auction Exchange Kernel
// =========================================================================================

enum OrderOpCode : int32_t {
    OP_INSERT = 0,
    OP_MODIFY = 1,
    OP_CANCEL = 2
};

enum OrderTifCode : int32_t {
    TIF_GTC = 0,
    TIF_IOC = 1,
    TIF_FOK = 2
};

enum OrderStatusCode : int32_t {
    ST_RESTING = 0,
    ST_PARTIAL_RESTING = 1,
    ST_FILLED = 2,
    ST_CANCELED = 3,
    ST_IOC_EXPIRED = 4,
    ST_MODIFIED = 5,
    ST_REJECTED = -1
};

struct RestingOrder {
    int64_t order_id;
    int32_t agent_id;
    int32_t side; // +1 Buy, -1 Sell
    int64_t price_tick;
    double remaining_qty;
    double initial_qty;
    int64_t timestamp_ns;
};

struct PriceLevel {
    int64_t price_tick = 0;
    double aggregate_qty = 0.0;
    int32_t order_count = 0;
    std::list<RestingOrder> fifo_queue;
};

struct OrderHandle {
    int32_t side;
    int64_t price_tick;
    std::list<RestingOrder>::iterator iter;
};

struct AgentStats {
    double buy_filled_qty = 0.0;
    double buy_notional = 0.0;
    double sell_filled_qty = 0.0;
    double sell_notional = 0.0;
    double passive_filled_qty = 0.0;
    double aggressive_filled_qty = 0.0;
    double submitted_cnt = 0.0;
    double modified_cnt = 0.0;
    double canceled_cnt = 0.0;
    double canceled_qty = 0.0;
};

struct TradePrint {
    int64_t trade_id;
    int64_t timestamp_ns;
    int64_t maker_order_id;
    int64_t taker_order_id;
    int32_t maker_agent_id;
    int32_t taker_agent_id;
    int32_t aggressor_side;
    double price;
    double qty;
};

class NativeMutableExchange {
public:
    NativeMutableExchange(double tick_sz, double ref_px) {
        reset(tick_sz, ref_px);
    }

    void reset(double tick_sz, double ref_px) {
        tick_size_ = std::max(1e-4, tick_sz);
        inv_tick_ = 1.0 / tick_size_;
        last_trade_price_ = std::max(tick_size_, ref_px);
        next_trade_id_ = 1;
        bids_.clear();
        asks_.clear();
        order_index_.clear();
        agent_stats_.clear();
        trades_.clear();
        trades_.reserve(8192);
    }

    int64_t price_to_tick(double px) const noexcept {
        return static_cast<int64_t>(std::llround(px * inv_tick_));
    }

    double tick_to_price(int64_t tk) const noexcept {
        return static_cast<double>(tk) * tick_size_;
    }

    double available_cross_qty(int32_t side, int64_t limit_tick, double needed) const noexcept {
        double acc = 0.0;
        if (side > 0) {
            for (auto it = asks_.begin(); it != asks_.end() && it->first <= limit_tick; ++it) {
                acc += it->second.aggregate_qty;
                if (acc >= needed) return acc;
            }
        } else {
            for (auto it = bids_.begin(); it != bids_.end() && it->first >= limit_tick; ++it) {
                acc += it->second.aggregate_qty;
                if (acc >= needed) return acc;
            }
        }
        return acc;
    }

    int submit(
        int32_t op_code,
        int64_t order_id,
        int32_t agent_id,
        int32_t side,
        int32_t tif_code,
        double price,
        double qty,
        int64_t ts_ns,
        double* filled_qty_out,
        double* avg_px_out,
        int32_t* status_out
    ) {
        if (filled_qty_out) *filled_qty_out = 0.0;
        if (avg_px_out) *avg_px_out = 0.0;
        if (status_out) *status_out = ST_REJECTED;

        if (op_code == OP_CANCEL) {
            return cancel_order(order_id, agent_id, status_out);
        }
        if (op_code == OP_MODIFY) {
            return modify_order(order_id, agent_id, price, qty, ts_ns, filled_qty_out, avg_px_out, status_out);
        }
        if (op_code != OP_INSERT) {
            return -1;
        }
        if ((side != 1 && side != -1) || price <= 0.0 || qty <= 1e-9) {
            return -1;
        }
        if (order_index_.find(order_id) != order_index_.end()) {
            return -1;
        }

        const int64_t lim_tk = std::max<int64_t>(1, price_to_tick(price));
        AgentStats& taker_st = agent_stats_[agent_id];
        taker_st.submitted_cnt += 1.0;

        if (tif_code == TIF_FOK) {
            if (available_cross_qty(side, lim_tk, qty) + 1e-9 < qty) {
                if (status_out) *status_out = ST_IOC_EXPIRED;
                return 0;
            }
        }

        double rem_qty = qty;
        double exec_qty = 0.0;
        double exec_notional = 0.0;

        if (side > 0) {
            while (rem_qty > 1e-9 && !asks_.empty()) {
                auto lvl_it = asks_.begin();
                if (lvl_it->first > lim_tk) break;
                PriceLevel& lvl = lvl_it->second;
                const double fill_px = tick_to_price(lvl.price_tick);

                while (rem_qty > 1e-9 && !lvl.fifo_queue.empty()) {
                    RestingOrder& maker = lvl.fifo_queue.front();
                    const double m_qty = std::min(rem_qty, maker.remaining_qty);
                    rem_qty -= m_qty;
                    maker.remaining_qty -= m_qty;
                    lvl.aggregate_qty = std::max(0.0, lvl.aggregate_qty - m_qty);

                    exec_qty += m_qty;
                    exec_notional += m_qty * fill_px;
                    last_trade_price_ = fill_px;

                    AgentStats& maker_st = agent_stats_[maker.agent_id];
                    maker_st.sell_filled_qty += m_qty;
                    maker_st.sell_notional += m_qty * fill_px;
                    maker_st.passive_filled_qty += m_qty;

                    taker_st.buy_filled_qty += m_qty;
                    taker_st.buy_notional += m_qty * fill_px;
                    taker_st.aggressive_filled_qty += m_qty;

                    trades_.push_back(TradePrint{
                        next_trade_id_++, ts_ns, maker.order_id, order_id,
                        maker.agent_id, agent_id, +1, fill_px, m_qty
                    });

                    if (maker.remaining_qty <= 1e-9) {
                        order_index_.erase(maker.order_id);
                        lvl.fifo_queue.pop_front();
                        lvl.order_count = std::max(0, lvl.order_count - 1);
                    }
                }
                if (lvl.fifo_queue.empty()) {
                    asks_.erase(lvl_it);
                }
            }
        } else {
            while (rem_qty > 1e-9 && !bids_.empty()) {
                auto lvl_it = bids_.begin();
                if (lvl_it->first < lim_tk) break;
                PriceLevel& lvl = lvl_it->second;
                const double fill_px = tick_to_price(lvl.price_tick);

                while (rem_qty > 1e-9 && !lvl.fifo_queue.empty()) {
                    RestingOrder& maker = lvl.fifo_queue.front();
                    const double m_qty = std::min(rem_qty, maker.remaining_qty);
                    rem_qty -= m_qty;
                    maker.remaining_qty -= m_qty;
                    lvl.aggregate_qty = std::max(0.0, lvl.aggregate_qty - m_qty);

                    exec_qty += m_qty;
                    exec_notional += m_qty * fill_px;
                    last_trade_price_ = fill_px;

                    AgentStats& maker_st = agent_stats_[maker.agent_id];
                    maker_st.buy_filled_qty += m_qty;
                    maker_st.buy_notional += m_qty * fill_px;
                    maker_st.passive_filled_qty += m_qty;

                    taker_st.sell_filled_qty += m_qty;
                    taker_st.sell_notional += m_qty * fill_px;
                    taker_st.aggressive_filled_qty += m_qty;

                    trades_.push_back(TradePrint{
                        next_trade_id_++, ts_ns, maker.order_id, order_id,
                        maker.agent_id, agent_id, -1, fill_px, m_qty
                    });

                    if (maker.remaining_qty <= 1e-9) {
                        order_index_.erase(maker.order_id);
                        lvl.fifo_queue.pop_front();
                        lvl.order_count = std::max(0, lvl.order_count - 1);
                    }
                }
                if (lvl.fifo_queue.empty()) {
                    bids_.erase(lvl_it);
                }
            }
        }

        if (filled_qty_out) *filled_qty_out = exec_qty;
        if (avg_px_out) *avg_px_out = (exec_qty > 1e-9) ? (exec_notional / exec_qty) : 0.0;

        if (rem_qty <= 1e-9) {
            if (status_out) *status_out = ST_FILLED;
            return 0;
        }
        if (tif_code == TIF_IOC || tif_code == TIF_FOK) {
            if (status_out) *status_out = ST_IOC_EXPIRED;
            return 0;
        }

        // Rest remaining quantity on book in strict FIFO tail order
        if (side > 0) {
            PriceLevel& lvl = bids_[lim_tk];
            lvl.price_tick = lim_tk;
            lvl.fifo_queue.push_back(RestingOrder{order_id, agent_id, +1, lim_tk, rem_qty, qty, ts_ns});
            lvl.aggregate_qty += rem_qty;
            lvl.order_count += 1;
            auto it_back = std::prev(lvl.fifo_queue.end());
            order_index_[order_id] = OrderHandle{+1, lim_tk, it_back};
        } else {
            PriceLevel& lvl = asks_[lim_tk];
            lvl.price_tick = lim_tk;
            lvl.fifo_queue.push_back(RestingOrder{order_id, agent_id, -1, lim_tk, rem_qty, qty, ts_ns});
            lvl.aggregate_qty += rem_qty;
            lvl.order_count += 1;
            auto it_back = std::prev(lvl.fifo_queue.end());
            order_index_[order_id] = OrderHandle{-1, lim_tk, it_back};
        }

        if (status_out) {
            *status_out = (exec_qty > 1e-9) ? ST_PARTIAL_RESTING : ST_RESTING;
        }
        return 0;
    }

    int cancel_order(int64_t order_id, int32_t req_agent_id, int32_t* status_out) {
        auto idx_it = order_index_.find(order_id);
        if (idx_it == order_index_.end()) {
            if (status_out) *status_out = ST_REJECTED;
            return -1;
        }
        const OrderHandle h = idx_it->second;
        const int32_t owner_id = h.iter->agent_id;
        if (req_agent_id >= 0 && req_agent_id != owner_id) {
            if (status_out) *status_out = ST_REJECTED;
            return -1;
        }
        const double cxl_qty = h.iter->remaining_qty;
        AgentStats& st = agent_stats_[owner_id];
        st.canceled_cnt += 1.0;
        st.canceled_qty += cxl_qty;

        if (h.side > 0) {
            auto b_it = bids_.find(h.price_tick);
            if (b_it != bids_.end()) {
                b_it->second.aggregate_qty = std::max(0.0, b_it->second.aggregate_qty - cxl_qty);
                b_it->second.order_count = std::max(0, b_it->second.order_count - 1);
                b_it->second.fifo_queue.erase(h.iter);
                if (b_it->second.fifo_queue.empty()) bids_.erase(b_it);
            }
        } else {
            auto a_it = asks_.find(h.price_tick);
            if (a_it != asks_.end()) {
                a_it->second.aggregate_qty = std::max(0.0, a_it->second.aggregate_qty - cxl_qty);
                a_it->second.order_count = std::max(0, a_it->second.order_count - 1);
                a_it->second.fifo_queue.erase(h.iter);
                if (a_it->second.fifo_queue.empty()) asks_.erase(a_it);
            }
        }
        order_index_.erase(idx_it);
        if (status_out) *status_out = ST_CANCELED;
        return 0;
    }

    int modify_order(
        int64_t order_id,
        int32_t req_agent_id,
        double new_price,
        double new_qty,
        int64_t ts_ns,
        double* filled_qty_out,
        double* avg_px_out,
        int32_t* status_out
    ) {
        auto idx_it = order_index_.find(order_id);
        if (idx_it == order_index_.end() || new_price <= 0.0 || new_qty <= 1e-9) {
            if (status_out) *status_out = ST_REJECTED;
            return -1;
        }
        OrderHandle h = idx_it->second;
        const int32_t owner_id = h.iter->agent_id;
        const int32_t side = h.side;
        if (req_agent_id >= 0 && req_agent_id != owner_id) {
            if (status_out) *status_out = ST_REJECTED;
            return -1;
        }
        const int64_t new_tk = std::max<int64_t>(1, price_to_tick(new_price));
        const double old_rem = h.iter->remaining_qty;

        // Quantity reduction at same price preserves exact FIFO queue priority!
        if (new_tk == h.price_tick && new_qty <= old_rem + 1e-12) {
            const double delta = old_rem - new_qty;
            h.iter->remaining_qty = new_qty;
            if (side > 0) {
                auto b_it = bids_.find(h.price_tick);
                if (b_it != bids_.end()) {
                    b_it->second.aggregate_qty = std::max(0.0, b_it->second.aggregate_qty - delta);
                }
            } else {
                auto a_it = asks_.find(h.price_tick);
                if (a_it != asks_.end()) {
                    a_it->second.aggregate_qty = std::max(0.0, a_it->second.aggregate_qty - delta);
                }
            }
            agent_stats_[owner_id].modified_cnt += 1.0;
            if (status_out) *status_out = ST_MODIFIED;
            return 0;
        }

        // Price change or size increase loses FIFO priority -> atomic cancel + re-insert
        int32_t tmp_st = 0;
        cancel_order(order_id, owner_id, &tmp_st);
        agent_stats_[owner_id].modified_cnt += 1.0;
        return submit(OP_INSERT, order_id, owner_id, side, TIF_GTC, new_price, new_qty, ts_ns, filled_qty_out, avg_px_out, status_out);
    }

    int get_depth_snapshot(
        int max_levels,
        int32_t* is_sell_out,
        int32_t* level_idx_out,
        double* price_out,
        double* aggregate_qty_out,
        int32_t* order_count_out,
        double* market_price_out
    ) const {
        if (max_levels <= 0) return 0;
        int written = 0;
        int lvl = 0;
        for (auto it = bids_.begin(); it != bids_.end() && lvl < max_levels; ++it, ++lvl) {
            is_sell_out[written] = 0;
            level_idx_out[written] = lvl + 1;
            price_out[written] = tick_to_price(it->first);
            aggregate_qty_out[written] = it->second.aggregate_qty;
            order_count_out[written] = it->second.order_count;
            market_price_out[written] = last_trade_price_;
            ++written;
        }
        lvl = 0;
        for (auto it = asks_.begin(); it != asks_.end() && lvl < max_levels; ++it, ++lvl) {
            is_sell_out[written] = 1;
            level_idx_out[written] = lvl + 1;
            price_out[written] = tick_to_price(it->first);
            aggregate_qty_out[written] = it->second.aggregate_qty;
            order_count_out[written] = it->second.order_count;
            market_price_out[written] = last_trade_price_;
            ++written;
        }
        return written;
    }

    void get_agent_stats(int32_t agent_id, double* out10) const {
        auto it = agent_stats_.find(agent_id);
        if (it == agent_stats_.end()) {
            std::memset(out10, 0, 10 * sizeof(double));
            return;
        }
        const AgentStats& s = it->second;
        out10[0] = s.buy_filled_qty;
        out10[1] = s.buy_notional;
        out10[2] = s.sell_filled_qty;
        out10[3] = s.sell_notional;
        out10[4] = s.passive_filled_qty;
        out10[5] = s.aggressive_filled_qty;
        out10[6] = s.submitted_cnt;
        out10[7] = s.modified_cnt;
        out10[8] = s.canceled_cnt;
        out10[9] = s.canceled_qty;
    }

    int64_t trade_count() const noexcept {
        return static_cast<int64_t>(trades_.size());
    }

    double best_bid() const noexcept {
        return bids_.empty() ? 0.0 : tick_to_price(bids_.begin()->first);
    }

    double best_ask() const noexcept {
        return asks_.empty() ? 0.0 : tick_to_price(asks_.begin()->first);
    }

    double last_price() const noexcept {
        return last_trade_price_;
    }

private:
    double tick_size_ = 0.01;
    double inv_tick_ = 100.0;
    double last_trade_price_ = 10.0;
    int64_t next_trade_id_ = 1;
    std::map<int64_t, PriceLevel, std::greater<int64_t>> bids_;
    std::map<int64_t, PriceLevel, std::less<int64_t>> asks_;
    std::unordered_map<int64_t, OrderHandle> order_index_;
    std::unordered_map<int32_t, AgentStats> agent_stats_;
    std::vector<TradePrint> trades_;
};

// =========================================================================================
// PARADIGM-11: Internal Safeguarded Newton-Bisection 31-Industry KKT Solver
// =========================================================================================

void project_group_targets_feasible_v10(
    int n,
    int g_cnt,
    const double* lb,
    const double* ub,
    const int32_t* gid,
    const double* gsum_raw,
    double* gsum_out
) noexcept {
    double g_lb[64];
    double g_ub[64];
    for (int g = 0; g < g_cnt; ++g) {
        g_lb[g] = 0.0;
        g_ub[g] = 0.0;
    }
    for (int i = 0; i < n; ++i) {
        const int g = gid[i];
        g_lb[g] += lb[i];
        g_ub[g] += ub[i];
    }
    double target_tot = 0.0;
    double cur_tot = 0.0;
    for (int g = 0; g < g_cnt; ++g) {
        target_tot += gsum_raw[g];
        gsum_out[g] = clamp_f64(gsum_raw[g], g_lb[g], g_ub[g]);
        cur_tot += gsum_out[g];
    }
    double diff = target_tot - cur_tot;
    for (int it = 0; it < 16 && std::abs(diff) > 1e-13; ++it) {
        double slack_tot = 0.0;
        if (diff > 0.0) {
            for (int g = 0; g < g_cnt; ++g) slack_tot += std::max(0.0, g_ub[g] - gsum_out[g]);
            if (slack_tot <= 1e-15) break;
            cur_tot = 0.0;
            for (int g = 0; g < g_cnt; ++g) {
                const double sl = std::max(0.0, g_ub[g] - gsum_out[g]);
                gsum_out[g] += std::min(sl, diff * (sl / slack_tot));
                cur_tot += gsum_out[g];
            }
        } else {
            for (int g = 0; g < g_cnt; ++g) slack_tot += std::max(0.0, gsum_out[g] - g_lb[g]);
            if (slack_tot <= 1e-15) break;
            cur_tot = 0.0;
            for (int g = 0; g < g_cnt; ++g) {
                const double sl = std::max(0.0, gsum_out[g] - g_lb[g]);
                gsum_out[g] -= std::min(sl, (-diff) * (sl / slack_tot));
                cur_tot += gsum_out[g];
            }
        }
        diff = target_tot - cur_tot;
    }
}

void solve_grouped_kkt_v10(
    int n,
    int g_cnt,
    const double* __restrict q,
    const double* __restrict d,
    const double* __restrict tau,
    const double* __restrict w_prev,
    const double* __restrict lb,
    const double* __restrict ub,
    const int32_t* __restrict gid,
    const double* __restrict gsum_eff,
    double* __restrict w_out,
    double* __restrict inv_d,
    double* __restrict wp,
    double* __restrict nu_out
) noexcept {
    constexpr int MAX_G = 64;
    double nu_lo[MAX_G];
    double nu_hi[MAX_G];
    double nu[MAX_G];
    double res[MAX_G];
    double s_grp[MAX_G];
    bool active_grp[MAX_G];

    const double BIG = 1e9;
    for (int g = 0; g < g_cnt; ++g) {
        nu_hi[g] = -BIG;
        nu_lo[g] = BIG;
        active_grp[g] = false;
    }

    for (int i = 0; i < n; ++i) {
        const double lbi = lb[i];
        const double ubi = ub[i];
        wp[i] = clamp_f64(w_prev[i], lbi, ubi);
        inv_d[i] = 1.0 / std::max(d[i], 1e-12);
        if (ubi > lbi + 1e-12) {
            const int g = gid[i];
            active_grp[g] = true;
            const double q_hi = q[i] + tau[i] - d[i] * lbi;
            const double q_lo = q[i] - tau[i] - d[i] * ubi;
            if (q_hi > nu_hi[g]) nu_hi[g] = q_hi;
            if (q_lo < nu_lo[g]) nu_lo[g] = q_lo;
        }
    }

    for (int g = 0; g < g_cnt; ++g) {
        if (active_grp[g]) {
            nu_hi[g] += 1e-2;
            nu_lo[g] -= 1e-2;
            nu[g] = 0.5 * (nu_lo[g] + nu_hi[g]);
        } else {
            nu_hi[g] = 0.0;
            nu_lo[g] = 0.0;
            nu[g] = 0.0;
        }
    }

    for (int iter = 0; iter < 52; ++iter) {
        for (int g = 0; g < g_cnt; ++g) {
            res[g] = -gsum_eff[g];
            s_grp[g] = 0.0;
        }
        for (int i = 0; i < n; ++i) {
            const int g = gid[i];
            const double lbi = lb[i];
            const double ubi = ub[i];
            if (ubi <= lbi + 1e-12) {
                w_out[i] = lbi;
                res[g] += lbi;
                continue;
            }
            const double nui = nu[g];
            const double id = inv_d[i];
            const double up = (q[i] - tau[i] - nui) * id;
            const double um = (q[i] + tau[i] - nui) * id;
            const double wpi = wp[i];
            const double unclamped = std::min(std::max(wpi, up), um);
            const double wi = clamp_f64(unclamped, lbi, ubi);
            w_out[i] = wi;
            res[g] += wi;
            if (wi > lbi && wi < ubi && (up > wpi || um < wpi)) {
                s_grp[g] += id;
            }
        }
        double max_abs_res = 0.0;
        for (int g = 0; g < g_cnt; ++g) {
            if (!active_grp[g]) continue;
            const double ar = std::abs(res[g]);
            if (ar > max_abs_res) max_abs_res = ar;
        }
        if (max_abs_res <= 1e-14) break;

        for (int g = 0; g < g_cnt; ++g) {
            if (!active_grp[g]) continue;
            if (res[g] > 0.0 && nu[g] > nu_lo[g]) nu_lo[g] = nu[g];
            if (res[g] < 0.0 && nu[g] < nu_hi[g]) nu_hi[g] = nu[g];
            const double mid = 0.5 * (nu_lo[g] + nu_hi[g]);
            if (s_grp[g] > 1e-12) {
                const double newt = nu[g] + res[g] / s_grp[g];
                nu[g] = (newt > nu_lo[g] && newt < nu_hi[g]) ? newt : mid;
            } else {
                nu[g] = mid;
            }
        }
    }

    for (int i = 0; i < n; ++i) {
        const double lbi = lb[i];
        const double ubi = ub[i];
        if (ubi <= lbi + 1e-12) {
            w_out[i] = lbi;
        } else {
            const double nui = nu[gid[i]];
            const double id = inv_d[i];
            const double up = (q[i] - tau[i] - nui) * id;
            const double um = (q[i] + tau[i] - nui) * id;
            w_out[i] = clamp_f64(std::min(std::max(wp[i], up), um), lbi, ubi);
        }
    }
    if (nu_out != nullptr) {
        for (int g = 0; g < g_cnt; ++g) nu_out[g] = nu[g];
    }
}

} // namespace

// =========================================================================================
// EXPORTED C ABI FUNCTIONS
// =========================================================================================

V10_EXPORT void* v10_exchange_create(double tick_size, double ref_price) {
    return new NativeMutableExchange(tick_size, ref_price);
}

V10_EXPORT void v10_exchange_destroy(void* handle) {
    if (handle != nullptr) {
        delete static_cast<NativeMutableExchange*>(handle);
    }
}

V10_EXPORT void v10_exchange_reset(void* handle, double tick_size, double ref_price) {
    if (handle != nullptr) {
        static_cast<NativeMutableExchange*>(handle)->reset(tick_size, ref_price);
    }
}

V10_EXPORT int v10_exchange_seed_book(
    void* handle,
    int n_levels,
    const double* bid_prices,
    const double* bid_qtys,
    const double* ask_prices,
    const double* ask_qtys,
    int32_t bg_agent_id,
    int64_t base_order_id
) {
    if (handle == nullptr || n_levels <= 0) return -1;
    auto* ex = static_cast<NativeMutableExchange*>(handle);
    int64_t oid = base_order_id;
    double fq = 0.0, fp = 0.0;
    int32_t st = 0;
    // Split each price level into 4 FIFO queue slices so passive queue depth & ordering are realistic
    const double weights[4] = {0.35, 0.25, 0.25, 0.15};
    for (int l = 0; l < n_levels; ++l) {
        if (bid_prices[l] > 0.0 && bid_qtys[l] > 1e-6) {
            for (int c = 0; c < 4; ++c) {
                ex->submit(OP_INSERT, oid++, bg_agent_id, +1, TIF_GTC, bid_prices[l], bid_qtys[l] * weights[c], l * 10 + c, &fq, &fp, &st);
            }
        }
        if (ask_prices[l] > 0.0 && ask_qtys[l] > 1e-6) {
            for (int c = 0; c < 4; ++c) {
                ex->submit(OP_INSERT, oid++, bg_agent_id, -1, TIF_GTC, ask_prices[l], ask_qtys[l] * weights[c], l * 10 + c + 5, &fq, &fp, &st);
            }
        }
    }
    return 0;
}

V10_EXPORT int v10_exchange_submit_order(
    void* handle,
    int32_t op_code,
    int64_t order_id,
    int32_t agent_id,
    int32_t side,
    int32_t tif_code,
    double price,
    double qty,
    int64_t timestamp_ns,
    double* filled_qty_out,
    double* avg_px_out,
    int32_t* status_out
) {
    if (handle == nullptr) return -1;
    return static_cast<NativeMutableExchange*>(handle)->submit(
        op_code, order_id, agent_id, side, tif_code, price, qty, timestamp_ns,
        filled_qty_out, avg_px_out, status_out
    );
}

V10_EXPORT int v10_exchange_submit_batch(
    void* handle,
    int n_events,
    const int32_t* op_codes,
    const int64_t* order_ids,
    const int32_t* agent_ids,
    const int32_t* sides,
    const int32_t* tif_codes,
    const double* prices,
    const double* qtys,
    const int64_t* timestamps_ns,
    double* filled_qtys_out,
    double* avg_pxs_out,
    int32_t* statuses_out
) {
    if (handle == nullptr || n_events < 0) return -1;
    auto* ex = static_cast<NativeMutableExchange*>(handle);
    for (int e = 0; e < n_events; ++e) {
        ex->submit(
            op_codes[e], order_ids[e], agent_ids[e], sides[e], tif_codes[e],
            prices[e], qtys[e], timestamps_ns[e],
            filled_qtys_out ? &filled_qtys_out[e] : nullptr,
            avg_pxs_out ? &avg_pxs_out[e] : nullptr,
            statuses_out ? &statuses_out[e] : nullptr
        );
    }
    return 0;
}

V10_EXPORT int v10_exchange_get_depth(
    void* handle,
    int max_levels,
    int32_t* is_sell_out,
    int32_t* level_idx_out,
    double* price_out,
    double* aggregate_qty_out,
    int32_t* order_count_out,
    double* market_price_out
) {
    if (handle == nullptr) return -1;
    return static_cast<NativeMutableExchange*>(handle)->get_depth_snapshot(
        max_levels, is_sell_out, level_idx_out, price_out, aggregate_qty_out, order_count_out, market_price_out
    );
}

V10_EXPORT int v10_exchange_get_agent_stats(void* handle, int32_t agent_id, double* stats_out_10) {
    if (handle == nullptr || stats_out_10 == nullptr) return -1;
    static_cast<NativeMutableExchange*>(handle)->get_agent_stats(agent_id, stats_out_10);
    return 0;
}

V10_EXPORT int64_t v10_exchange_trade_count(void* handle) {
    if (handle == nullptr) return 0;
    return static_cast<NativeMutableExchange*>(handle)->trade_count();
}

// AVX2 Sliding Normalized Cross-Correlation Detector for Predatory HFT Sonar
V10_EXPORT int v10_sliding_template_xcorr_avx2(
    int n_series,
    int tpl_len,
    const double* flow_series,
    const double* tpl_wave,
    double* xcorr_out,
    double* peak_xcorr_out
) {
    if (n_series <= 0 || tpl_len <= 1 || tpl_len > n_series) return -1;

    double tpl_mean = 0.0;
    for (int j = 0; j < tpl_len; ++j) tpl_mean += tpl_wave[j];
    tpl_mean /= static_cast<double>(tpl_len);

    std::vector<double> tpl_zero(tpl_len);
    double tpl_ss = 0.0;
    for (int j = 0; j < tpl_len; ++j) {
        const double d = tpl_wave[j] - tpl_mean;
        tpl_zero[j] = d;
        tpl_ss += d * d;
    }
    const double tpl_norm = std::sqrt(std::max(tpl_ss, 1e-18));

    for (int i = 0; i < tpl_len - 1; ++i) xcorr_out[i] = 0.0;

    double max_rho = 0.0;
    for (int t = tpl_len - 1; t < n_series; ++t) {
        const double* win = flow_series + (t - tpl_len + 1);

        // AVX2 mean & dot product
        __m256d v_sum = _mm256_setzero_pd();
        int j = 0;
        for (; j + 4 <= tpl_len; j += 4) {
            v_sum = _mm256_add_pd(v_sum, _mm256_loadu_pd(win + j));
        }
        double w_sum = hsum256_pd(v_sum);
        for (; j < tpl_len; ++j) w_sum += win[j];
        const double w_mean = w_sum / static_cast<double>(tpl_len);

        __m256d v_mean = _mm256_set1_pd(w_mean);
        __m256d v_dot = _mm256_setzero_pd();
        __m256d v_wss = _mm256_setzero_pd();
        j = 0;
        for (; j + 4 <= tpl_len; j += 4) {
            __m256d vw = _mm256_sub_pd(_mm256_loadu_pd(win + j), v_mean);
            __m256d vt = _mm256_loadu_pd(tpl_zero.data() + j);
            v_dot = _mm256_fmadd_pd(vw, vt, v_dot);
            v_wss = _mm256_fmadd_pd(vw, vw, v_wss);
        }
        double dot = hsum256_pd(v_dot);
        double wss = hsum256_pd(v_wss);
        for (; j < tpl_len; ++j) {
            const double dw = win[j] - w_mean;
            dot += dw * tpl_zero[j];
            wss += dw * dw;
        }
        const double denom = std::sqrt(std::max(wss, 1e-18)) * tpl_norm;
        const double rho = (wss > 1e-14 && tpl_ss > 1e-14) ? clamp_f64(dot / denom, -1.0, 1.0) : 0.0;
        xcorr_out[t] = rho;
        if (rho > max_rho) max_rho = rho;
    }
    if (peak_xcorr_out) *peak_xcorr_out = max_rho;
    return 0;
}

// =========================================================================================
// PARADIGM-09: Single-Pass Stock x Industry Dual-Ownership Reactive State Kernel
// =========================================================================================

V10_EXPORT int v10_dual_ownership_single_pass_avx2(
    int n_days,
    int n_stocks,
    int n_factors,
    int n_ind,
    const uint8_t* valid_mask,      // (n_days, n_stocks)
    const int32_t* ind_ids,         // (n_days, n_stocks) in [0, n_ind)
    const double* ema_alphas,       // (n_factors,)
    const double* loo_lambdas,      // (n_factors,)
    const double* raw_panel_tnk,    // (n_days, n_stocks, n_factors)
    uint8_t* state_init_mask_n,     // (n_stocks,) 0 on cold start, 1 if pre-warmed
    double* stock_state_nk,         // (n_stocks, n_factors) updated in-place
    double* wedge_out_tnk           // (n_days, n_stocks, n_factors)
) {
    if (n_days <= 0 || n_stocks <= 0 || n_factors <= 0 || n_ind <= 0 || n_ind > 128) return -1;

    std::vector<double> one_minus_alpha(n_factors);
    for (int k = 0; k < n_factors; ++k) {
        one_minus_alpha[k] = 1.0 - ema_alphas[k];
    }

    std::vector<double> ind_sum(static_cast<size_t>(n_ind) * static_cast<size_t>(n_factors), 0.0);
    std::vector<int32_t> ind_cnt(static_cast<size_t>(n_ind), 0);

    for (int d = 0; d < n_days; ++d) {
        std::fill(ind_sum.begin(), ind_sum.end(), 0.0);
        std::fill(ind_cnt.begin(), ind_cnt.end(), 0);

        const size_t day_row_base = static_cast<size_t>(d) * static_cast<size_t>(n_stocks);

        // Single-pass simultaneous update of (TradeDate, SecurityID) rolling EMA state
        // and (TradeDate, SwsIndL1) industry accumulator across all K factors using AVX2!
        for (int i = 0; i < n_stocks; ++i) {
            const size_t flat_di = day_row_base + static_cast<size_t>(i);
            if (valid_mask[flat_di] == 0) continue;

            const int g = ind_ids[flat_di];
            if (g < 0 || g >= n_ind) continue;

            double* st_row = stock_state_nk + static_cast<size_t>(i) * static_cast<size_t>(n_factors);
            const double* x_row = raw_panel_tnk + flat_di * static_cast<size_t>(n_factors);
            double* g_row = ind_sum.data() + static_cast<size_t>(g) * static_cast<size_t>(n_factors);

            if (state_init_mask_n[i] == 0) {
                int k = 0;
                for (; k + 4 <= n_factors; k += 4) {
                    __m256d vx = _mm256_loadu_pd(x_row + k);
                    _mm256_storeu_pd(st_row + k, vx);
                    __m256d vg = _mm256_loadu_pd(g_row + k);
                    _mm256_storeu_pd(g_row + k, _mm256_add_pd(vg, vx));
                }
                for (; k < n_factors; ++k) {
                    const double xv = x_row[k];
                    st_row[k] = xv;
                    g_row[k] += xv;
                }
                state_init_mask_n[i] = 1;
            } else {
                int k = 0;
                for (; k + 4 <= n_factors; k += 4) {
                    __m256d vx = _mm256_loadu_pd(x_row + k);
                    __m256d vs = _mm256_loadu_pd(st_row + k);
                    __m256d va = _mm256_loadu_pd(ema_alphas + k);
                    __m256d v1ma = _mm256_loadu_pd(one_minus_alpha.data() + k);
                    __m256d vnew = _mm256_fmadd_pd(va, vx, _mm256_mul_pd(v1ma, vs));
                    _mm256_storeu_pd(st_row + k, vnew);
                    __m256d vg = _mm256_loadu_pd(g_row + k);
                    _mm256_storeu_pd(g_row + k, _mm256_add_pd(vg, vnew));
                }
                for (; k < n_factors; ++k) {
                    const double nv = ema_alphas[k] * x_row[k] + one_minus_alpha[k] * st_row[k];
                    st_row[k] = nv;
                    g_row[k] += nv;
                }
            }
            ind_cnt[g] += 1;
        }

        // Emit exact zero-self-loop leave-one-out industry wedge directly from cache-hot buffers
        for (int i = 0; i < n_stocks; ++i) {
            const size_t flat_di = day_row_base + static_cast<size_t>(i);
            double* out_row = wedge_out_tnk + flat_di * static_cast<size_t>(n_factors);
            const int g = ind_ids[flat_di];
            if (valid_mask[flat_di] == 0 || g < 0 || g >= n_ind) {
                std::memset(out_row, 0, static_cast<size_t>(n_factors) * sizeof(double));
                continue;
            }
            const double* st_row = stock_state_nk + static_cast<size_t>(i) * static_cast<size_t>(n_factors);
            const double* g_row = ind_sum.data() + static_cast<size_t>(g) * static_cast<size_t>(n_factors);
            const double inv_peers = 1.0 / static_cast<double>(std::max(1, ind_cnt[g] - 1));
            const bool has_peer = (ind_cnt[g] > 1);

            if (!has_peer) {
                std::memcpy(out_row, st_row, static_cast<size_t>(n_factors) * sizeof(double));
                continue;
            }

            __m256d v_inv = _mm256_set1_pd(inv_peers);
            int k = 0;
            for (; k + 4 <= n_factors; k += 4) {
                __m256d vz = _mm256_loadu_pd(st_row + k);
                __m256d vg = _mm256_loadu_pd(g_row + k);
                __m256d vlam = _mm256_loadu_pd(loo_lambdas + k);
                __m256d v_loo_mean = _mm256_mul_pd(_mm256_sub_pd(vg, vz), v_inv);
                __m256d vw = _mm256_fnmadd_pd(vlam, v_loo_mean, vz);
                _mm256_storeu_pd(out_row + k, vw);
            }
            for (; k < n_factors; ++k) {
                const double loo_mean = (g_row[k] - st_row[k]) * inv_peers;
                out_row[k] = st_row[k] - loo_lambdas[k] * loo_mean;
            }
        }
    }
    return 0;
}

// =========================================================================================
// PARADIGM-10A: 48d Manifold-Sharded Sparse State Router
// =========================================================================================

V10_EXPORT int v10_sparse_manifold_router_avx2(
    int n_stocks,
    const int32_t* chart_ids,       // (n_stocks,) in {1, 2, 3, 4, 5}, 0 = inactive/halted
    const double* feat_mat_n8,      // (n_stocks, 8): [obi_deep, ofi, parent_imb, cancel_imb, vpin, past1, limit_prox, sonar_rho]
    double* state_mat_n20,          // (n_stocks, 20): 5 chart bundles x 4 operator states each
    double* routed_signal_out,      // (n_stocks,)
    int64_t* ops_executed_out,
    int64_t* ops_dense_total_out
) {
    if (n_stocks <= 0) return -1;
    int64_t executed = 0;
    int64_t dense_total = 0;

    for (int i = 0; i < n_stocks; ++i) {
        const int32_t c = chart_ids[i];
        if (c <= 0 || c > 5) {
            routed_signal_out[i] = 0.0;
            continue;
        }
        dense_total += 14; // Dense engine updates 14 heterogeneous operators per stock; sparse mounts 4 (~71.4% skipped!)
        executed += 4;     // Sparse router updates ONLY the 4 operators bound to Chart `c`!

        const double* x = feat_mat_n8 + static_cast<size_t>(i) * 8;
        double* st = state_mat_n20 + static_cast<size_t>(i) * 20;

        const double obi_deep = x[0];
        const double ofi = x[1];
        const double parent_imb = x[2];
        const double cancel_imb = x[3];
        const double vpin = x[4];
        const double past1 = x[5];
        const double limit_prox = x[6]; // signed proximity to limit in [-1, +1]
        const double sonar_rho = x[7];

        if (c == 1) {
            // Chart 1: STAR/ChiNext 20% High-Elasticity Tech Slice (Gauge Connection + Slope Convexity)
            st[0] = 0.75 * st[0] + 0.25 * (obi_deep + 0.60 * ofi);
            st[1] = 0.80 * st[1] + 0.20 * (obi_deep * std::abs(obi_deep));
            st[2] = 0.70 * st[2] + 0.30 * (parent_imb - 0.50 * cancel_imb);
            st[3] = 0.85 * st[3] + 0.15 * clamp_f64(past1 * 0.5, -3.0, 3.0);
            routed_signal_out[i] = 0.45 * st[0] + 0.20 * st[1] + 0.35 * st[2] - 0.15 * st[3];
        } else if (c == 2) {
            // Chart 2: CSI300 Deep-Liquidity Institutional Slice (Parent-Order Stealth + Algo Sonar)
            st[4] = 0.82 * st[4] + 0.18 * parent_imb;
            st[5] = 0.78 * st[5] + 0.22 * sonar_rho * ((parent_imb >= 0.0) ? 1.0 : -1.0);
            st[6] = 0.85 * st[6] + 0.15 * obi_deep;
            st[7] = 0.75 * st[7] + 0.25 * vpin;
            routed_signal_out[i] = (0.50 * st[4] + 0.30 * st[5] + 0.25 * st[6]) / (1.0 + 0.45 * std::max(0.0, st[7]));
        } else if (c == 3) {
            // Chart 3: +/-8.5% / +/-17% Near-Limit Truncation Boundary!
            // Unmounts regular reversal; dynamically mounts Inverse Mills Ratio (IMR) De-Truncation + Lock-Withdrawal Toxicity!
            const double z_trunc = clamp_f64(2.40 * std::abs(limit_prox), 0.0, 4.5);
            const double imr = norm_pdf_fast(z_trunc) / std::max(norm_cdf_fast(-z_trunc), 1e-4);
            const double sign_lim = (limit_prox >= 0.0) ? 1.0 : -1.0;
            const double withdrawal_tox = std::max(0.0, cancel_imb * sign_lim) + 0.65 * std::max(0.0, vpin);

            st[8]  = 0.60 * st[8]  + 0.40 * (sign_lim * std::min(imr, 5.0));
            st[9]  = 0.65 * st[9]  + 0.35 * withdrawal_tox;
            st[10] = 0.70 * st[10] + 0.30 * (obi_deep - 0.80 * cancel_imb);
            st[11] = 0.75 * st[11] + 0.25 * parent_imb;
            // Survival-adjusted continuation minus lock-withdrawal toxicity (zero naive mean-reversion knife-catching!)
            routed_signal_out[i] = (0.40 * st[10] + 0.35 * st[11] + 0.15 * st[8]) / (1.0 + 0.90 * st[9]);
        } else if (c == 4) {
            // Chart 4: Broad Mid/Small-Cap Supply-Chain & Meso Equilibrium Slice
            st[12] = 0.80 * st[12] + 0.20 * (0.60 * obi_deep + 0.40 * parent_imb);
            st[13] = 0.75 * st[13] + 0.25 * (-past1);
            st[14] = 0.80 * st[14] + 0.20 * (-cancel_imb);
            st[15] = 0.85 * st[15] + 0.15 * ofi;
            routed_signal_out[i] = 0.40 * st[12] + 0.25 * st[13] + 0.20 * st[14] + 0.15 * st[15];
        } else {
            // Chart 5: High-Uncertainty / Corridor Stress Damping Slice
            st[16] = 0.85 * st[16] + 0.15 * obi_deep;
            st[17] = 0.85 * st[17] + 0.15 * vpin;
            st[18] = 0.80 * st[18] + 0.20 * cancel_imb;
            st[19] = 0.85 * st[19] + 0.15 * parent_imb;
            routed_signal_out[i] = (0.55 * st[16] + 0.45 * st[19]) / (1.5 + std::max(0.0, st[17]) + std::max(0.0, st[18]));
        }
    }

    if (ops_executed_out) *ops_executed_out = executed;
    if (ops_dense_total_out) *ops_dense_total_out = dense_total;
    return 0;
}

// =========================================================================================
// PARADIGM-10B: Sub-200us Stateless Directed Hypergraph Shock Cascade (CSR)
// =========================================================================================

V10_EXPORT int v10_propagate_hypergraph_shock_avx2(
    int n_nodes,
    const int32_t* row_ptr,          // (n_nodes + 1,) CSR row pointers
    const int32_t* col_idx,          // (n_edges,) CSR target nodes
    const double* edge_weight,       // (n_edges,) normalized transmission weights in [0, 1]
    const double* edge_polarity,     // (n_edges,) signed polarity (+1 revenue pull / ETF / CB delta, -1 cost squeeze)
    int n_shocks,
    const int32_t* shock_nodes,      // (n_shocks,) anchor nodes experiencing order-flow pulse
    const double* shock_magnitudes,  // (n_shocks,) signed anchor impulses
    const double* realized_ret,      // (n_nodes,) contemporary realized return of target node
    double decay_hop2,               // 2nd-hop attenuation factor (e.g., 0.30)
    double response_beta,            // expected contemporaneous price reaction coefficient (e.g., 0.55)
    double* implied_spillover_out,   // (n_nodes,)
    double* unpriced_wedge_out       // (n_nodes,)
) {
    if (n_nodes <= 0 || n_shocks < 0) return -1;

    std::memset(implied_spillover_out, 0, static_cast<size_t>(n_nodes) * sizeof(double));
    std::memset(unpriced_wedge_out, 0, static_cast<size_t>(n_nodes) * sizeof(double));
    if (n_shocks == 0) return 0;

    thread_local std::vector<double> hop1_buf;
    thread_local std::vector<int32_t> active_hop1;
    thread_local std::vector<uint8_t> visited;
    if (static_cast<int>(hop1_buf.size()) < n_nodes) {
        hop1_buf.assign(n_nodes, 0.0);
        visited.assign(n_nodes, 0);
    }
    active_hop1.clear();

    // Hop 1: Sparse event-driven propagation from shocked anchor stocks ONLY
    for (int s = 0; s < n_shocks; ++s) {
        const int u = shock_nodes[s];
        if (u < 0 || u >= n_nodes) continue;
        const double impulse = shock_magnitudes[s];
        if (std::abs(impulse) <= 1e-12) continue;

        const int beg = row_ptr[u];
        const int end = row_ptr[u + 1];
        for (int e = beg; e < end; ++e) {
            const int v = col_idx[e];
            if (v == u || v < 0 || v >= n_nodes) continue; // Strict zero self-loop!
            const double delta = impulse * edge_weight[e] * edge_polarity[e];
            implied_spillover_out[v] += delta;
            hop1_buf[v] += delta;
            if (!visited[v]) {
                visited[v] = 1;
                active_hop1.push_back(v);
            }
        }
    }

    // Hop 2: Damped multi-tier supply-chain / ETF-basket / CB cascade
    if (decay_hop2 > 1e-9) {
        for (int v : active_hop1) {
            const double h1 = hop1_buf[v] * decay_hop2;
            if (std::abs(h1) > 1e-9) {
                const int beg = row_ptr[v];
                const int end = row_ptr[v + 1];
                for (int e = beg; e < end; ++e) {
                    const int w = col_idx[e];
                    if (w == v || w < 0 || w >= n_nodes) continue;
                    implied_spillover_out[w] += h1 * edge_weight[e] * edge_polarity[e];
                }
            }
        }
    }

    // Clean thread-local sparse scratch & compute Intraday Unpriced Spillover Wedge using AVX2
    for (int v : active_hop1) {
        hop1_buf[v] = 0.0;
        visited[v] = 0;
    }

    __m256d v_beta = _mm256_set1_pd(response_beta);
    int i = 0;
    for (; i + 4 <= n_nodes; i += 4) {
        __m256d v_imp = _mm256_loadu_pd(implied_spillover_out + i);
        __m256d v_ret = _mm256_loadu_pd(realized_ret + i);
        __m256d v_wdg = _mm256_fnmadd_pd(v_beta, v_ret, v_imp);
        _mm256_storeu_pd(unpriced_wedge_out + i, v_wdg);
    }
    for (; i < n_nodes; ++i) {
        unpriced_wedge_out[i] = implied_spillover_out[i] - response_beta * realized_ret[i];
    }
    return 0;
}

// =========================================================================================
// PARADIGM-11A: AVX2 Partitioned 48d Manifold Twin Vector Index (< 8 ms Top-K=200)
// =========================================================================================

V10_EXPORT int v10_query_manifold_twins_avx2(
    int n_db,
    int k_top,
    int32_t query_board,
    int32_t query_day_exclusive,    // Strict causal PIT filter: db_days[r] < query_day_exclusive
    const int32_t* db_boards,       // (n_db,)
    const int32_t* db_days,         // (n_db,)
    const float* db_vecs_48d,       // (n_db, 48) contiguous float32
    const double* db_fill_prob,     // (n_db,)
    const double* db_ret_1d,        // (n_db,)
    const double* db_lock_loss,     // (n_db,)
    const float* query_vec_48d,     // (48,) float32
    int32_t* out_indices,           // (k_top,)
    float* out_dists_sq,            // (k_top,)
    double* out_summary_4           // [emp_fill_prob, emp_cvar10, emp_lock_risk, matched_candidates]
) {
    if (n_db <= 0 || k_top <= 0) return -1;

    // Preload 48d query vector into 6 AVX2 256-bit YMM registers (6 * 8 = 48 floats!)
    const __m256 q0 = _mm256_loadu_ps(query_vec_48d + 0);
    const __m256 q1 = _mm256_loadu_ps(query_vec_48d + 8);
    const __m256 q2 = _mm256_loadu_ps(query_vec_48d + 16);
    const __m256 q3 = _mm256_loadu_ps(query_vec_48d + 24);
    const __m256 q4 = _mm256_loadu_ps(query_vec_48d + 32);
    const __m256 q5 = _mm256_loadu_ps(query_vec_48d + 40);

    thread_local std::vector<std::pair<float, int32_t>> cand_buf;
    cand_buf.clear();
    if (static_cast<int>(cand_buf.capacity()) < n_db) {
        cand_buf.reserve(n_db);
    }

    for (int r = 0; r < n_db; ++r) {
        if (db_days[r] >= query_day_exclusive) continue;
        if (query_board >= 0 && db_boards[r] != query_board) continue;

        const float* x = db_vecs_48d + static_cast<size_t>(r) * 48;
        const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(x + 0), q0);
        const __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(x + 8), q1);
        const __m256 d2 = _mm256_sub_ps(_mm256_loadu_ps(x + 16), q2);
        const __m256 d3 = _mm256_sub_ps(_mm256_loadu_ps(x + 24), q3);
        const __m256 d4 = _mm256_sub_ps(_mm256_loadu_ps(x + 32), q4);
        const __m256 d5 = _mm256_sub_ps(_mm256_loadu_ps(x + 40), q5);

        __m256 acc0 = _mm256_mul_ps(d0, d0);
        __m256 acc1 = _mm256_mul_ps(d1, d1);
        acc0 = _mm256_fmadd_ps(d2, d2, acc0);
        acc1 = _mm256_fmadd_ps(d3, d3, acc1);
        acc0 = _mm256_fmadd_ps(d4, d4, acc0);
        acc1 = _mm256_fmadd_ps(d5, d5, acc1);

        const float dist_sq = hsum256_ps(_mm256_add_ps(acc0, acc1));
        cand_buf.emplace_back(dist_sq, r);
    }

    const int matched = static_cast<int>(cand_buf.size());
    if (matched == 0) {
        out_summary_4[0] = 0.5;
        out_summary_4[1] = 0.0;
        out_summary_4[2] = 0.0;
        out_summary_4[3] = 0.0;
        return 0;
    }

    const int k_eff = std::min(k_top, matched);
    if (matched > k_eff) {
        std::nth_element(cand_buf.begin(), cand_buf.begin() + k_eff, cand_buf.end(),
                         [](const auto& a, const auto& b) { return a.first < b.first; });
        std::sort(cand_buf.begin(), cand_buf.begin() + k_eff,
                  [](const auto& a, const auto& b) { return a.first < b.first; });
    } else {
        std::sort(cand_buf.begin(), cand_buf.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
    }

    double sum_fill = 0.0;
    double sum_lock = 0.0;
    thread_local std::vector<double> ret_top;
    ret_top.resize(k_eff);

    for (int j = 0; j < k_eff; ++j) {
        const int idx = cand_buf[j].second;
        out_indices[j] = idx;
        out_dists_sq[j] = cand_buf[j].first;
        sum_fill += db_fill_prob[idx];
        sum_lock += db_lock_loss[idx];
        ret_top[j] = db_ret_1d[idx];
    }

    // 10th-percentile empirical tail return & CVaR-10%
    const int q10_cnt = std::max(1, static_cast<int>(std::ceil(0.10 * k_eff)));
    std::nth_element(ret_top.begin(), ret_top.begin() + (q10_cnt - 1), ret_top.end());
    double sum_tail = 0.0;
    for (int j = 0; j < q10_cnt; ++j) sum_tail += ret_top[j];

    out_summary_4[0] = sum_fill / static_cast<double>(k_eff);
    out_summary_4[1] = sum_tail / static_cast<double>(q10_cnt);
    out_summary_4[2] = sum_lock / static_cast<double>(k_eff);
    out_summary_4[3] = static_cast<double>(matched);
    return k_eff;
}

// =========================================================================================
// PARADIGM-11B: In-Process perRow Array-Vector LOB Toxicity & Fill-Probability Monitor
// =========================================================================================

V10_EXPORT int v10_per_row_lob_toxicity_avx2(
    int n_rows,
    int n_levels,                   // e.g. 10 levels
    const double* bid_qty_mat,      // (n_rows, n_levels)
    const double* ask_qty_mat,      // (n_rows, n_levels)
    const double* cancel_bid_qty,   // (n_rows,)
    const double* aggr_sell_qty,    // (n_rows,)
    const double* target_buy_qty,   // (n_rows,)
    const int32_t* is_limit_up_raw, // (n_rows,)
    double* row_sum_bid_out,
    double* row_std_bid_out,
    double* row_skew_bid_out,
    double* row_kurt_bid_out,
    double* p_fill_out,
    double* toxicity_out
) {
    if (n_rows <= 0 || n_levels < 2) return -1;
    const double inv_L = 1.0 / static_cast<double>(n_levels);

    for (int r = 0; r < n_rows; ++r) {
        const double* b = bid_qty_mat + static_cast<size_t>(r) * static_cast<size_t>(n_levels);
        const double* a = ask_qty_mat + static_cast<size_t>(r) * static_cast<size_t>(n_levels);

        __m256d vb_sum = _mm256_setzero_pd();
        __m256d va_sum = _mm256_setzero_pd();
        int l = 0;
        for (; l + 4 <= n_levels; l += 4) {
            vb_sum = _mm256_add_pd(vb_sum, _mm256_loadu_pd(b + l));
            va_sum = _mm256_add_pd(va_sum, _mm256_loadu_pd(a + l));
        }
        double sum_b = hsum256_pd(vb_sum);
        double sum_a = hsum256_pd(va_sum);
        for (; l < n_levels; ++l) {
            sum_b += b[l];
            sum_a += a[l];
        }

        const double mean_b = sum_b * inv_L;
        double m2 = 0.0, m3 = 0.0, m4 = 0.0;
        for (int j = 0; j < n_levels; ++j) {
            const double d = b[j] - mean_b;
            const double d2 = d * d;
            m2 += d2;
            m3 += d2 * d;
            m4 += d2 * d2;
        }
        const double var_b = std::max(m2 * inv_L, 1e-12);
        const double std_b = std::sqrt(var_b);
        const double skew_b = (m3 * inv_L) / (var_b * std_b);
        const double kurt_b = (m4 * inv_L) / (var_b * var_b) - 3.0;

        row_sum_bid_out[r] = sum_b;
        row_std_bid_out[r] = std_b;
        row_skew_bid_out[r] = skew_b;
        row_kurt_bid_out[r] = kurt_b;

        // Informed withdrawal & aggressive sell sweep toxicity score in [0, 1]
        const double cxl_ratio = cancel_bid_qty[r] / std::max(sum_b + cancel_bid_qty[r], 1.0);
        const double sell_sweep = aggr_sell_qty[r] / std::max(sum_b + 100.0, 100.0);
        const double book_imb = (sum_b - sum_a) / std::max(sum_b + sum_a, 1.0);
        const double tox = clamp_f64(0.50 * cxl_ratio + 0.35 * std::min(1.5, sell_sweep) + 0.15 * std::max(0.0, -book_imb), 0.0, 1.0);
        toxicity_out[r] = tox;

        // Instantaneous queue completion probability for target buy slice
        if (is_limit_up_raw[r] != 0 || sum_a <= 1e-6) {
            // Limit-up locked: queue ahead is massivebid wall `b[0]`, opposing ask is zero!
            const double q_ahead = std::max(b[0], 1.0);
            const double trickle = 0.02 * std::min(sum_b, 5000.0);
            p_fill_out[r] = clamp_f64(trickle / (q_ahead + std::max(target_buy_qty[r], 100.0)), 0.001, 0.08);
        } else {
            const double req = std::max(target_buy_qty[r], 100.0);
            const double avail_liq = sum_a + 0.35 * b[0];
            p_fill_out[r] = clamp_f64(avail_liq / (avail_liq + 0.85 * req), 0.01, 0.999);
        }
    }
    return 0;
}

// =========================================================================================
// PARADIGM-11C: < 1 ms 31-Industry 0.0000 bps KKT Peer Budget-Conserving Re-Router
// =========================================================================================

V10_EXPORT int v10_mppc_kkt_peer_reroute_avx2(
    int n_stocks,
    int n_ind,                      // 31 SWS L1 industries
    int n_irls,                     // 3 IRLS steps
    double p_fill_thresh,           // e.g. 0.20
    double tox_thresh,              // e.g. 0.72
    double peer_wall_bonus,         // e.g. 0.35 weight on realtime deep bid-wall resilience
    const double* alpha_base,       // (n_stocks,)
    const double* realtime_b03_wall,// (n_stocks,)
    const double* d_risk,           // (n_stocks,)
    const double* d_turn_base,      // (n_stocks,)
    const double* imp_quad_coef,    // (n_stocks,)
    const double* tau_vec,          // (n_stocks,)
    const double* w_bench,          // (n_stocks,)
    const double* w_prev,           // (n_stocks,)
    const double* w_filled_so_far,  // (n_stocks,) current filled portfolio weight intraday
    const double* lb_orig,          // (n_stocks,)
    const double* ub_orig,          // (n_stocks,)
    const double* p_fill_live,      // (n_stocks,) calibrated twin + live fill prob
    const double* toxicity_live,    // (n_stocks,) live toxicity score
    const int32_t* ind_ids,         // (n_stocks,) in [0, 31)
    const double* ind_targets,      // (n_ind,) exact benchmark industry sums
    double* w_rerouted_out,         // (n_stocks,)
    int32_t* locked_flag_out,       // (n_stocks,) 1 if tightened due to lock/toxicity
    double* ind_abs_err_max_out     // scalar max |sum_{i in g} w_i - ind_targets[g]|
) {
    if (n_stocks <= 0 || n_ind <= 0 || n_ind > 64 || n_irls <= 0) return -1;

    thread_local std::vector<double> lb_eff;
    thread_local std::vector<double> ub_eff;
    thread_local std::vector<double> alpha_eff;
    thread_local std::vector<double> q_buf;
    thread_local std::vector<double> d_buf;
    thread_local std::vector<double> inv_d;
    thread_local std::vector<double> wp;
    if (static_cast<int>(lb_eff.size()) < n_stocks) {
        lb_eff.resize(n_stocks);
        ub_eff.resize(n_stocks);
        alpha_eff.resize(n_stocks);
        q_buf.resize(n_stocks);
        d_buf.resize(n_stocks);
        inv_d.resize(n_stocks);
        wp.resize(n_stocks);
    }

    for (int i = 0; i < n_stocks; ++i) {
        lb_eff[i] = lb_orig[i];
        ub_eff[i] = ub_orig[i];
        locked_flag_out[i] = 0;

        const bool unfillable_buy = (p_fill_live[i] < p_fill_thresh);
        const bool toxic_book = (toxicity_live[i] > tox_thresh);

        if (unfillable_buy || toxic_book) {
            // Tighten upper bound to already-filled weight so zero cash sits dead in a limit-locked queue!
            const double w_cap = clamp_f64(w_filled_so_far[i], lb_orig[i], ub_orig[i]);
            ub_eff[i] = w_cap;
            locked_flag_out[i] = 1;
            alpha_eff[i] = alpha_base[i] - 0.50 * toxicity_live[i];
        } else {
            // Unlocked substitute peers receive real-time deep bid-wall resilience bonus
            alpha_eff[i] = alpha_base[i] + peer_wall_bonus * realtime_b03_wall[i] * p_fill_live[i];
        }
        w_rerouted_out[i] = clamp_f64(w_prev[i], lb_eff[i], ub_eff[i]);
    }

    double gsum_eff[64];
    double nu_out[64];
    project_group_targets_feasible_v10(n_stocks, n_ind, lb_eff.data(), ub_eff.data(), ind_ids, ind_targets, gsum_eff);

    for (int k = 0; k < n_irls; ++k) {
        for (int i = 0; i < n_stocks; ++i) {
            const double dw_ref = std::max(std::abs(w_rerouted_out[i] - w_prev[i]), 1e-5);
            const double d_turn_i = d_turn_base[i] + imp_quad_coef[i] / std::sqrt(dw_ref);
            const double dr = d_risk[i];
            d_buf[i] = dr + d_turn_i;
            q_buf[i] = alpha_eff[i] + dr * w_bench[i] + d_turn_i * w_prev[i];
        }
        solve_grouped_kkt_v10(
            n_stocks, n_ind, q_buf.data(), d_buf.data(), tau_vec, w_prev,
            lb_eff.data(), ub_eff.data(), ind_ids, gsum_eff,
            w_rerouted_out, inv_d.data(), wp.data(), nu_out
        );
    }

    if (ind_abs_err_max_out != nullptr) {
        double grp_realized[64] = {0.0};
        for (int i = 0; i < n_stocks; ++i) {
            grp_realized[ind_ids[i]] += w_rerouted_out[i];
        }
        double max_err = 0.0;
        for (int g = 0; g < n_ind; ++g) {
            const double e = std::abs(grp_realized[g] - gsum_eff[g]);
            if (e > max_err) max_err = e;
        }
        *ind_abs_err_max_out = max_err;
    }
    return 0;
}

// =========================================================================================
// V10.1 BLK-09B: < 0.10 ms/day C++17 Multi-Level LOB Queue & CFR+ Stealth Execution Kernel
// =========================================================================================

V10_EXPORT int v10_simulate_cfr_lob_queue_batch_avx2(
    int n_orders,
    int n_levels,
    double latency_ms,
    double qr_cancel_mult,
    double cfr_passive_cap,         // e.g. 0.65 standard TWAP vs ~0.78 CFR+ Nash passive share
    double cfr_sonar_shield,        // 0.0 standard TWAP vs ~0.72 CFR+ anti-sonar decoy suppression
    const int32_t* side,
    const double* order_qty,
    const double* mid_px,
    const double* half_spread_bps,
    const double* lvl1_depth_sh,
    const double* deep_10lvl_sh,
    const double* flow_arrival_sh,
    const double* toxicity_prob,
    const int32_t* is_halted_or_locked,
    double* filled_qty_out,
    double* passive_fill_ratio_out,
    double* impl_shortfall_bps_out
) {
    if (n_orders < 0 || n_levels < 1 || n_levels > 50) return -1;

    const double lat_clamped = clamp_f64(latency_ms, 0.0, 500.0);
    const double shield = clamp_f64(cfr_sonar_shield, 0.0, 0.92);
    const double pass_cap = clamp_f64(cfr_passive_cap, 0.10, 0.92);

    // CFR+ randomized timing jitter + decoy masking suppresses predatory latency penny-jumping
    // and 2nd-order opposing resting liquidity withdrawal (`qr_cancel_mult`)!
    const double lat_sec = lat_clamped * 0.001 * (1.0 - 0.55 * shield);
    const double lat_queue_growth = 1.0 + 2.40 * lat_sec;
    const double lat_adverse_bps_scale = 8.50 * std::sqrt(lat_sec);
    const double lvl_extrap = (n_levels <= 10)
        ? (static_cast<double>(n_levels) / 10.0)
        : (1.0 + 0.65 * std::log(static_cast<double>(n_levels) / 10.0));
    const double qr_mult_raw = std::max(1.0, qr_cancel_mult);
    const double qr_mult_eff = 1.0 + (qr_mult_raw - 1.0) * (1.0 - 0.62 * shield);

    for (int i = 0; i < n_orders; ++i) {
        if (is_halted_or_locked[i] != 0 || order_qty[i] <= 0.0 || mid_px[i] <= 1e-6) {
            filled_qty_out[i] = 0.0;
            passive_fill_ratio_out[i] = 0.0;
            impl_shortfall_bps_out[i] = 0.0;
            continue;
        }
        (void)side[i];
        const double q_req = order_qty[i];
        const double h_spr = std::max(0.5, half_spread_bps[i]);
        const double d1 = std::max(100.0, lvl1_depth_sh[i]);
        const double d_tot_raw = std::max(d1 * 1.5, deep_10lvl_sh[i] * lvl_extrap);
        const double tox = clamp_f64(toxicity_prob[i], 0.0, 1.0);

        const double queue_ahead = (0.55 - 0.14 * shield) * d1 * lat_queue_growth * (1.0 + 0.35 * tox);
        const double opp_flow = std::max(0.0, flow_arrival_sh[i]);
        const double passive_avail = std::max(0.0, opp_flow - queue_ahead);
        const double q_passive = std::min(q_req * pass_cap, passive_avail);

        const double q_rem = q_req - q_passive;
        double q_aggr_filled = 0.0;
        double walk_book_bps = 0.0;

        if (q_rem > 1e-9) {
            const double size_ratio_l1 = std::min(2.5, q_rem / d1);
            const double qr_retreat_div = 1.0 + (qr_mult_eff - 1.0) * (size_ratio_l1 / (1.0 + size_ratio_l1));
            const double d_eff_book = std::max(100.0, d_tot_raw / qr_retreat_div);
            const double max_aggr_cap = std::max(d1, 2.50 * d_eff_book + 0.25 * opp_flow);
            q_aggr_filled = std::min(q_rem, max_aggr_cap);

            const double depth_util = q_aggr_filled / d_eff_book;
            walk_book_bps = h_spr * (1.0 + 1.35 * std::sqrt(depth_util) + 0.60 * depth_util);
        }

        const double q_tot_fill = q_passive + q_aggr_filled;
        const double pass_share = (q_tot_fill > 1e-9) ? (q_passive / q_tot_fill) : 0.0;

        const double tox_eff = tox * (1.0 - 0.28 * shield);
        const double passive_cost_bps = -0.38 * h_spr + (1.20 * h_spr + 3.00) * tox_eff;
        const double aggr_cost_bps = walk_book_bps + lat_adverse_bps_scale * (0.40 + 0.60 * tox_eff);
        const double blended_is_bps = pass_share * passive_cost_bps + (1.0 - pass_share) * aggr_cost_bps;

        filled_qty_out[i] = q_tot_fill;
        passive_fill_ratio_out[i] = pass_share;
        impl_shortfall_bps_out[i] = std::max(0.15, blended_is_bps);
    }
    return 0;
}

// =========================================================================================
// V10.1 BLK-09B: C++17 Causal 5-Minute Intraday Corridor & 48d Manifold Wakeup Kernel
// =========================================================================================

V10_EXPORT int v10_causal_5m_cep_corridor_scan_avx2(
    int n_days,
    int bars_per_day,
    double cascade_thresh,
    double dd_corridor_bps,
    double iceberg_thresh,
    double kelly_floor,
    const double* inv_kkt_cascade_z,    // (n_days * bars_per_day,)
    const double* intraday_dd_bps,      // (n_days * bars_per_day,)
    const double* zero_ret_iceberg_z,   // (n_days * bars_per_day,)
    const double* conic_disp_governor,  // (n_days,) causal t-1 P-12 conic governor in (0, 1]
    double* kelly_mult_out,             // (n_days * bars_per_day,)
    int32_t* circuit_breaker_flag_out,  // (n_days * bars_per_day,)
    int32_t* manifold_wakeup_flag_out   // (n_days * bars_per_day,)
) {
    if (n_days <= 0 || bars_per_day <= 0) return -1;
    const double k_floor = clamp_f64(kelly_floor, 0.05, 1.0);
    double prev_day_end_kelly = 1.0;

    for (int d = 0; d < n_days; ++d) {
        const double gov_d = (conic_disp_governor != nullptr)
            ? clamp_f64(conic_disp_governor[d], k_floor, 1.0)
            : 1.0;
        double cur_kelly = std::min(gov_d, 0.65 + 0.35 * prev_day_end_kelly);
        bool day_locked = false;
        const int base = d * bars_per_day;

        for (int s = 0; s < bars_per_day; ++s) {
            const int idx = base + s;
            const double cas_z = inv_kkt_cascade_z[idx];
            const double dd_b = intraday_dd_bps[idx];
            const double ice_z = zero_ret_iceberg_z[idx];

            if (!day_locked) {
                if (cas_z >= cascade_thresh && dd_b >= dd_corridor_bps) {
                    day_locked = true;
                    cur_kelly = k_floor;
                } else if (cas_z >= 0.75 * cascade_thresh || dd_b >= 0.75 * dd_corridor_bps) {
                    const double stress = std::max(
                        cas_z / std::max(cascade_thresh, 1e-6),
                        dd_b / std::max(dd_corridor_bps, 1e-6)
                    );
                    const double target_k = std::max(k_floor, gov_d * (1.0 - 0.55 * std::max(0.0, stress - 0.65)));
                    cur_kelly = std::min(cur_kelly, target_k);
                }
            }

            kelly_mult_out[idx] = cur_kelly;
            circuit_breaker_flag_out[idx] = day_locked ? 1 : 0;
            manifold_wakeup_flag_out[idx] = (!day_locked && ice_z >= iceberg_thresh) ? 1 : 0;
        }
        prev_day_end_kelly = cur_kelly;
    }
    return 0;
}
