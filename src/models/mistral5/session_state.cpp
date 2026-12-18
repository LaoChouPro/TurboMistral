// src/models/mistral5/session_state.cpp - elastic VMM KV pool growth/trim, dynamic ExpertTier lend/reclaim,
// SLEEP/VRAM controls, DeltaProduct+MTP running checkpoints, and 4-slot RAM/NVMe streaming conversation cache.
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/checkpoint_regions.hpp"
#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/conversation_stream.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/log.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/prompt.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace basalt::models::mistral5 {
namespace {

int cell_format_tag(KvFmt f) {
    switch (f) {
        case KvFmt::Int8: return 1;
        case KvFmt::Fp8:  return 2;
        case KvFmt::Bf16: return 3;
    }
    return 0;
}

}  // namespace

std::vector<SdsaCache> Session::all_caches() const {
    std::vector<SdsaCache> out = caches_;
    if (m_.mtp() && mtp_cache_.kv) out.push_back(mtp_cache_);
    return out;
}

bool Session::refresh_experts(std::string& err) {
    if (!m_.experts()) return true;
    if (!m_.experts()->prompt_begin(stream_, err)) return false;
    if (cudaStreamSynchronize(stream_) != cudaSuccess) {
        err = "the session stream failed after updating expert tables";
        return false;
    }
    return true;
}

bool Session::ensure_positions(int64_t positions, std::string& err) {
    grow_failed_ = false;
    if (positions <= 0 || positions <= pooled_.backed()) return true;
    if (positions > m_.context()) {
        err = "position " + std::to_string((long long) (positions - 1)) + " is past the context of " +
              std::to_string((long long) m_.context());
        return false;
    }
    // Close any open PromptPath first so its temporary staging (~3.8 GiB) never blocks KV mapping.
    if (PromptPath* open = m_.open_prompt(); open != nullptr) {
        if (!open->close(err)) return false;
    }
    {
        core::SharedKvPool& pool = m_.kv_pool();
        const uint64_t need = pooled_.growth(positions);
        const std::lock_guard<std::mutex> lk(pool.mu);
        if (need > pool.pool.free()) {
            grow_failed_ = true;
            err = "the KV pool has no room for " + std::to_string((long long) positions) + " positions (" +
                  std::to_string(pool.pool.free() >> 20) + " MiB free, " + std::to_string(need >> 20) + " MiB needed)";
            return false;
        }
    }
    core::ExpertTier* tier = m_.tier();
    const uint64_t keep_free = tier ? tier->free_floor() : (256ull << 20);
    bool shrunk = false, lent = false, lent_all = false;
    for (int attempt = 0; attempt < 4; ++attempt) {
        std::string e;
        bool refused = false;
        if (pooled_.back(positions, m_.kv_pool(), stream_, refused, e, keep_free)) {
            if (lent_all && tier) {
                std::string re;
                if (!tier->reclaim(re, /*restore=*/true))
                    basalt::log::warn("basalt mistral5", "expert reclaim after full lend: %s", re.c_str());
                tier->grow();
            }
            if ((shrunk || lent || lent_all) && !refresh_experts(err)) return false;
            return true;
        }
        if (!pooled_.usable()) {
            err = "the KV caches cannot be mapped: " + e;
            return false;
        }
        if (pooled_.growth(positions) > m_.kv_pool().pool.free()) {
            grow_failed_ = true;
            err = e;
            return false;
        }
        if (!tier || tier->frozen() || attempt == 3 || lent_all) {
            if (lent_all && tier) {
                std::string re, te;
                tier->reclaim(re, /*restore=*/true);
                tier->grow();
                refresh_experts(te);
            }
            grow_failed_ = true;
            err = "the KV caches cannot grow to " + std::to_string((long long) positions) + " positions: " + e;
            return false;
        }
        m_.sync_sessions();
        tier->settle();
        if (attempt == 0) {
            tier->shrink();
            shrunk = true;
        } else if (attempt == 1 && tier->partial_lend() && tier->lend(pooled_.growth(positions) + (64ull << 20))) {
            lent = true;
        } else if (tier->main_card_homes() == 0) {
            tier->lend_all();
            lent = lent_all = true;
        } else {
            grow_failed_ = true;
            err = "the KV caches cannot grow to " + std::to_string((long long) positions) + " positions: " + e;
            return false;
        }
        std::string te;
        if (!refresh_experts(te)) {
            err = te;
            return false;
        }
    }
    return false;
}

// ---- elastic KV pool hooks (model/adapter.hpp)

model::Result Session::kv_back(int64_t positions) {
    if (positions > m_.context()) return {model::Status::Refused, "mistral5: positions past the context"};
    std::string err;
    if (!ensure_positions(positions, err))
        return {grow_failed_ ? model::Status::Refused : model::Status::Error, "mistral5: " + err};
    return {};
}

void Session::kv_trim(int64_t positions) {
    if (positions < 0) positions = 0;
    if (positions >= pooled_.backed()) return;
    cudaStreamSynchronize(stream_);
    if (positions == 0) {
        graphs_.clear();
        direct_.clear();
        nocapture_.clear();
        batch_graphs_.clear();
        batch_direct_.clear();
        batch_nocapture_.clear();
        ds_.graphs.clear();
        ds_.direct.clear();
        ds_.nocapture.clear();
        win_pos_ = 0;
        win_rows_ = 0;
        win_in_place_ = false;
        mtp_next_ = 0;
        head_rows_ = 0;
        stale_ = false;
        ds_.pending = 0;
    }
    pooled_.trim(positions, m_.kv_pool());
}

std::string Session::kv_pool_line() const {
    char line[200];
    const core::KvPool& p = m_.kv_pool().pool;
    std::snprintf(line, sizeof line, "KV pool %.0f of %.0f MiB free, this slot backs %lld positions (%.0f MiB)",
                  (double) p.free() / 1048576.0, (double) p.budget() / 1048576.0, (long long) pooled_.backed(),
                  (double) pooled_.backing() / 1048576.0);
    return line;
}

uint64_t Session::kv_room_wanted(int64_t positions) {
    core::ExpertTier* t = m_.tier();
    if (!t) return 0;
    size_t free_b = 0, total_b = 0;
    if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) return 0;
    const uint64_t grow = positions > pooled_.backed() ? pooled_.growth(positions) : 0;
    const uint64_t avail = free_b > grow ? free_b - grow : 0;
    return t->closed_wanted(avail);
}

uint64_t Session::prompt_room_wanted(int64_t tokens) {
    if (tokens <= chunk_from() || !prompt_) return 0;
    return prompt_->room_wanted(tokens);
}

void Session::kv_room_take() {
    core::ExpertTier* t = m_.tier();
    if (!t || m_.open_prompt() != nullptr || t->closed_wanted(0) == 0) return;
    size_t free_b = 0, total_b = 0;
    if (core::gpu_mem_info(&free_b, &total_b) == cudaSuccess && free_b <= t->free_floor() + (256ull << 20)) return;
    m_.sync_sessions();
    const int64_t before = t->gpu_slots();
    std::string e;
    if (!t->reclaim(e, /*restore=*/true))
        basalt::log::warn("basalt mistral5", "the expert tier stays small: %s", e.c_str());
    t->grow();
    if (!refresh_experts(e))
        basalt::log::warn("basalt mistral5", "updating expert tables after reclaim failed: %s", e.c_str());
    const int64_t after = t->gpu_slots();
    if (after != before) {
        const int64_t nl = std::max<int64_t>(1, (int64_t) m_.pack().experts.size());
        basalt::log::info("basalt mistral5", "experts reclaimed after KV trim: %lld -> %lld slots (%lld/%d a layer)",
                          (long long) before, (long long) after, (long long) (after / nl), g_.n_expert);
    }
}

std::vector<Session::CardKv> Session::kv_by_card() const { return {{m_.device(), pooled_.backing()}}; }

std::vector<Session::CardKv> Session::kv_unmapped_by_card() const {
    const uint64_t held = m_.kv_pool().reservoir.free_bytes();
    if (held == 0) return {};
    return {{m_.device(), held}};
}

// SLEEP / WAKE & live VRAM reserve adjustment.
model::Result Session::set_low_memory(bool low, int64_t& expert_slots) {
    std::string e;
    core::ExpertTier* t = m_.tier();
    m_.sync_sessions();
    if (!prompt_end(e)) return {model::Status::Error, "mistral5: " + e};
    if (!refresh_experts(e)) return {model::Status::Error, "mistral5: " + e};
    if (low) {
        t->lend_all();
    } else {
        if (!t->reclaim(e, /*restore=*/true)) return {model::Status::Error, "mistral5: " + e};
        t->grow();
    }
    if (!refresh_experts(e)) return {model::Status::Error, "mistral5: " + e};
    expert_slots = t->gpu_slots();
    return {};
}

model::Result Session::set_vram_reserve(int64_t mib, int64_t& expert_slots) {
    std::string e;
    core::ExpertTier* t = m_.tier();
    m_.sync_sessions();
    if (!prompt_end(e)) return {model::Status::Error, "mistral5: " + e};
    if (!t->replan(mib, e)) return {model::Status::Error, "mistral5: " + e};
    if (!refresh_experts(e)) return {model::Status::Error, "mistral5: " + e};
    expert_slots = t->gpu_slots();
    return {};
}

// ---- DeltaProduct + MTP running state checkpoints (model/adapter.hpp)

size_t Session::running_bytes() const {
    const size_t gs_b = gs_floats_ * sizeof(float);
    const size_t gconv_b = (size_t) g_.gdp_layers() * (g_.gdp.conv - 1) * g_.gdp.conv_cols() * sizeof(float);
    const size_t mtp_b = m_.mtp() ? (size_t) g_.n_embd * sizeof(float) + sizeof(int64_t) : 0;
    return gs_b + gconv_b + mtp_b;
}

model::Result Session::running_state(int64_t pos, bool save, core::RunningState& st) {
    if (pos < 0 || pos > m_.context()) return {model::Status::Error, "mistral5: checkpoint position out of range"};
    if (save) {
        if (stale_) return stale();
        std::string err;
        if (!settle(pos, err)) return {model::Status::Error, "mistral5: " + err};
    }
    const size_t gs_b = gs_floats_ * sizeof(float);
    const size_t gconv_b = (size_t) g_.gdp_layers() * (g_.gdp.conv - 1) * g_.gdp.conv_cols() * sizeof(float);
    st.regions.clear();
    st.regions.push_back({gs_, gs_b});
    st.regions.push_back({gconv_, gconv_b});
    st.head.clear();
    if (m_.mtp()) {
        st.regions.push_back({h_last_, (size_t) g_.n_embd * sizeof(float)});
        const int64_t mn = save ? mtp_next_ : (pos > 0 ? pos - 1 : 0);
        st.head.resize(sizeof(int64_t));
        std::memcpy(st.head.data(), &mn, sizeof(int64_t));
    }
    st.stream = stream_;
    return {};
}

model::Result Session::running_restored(int64_t pos, const uint8_t* head) {
    if (pos < 0 || pos > m_.context()) return {model::Status::Error, "mistral5: restored position out of range"};
    if ((int64_t) hist_.size() > pos) hist_.resize((size_t) pos);
    win_pos_ = pos;
    win_rows_ = 0;
    win_in_place_ = false;
    head_rows_ = 0;
    stale_ = false;
    ds_.pending = 0;
    if (m_.mtp()) {
        int64_t mn = pos > 0 ? pos - 1 : 0;
        if (head) std::memcpy(&mn, head, sizeof(int64_t));
        mtp_next_ = (pos > 0 && mn >= 0 && mn <= pos - 1) ? mn : (pos > 0 ? pos - 1 : 0);
    } else {
        mtp_next_ = 0;
    }
    return {};
}

// ---- Sparse attention + MTP positional cells (RAM cache & NVMe streaming disk tier)

size_t Session::cells_bytes(int64_t positions) const {
    if (positions <= 0) return 0;
    return (size_t) positions * (size_t) m_.position_bytes();
}

model::Result Session::save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (stale_) return stale();
    if (positions < 0 || positions > pooled_.backed())
        return {model::Status::Error, "mistral5: saving cells past what this slot backs"};
    if (win_rows_ > 0 && positions > win_pos_) {
        std::string err;
        if (!settle(positions, err)) return {model::Status::Error, "mistral5: " + err};
    }
    if (cudaStreamSynchronize(stream_) != cudaSuccess)
        return {model::Status::Error, "mistral5: synchronizing before saving cells failed"};
    kv.clear();
    const std::vector<SdsaCache> layers = all_caches();
    kv.reserve(layers.size());
    for (const SdsaCache& c : layers) {
        core::ConversationKv k;
        k.format = cell_format_tag(c.fmt);
        k.cells = positions;
        k.heads = g_.n_head;
        k.head_dim = g_.head_dim;
        k.page_size = 1;
        k.pooled_rows = 0;
        k.idx_dim = g_.idx_dim;
        const size_t kv_bytes = (size_t) positions * kv_row_bytes(c.fmt);
        const size_t idx_bytes = (size_t) positions * kIdxRowBytes;
        k.k.resize_for_overwrite(kv_bytes);
        k.v.resize_for_overwrite(idx_bytes);
        const auto down = [&](const uint8_t* dev, core::ConversationBuffer& to) {
            return to.visit(0, to.size(), [&](uint8_t* p, size_t n, size_t at) {
                return n == 0 || core::device_copy(p, dev + at, n, cudaMemcpyDeviceToHost) == cudaSuccess;
            });
        };
        if (!down(c.kv, k.k) || !down(c.idx, k.v))
            return {model::Status::Error, "mistral5: reading KV cells back failed"};
        kv.push_back(std::move(k));
    }
    return {};
}

model::Result Session::restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (positions < 0 || positions > m_.context())
        return {model::Status::Error, "mistral5: restoring positions past the context"};
    const std::vector<SdsaCache> layers = all_caches();
    if (kv.size() != layers.size())
        return {model::Status::Error, "mistral5: parked conversation has a different layer count"};
    for (size_t i = 0; i < layers.size(); ++i) {
        const SdsaCache& c = layers[i];
        const size_t kv_bytes = (size_t) positions * kv_row_bytes(c.fmt);
        const size_t idx_bytes = (size_t) positions * kIdxRowBytes;
        if (kv[i].format != cell_format_tag(c.fmt) || kv[i].page_size != 1 || kv[i].cells < positions ||
            kv[i].k.size() < kv_bytes || kv[i].v.size() < idx_bytes)
            return {model::Status::Error, "mistral5: parked conversation has incompatible KV layout"};
    }
    if (model::Result b = kv_back(positions); !b.ok()) return b;
    if (cudaStreamSynchronize(stream_) != cudaSuccess)
        return {model::Status::Error, "mistral5: synchronizing before restoring cells failed"};
    for (size_t i = 0; i < layers.size(); ++i) {
        const SdsaCache& c = layers[i];
        const size_t kv_bytes = (size_t) positions * kv_row_bytes(c.fmt);
        const size_t idx_bytes = (size_t) positions * kIdxRowBytes;
        const auto up = [&](uint8_t* dev, const core::ConversationBuffer& from, size_t bytes) {
            return from.visit(0, bytes, [&](const uint8_t* p, size_t n, size_t at) {
                return n == 0 || core::device_copy(dev + at, p, n, cudaMemcpyHostToDevice) == cudaSuccess;
            });
        };
        if (!up(c.kv, kv[i].k, kv_bytes) || !up(c.idx, kv[i].v, idx_bytes))
            return {model::Status::Error, "mistral5: writing KV cells back failed"};
    }
    return {};
}

model::Result Session::cells_source(std::vector<core::ConversationKvSource>& kv, int64_t positions) {
    if (stale_) return stale();
    if (positions < 0 || positions > pooled_.backed())
        return {model::Status::Error, "mistral5: streaming cells past what this slot backs"};
    if (win_rows_ > 0 && positions > win_pos_) {
        std::string err;
        if (!settle(positions, err)) return {model::Status::Error, "mistral5: " + err};
    }
    if (cudaStreamSynchronize(stream_) != cudaSuccess)
        return {model::Status::Error, "mistral5: synchronizing before streaming cells failed"};
    kv.clear();
    const std::vector<SdsaCache> layers = all_caches();
    kv.reserve(layers.size());
    const int dev_id = m_.device();
    for (const SdsaCache& c : layers) {
        core::ConversationKvSource k;
        k.format = cell_format_tag(c.fmt);
        k.cells = positions;
        k.heads = g_.n_head;
        k.head_dim = g_.head_dim;
        k.page_size = 1;
        k.pooled_rows = 0;
        k.idx_dim = g_.idx_dim;
        k.held_from = -1;
        k.shared = false;   // private per-session VMM buffers: other slots may keep decoding beside disk streaming
        const uint64_t kv_bytes = (uint64_t) positions * (uint64_t) kv_row_bytes(c.fmt);
        const uint64_t idx_bytes = (uint64_t) positions * (uint64_t) kIdxRowBytes;
        k.parts[0].size = kv_bytes;
        k.parts[0].read = [dev = c.kv, dev_id](uint64_t off, uint8_t* dst, uint64_t n) {
            if (n == 0) return true;
            const core::OnDevice on(dev_id);
            return core::device_copy(dst, dev + off, (size_t) n, cudaMemcpyDeviceToHost) == cudaSuccess;
        };
        k.parts[1].size = idx_bytes;
        k.parts[1].read = [dev = c.idx, dev_id](uint64_t off, uint8_t* dst, uint64_t n) {
            if (n == 0) return true;
            const core::OnDevice on(dev_id);
            return core::device_copy(dst, dev + off, (size_t) n, cudaMemcpyDeviceToHost) == cudaSuccess;
        };
        kv.push_back(std::move(k));
    }
    return {};
}

model::Result Session::restore_cells_read(const std::vector<core::ConversationKv>& shapes, core::ConversationKvRead& kv,
                                          int64_t positions) {
    if (positions < 0 || positions > m_.context())
        return {model::Status::Error, "mistral5: restoring positions past the context"};
    const std::vector<SdsaCache> layers = all_caches();
    if (shapes.size() != layers.size() || kv.layers() != layers.size())
        return {model::Status::Error, "mistral5: disk conversation has a different layer count"};
    for (size_t i = 0; i < layers.size(); ++i) {
        const SdsaCache& c = layers[i];
        const uint64_t kv_bytes = (uint64_t) positions * (uint64_t) kv_row_bytes(c.fmt);
        const uint64_t idx_bytes = (uint64_t) positions * (uint64_t) kIdxRowBytes;
        if (shapes[i].format != cell_format_tag(c.fmt) || shapes[i].page_size != 1 || shapes[i].cells < positions ||
            kv.bytes(i, 0) != kv_bytes || kv.bytes(i, 1) != idx_bytes ||
            kv.bytes(i, 2) != 0 || kv.bytes(i, 3) != 0 || kv.bytes(i, 4) != 0)
            return {model::Status::Error, "mistral5: disk conversation has incompatible KV layout"};
    }
    if (model::Result b = kv_back(positions); !b.ok()) return b;
    if (cudaStreamSynchronize(stream_) != cudaSuccess)
        return {model::Status::Error, "mistral5: synchronizing before streaming restore failed"};
    const int dev_id = m_.device();
    std::string err;
    const bool ok = kv.read(
        [&](size_t layer, int part, uint64_t off, const uint8_t* src, uint64_t n) {
            if (n == 0) return true;
            if (layer >= layers.size() || (part != 0 && part != 1)) return false;
            const core::OnDevice on(dev_id);
            uint8_t* dst = (part == 0 ? layers[layer].kv : layers[layer].idx) + off;
            return core::device_copy(dst, src, (size_t) n, cudaMemcpyHostToDevice) == cudaSuccess;
        },
        err);
    if (!ok) return {model::Status::Error, "mistral5: restoring streamed KV failed: " + err};
    if (cudaDeviceSynchronize() != cudaSuccess)
        return {model::Status::Error, "mistral5: synchronizing after streaming restore failed"};
    return {};
}

}  // namespace basalt::models::mistral5
