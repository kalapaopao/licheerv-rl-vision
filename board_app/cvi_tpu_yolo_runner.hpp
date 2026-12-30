#pragma once

#include "rl_vision/yolo_gate.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <vector>

namespace rl_vision {

/// SG2002 / CV181x Hardware TPU YOLOv8n Runner using /usr/bin/lib/libcviruntime.so (via dlopen).
/// Zero compile-time SDK header dependency; supports 2-class RM2027 YOLOv8n (0=blue, 1=red)
/// exported as static [1,3,320,320] FP32 -> [1,6,2100] FP32 .cvimodel.
class CviTpuYoloRunner : public IYoloRunner {
public:
    CviTpuYoloRunner() = default;
    ~CviTpuYoloRunner() override { close(); }

    CviTpuYoloRunner(const CviTpuYoloRunner&) = delete;
    CviTpuYoloRunner& operator=(const CviTpuYoloRunner&) = delete;

    bool init(const std::string& cvimodel_path,
              const LetterboxTransform& tf,
              float conf_thresh = 0.28f,
              float nms_iou_thresh = 0.45f,
              std::string* err_out = nullptr) {
        close();
        tf_ = tf;
        conf_thresh_ = conf_thresh;
        nms_iou_thresh_ = nms_iou_thresh;

        // Ensure libcvikernel & libcvimath are resolvable alongside libcviruntime
        dlopen("/usr/bin/lib/libcvikernel.so", RTLD_LAZY | RTLD_GLOBAL);
        dlopen("/usr/bin/lib/libcvimath.so", RTLD_LAZY | RTLD_GLOBAL);
        dl_handle_ = dlopen("/usr/bin/lib/libcviruntime.so", RTLD_LAZY);
        if (!dl_handle_) dl_handle_ = dlopen("libcviruntime.so", RTLD_LAZY);
        if (!dl_handle_) {
            if (err_out) *err_out = std::string("dlopen libcviruntime.so failed: ") + (dlerror() ? dlerror() : "unknown");
            return false;
        }

        auto load_sym = [&](auto& fn, const char* name) -> bool {
            fn = reinterpret_cast<std::decay_t<decltype(fn)>>(dlsym(dl_handle_, name));
            if (!fn && err_out) *err_out = std::string("Missing symbol in libcviruntime.so: ") + name;
            return fn != nullptr;
        };

        if (!load_sym(fn_register_, "CVI_NN_RegisterModel") ||
            !load_sym(fn_get_io_, "CVI_NN_GetInputOutputTensors") ||
            !load_sym(fn_tensor_ptr_, "CVI_NN_TensorPtr") ||
            !load_sym(fn_tensor_size_, "CVI_NN_TensorSize") ||
            !load_sym(fn_tensor_count_, "CVI_NN_TensorCount") ||
            !load_sym(fn_tensor_qscale_, "CVI_NN_TensorQuantScale") ||
            !load_sym(fn_forward_, "CVI_NN_Forward") ||
            !load_sym(fn_cleanup_, "CVI_NN_CleanupModel")) {
            close();
            return false;
        }

        const int rc_reg = fn_register_(cvimodel_path.c_str(), &model_);
        if (rc_reg != 0 || !model_) {
            if (err_out) *err_out = "CVI_NN_RegisterModel failed for " + cvimodel_path + " (rc=" + std::to_string(rc_reg) + ")";
            close();
            return false;
        }

        const int rc_io = fn_get_io_(model_, &inputs_, &input_num_, &outputs_, &output_num_);
        if (rc_io != 0 || input_num_ < 1 || output_num_ < 1 || !inputs_ || !outputs_) {
            if (err_out) *err_out = "CVI_NN_GetInputOutputTensors failed (rc=" + std::to_string(rc_io) + ")";
            close();
            return false;
        }

        in_count_ = fn_tensor_count_(inputs_);
        in_bytes_ = fn_tensor_size_(inputs_);
        out_count_ = fn_tensor_count_(outputs_);
        out_bytes_ = fn_tensor_size_(outputs_);

        const size_t expect_in = static_cast<size_t>(3) * tf_.dst_width * tf_.dst_height;
        if (in_count_ == expect_in && in_bytes_ == expect_in) {
            // Fast INT8 quantized input (--quant_input): build 256-entry LUT (zero float ops per frame!)
            in_is_int8_ = true;
            in_qscale_ = fn_tensor_qscale_(inputs_);
            if (in_qscale_ <= 0.0f) in_qscale_ = 127.0f;
            for (int v = 0; v < 256; ++v) {
                int q = static_cast<int>(std::lround((static_cast<float>(v) / 255.0f) * in_qscale_));
                if (q < -128) q = -128;
                else if (q > 127) q = 127;
                q_lut_[v] = static_cast<int8_t>(q);
            }
        } else if (in_count_ == expect_in && in_bytes_ == expect_in * sizeof(float)) {
            in_is_int8_ = false;
            in_qscale_ = 1.0f;
        } else {
            if (err_out) {
                *err_out = "Unexpected TPU input tensor (count=" + std::to_string(in_count_) +
                           ", bytes=" + std::to_string(in_bytes_) + ", expect " + std::to_string(expect_in) + ")";
            }
            close();
            return false;
        }
        if (out_count_ < 6 * 100 || (out_count_ % 6) != 0 || out_bytes_ != out_count_ * sizeof(float)) {
            if (err_out) {
                *err_out = "Unexpected TPU output tensor (count=" + std::to_string(out_count_) +
                           ", bytes=" + std::to_string(out_bytes_) + ")";
            }
            close();
            return false;
        }

        num_anchors_ = static_cast<int>(out_count_ / 6);
        ready_ = true;
        return true;
    }

    void close() {
        ready_ = false;
        if (model_ && fn_cleanup_) {
            fn_cleanup_(model_);
        }
        model_ = nullptr;
        inputs_ = nullptr;
        outputs_ = nullptr;
        input_num_ = 0;
        output_num_ = 0;
        if (dl_handle_) {
            dlclose(dl_handle_);
            dl_handle_ = nullptr;
        }
    }

    bool is_ready() const { return ready_; }
    bool is_int8_input() const { return in_is_int8_; }
    int num_anchors() const { return num_anchors_; }

    bool infer(const ImageView& resized_img, double timestamp_s, YoloGateSnapshot& out) override {
        if (!ready_ || resized_img.format != PixelFormat::kRGB888 || !resized_img.data0 ||
            resized_img.width != tf_.dst_width || resized_img.height != tf_.dst_height) {
            return false;
        }

        const auto t0 = std::chrono::steady_clock::now();

        // Pack RGB888 HWC -> INT8 or FP32 NCHW directly into TPU input tensor buffer
        void* raw_in = fn_tensor_ptr_(inputs_);
        if (!raw_in) return false;

        const int W = tf_.dst_width;
        const int H = tf_.dst_height;
        const size_t plane = static_cast<size_t>(W) * H;
        if (in_is_int8_) {
            int8_t* dst_r = static_cast<int8_t*>(raw_in);
            int8_t* dst_g = dst_r + plane;
            int8_t* dst_b = dst_r + 2 * plane;
            for (int y = 0; y < H; ++y) {
                const uint8_t* row = resized_img.data0 + static_cast<size_t>(y) * resized_img.stride0;
                const size_t row_off = static_cast<size_t>(y) * W;
                for (int x = 0; x < W; ++x) {
                    dst_r[row_off + x] = q_lut_[row[3 * x + 0]];
                    dst_g[row_off + x] = q_lut_[row[3 * x + 1]];
                    dst_b[row_off + x] = q_lut_[row[3 * x + 2]];
                }
            }
        } else {
            float* dst_r = static_cast<float*>(raw_in);
            float* dst_g = dst_r + plane;
            float* dst_b = dst_r + 2 * plane;
            constexpr float kInv255 = 1.0f / 255.0f;
            for (int y = 0; y < H; ++y) {
                const uint8_t* row = resized_img.data0 + static_cast<size_t>(y) * resized_img.stride0;
                const size_t row_off = static_cast<size_t>(y) * W;
                for (int x = 0; x < W; ++x) {
                    dst_r[row_off + x] = static_cast<float>(row[3 * x + 0]) * kInv255;
                    dst_g[row_off + x] = static_cast<float>(row[3 * x + 1]) * kInv255;
                    dst_b[row_off + x] = static_cast<float>(row[3 * x + 2]) * kInv255;
                }
            }
        }

        if (fn_forward_(model_, inputs_, input_num_, outputs_, output_num_) != 0) {
            return false;
        }

        const float* pred = static_cast<const float*>(fn_tensor_ptr_(outputs_));
        if (!pred) return false;

        // YOLOv8 output layout: [1, 6, N] where rows 0..3 = cx,cy,w,h (in 320x320 space),
        // row 4 = score(class 0 = dart_target_blue), row 5 = score(class 1 = dart_target_red).
        const int N = num_anchors_;
        const float* p_cx = pred + 0 * N;
        const float* p_cy = pred + 1 * N;
        const float* p_w  = pred + 2 * N;
        const float* p_h  = pred + 3 * N;
        const float* p_c0 = pred + 4 * N;
        const float* p_c1 = pred + 5 * N;

        struct Cand {
            float x0, y0, x1, y1, score;
            int cls;
        };
        std::vector<Cand> cands;
        cands.reserve(32);
        for (int i = 0; i < N; ++i) {
            const float s0 = p_c0[i];
            const float s1 = p_c1[i];
            const int cls = (s1 > s0) ? 1 : 0;
            const float sc = (cls == 1) ? s1 : s0;
            if (sc < conf_thresh_) continue;
            const float cx = p_cx[i];
            const float cy = p_cy[i];
            const float hw = 0.5f * p_w[i];
            const float hh = 0.5f * p_h[i];
            if (hw <= 1.0f || hh <= 1.0f) continue;
            cands.push_back(Cand{cx - hw, cy - hh, cx + hw, cy + hh, sc, cls});
        }

        std::sort(cands.begin(), cands.end(),
                  [](const Cand& a, const Cand& b) { return a.score > b.score; });

        out = YoloGateSnapshot{};
        out.timestamp_s = timestamp_s;

        suppressed_.assign(cands.size(), 0);
        for (size_t i = 0; i < cands.size(); ++i) {
            if (suppressed_[i]) continue;
            const auto& a = cands[i];
            const YoloClassId cid = (a.cls == 1) ? YoloClassId::kTargetRed : YoloClassId::kTargetBlue;
            const YoloBox mapped = map_yolo_box_to_camera(a.x0, a.y0, a.x1, a.y1, a.score, cid, tf_);
            if (!out.add_box(mapped)) break;

            const float area_a = std::max(0.0f, a.x1 - a.x0) * std::max(0.0f, a.y1 - a.y0);
            for (size_t j = i + 1; j < cands.size(); ++j) {
                if (suppressed_[j]) continue;
                const auto& b = cands[j];
                const float ix0 = std::max(a.x0, b.x0);
                const float iy0 = std::max(a.y0, b.y0);
                const float ix1 = std::min(a.x1, b.x1);
                const float iy1 = std::min(a.y1, b.y1);
                const float iw = std::max(0.0f, ix1 - ix0);
                const float ih = std::max(0.0f, iy1 - iy0);
                const float inter = iw * ih;
                if (inter <= 0.0f) continue;
                const float area_b = std::max(0.0f, b.x1 - b.x0) * std::max(0.0f, b.y1 - b.y0);
                const float iou = inter / std::max(1e-6f, area_a + area_b - inter);
                if (iou > nms_iou_thresh_) suppressed_[j] = 1;
            }
        }

        const auto t1 = std::chrono::steady_clock::now();
        out.infer_ms = static_cast<float>(std::chrono::duration<double, std::milli>(t1 - t0).count());
        return true;
    }

private:
    using ModelHandle = void*;
    using TensorPtr = void*;

    void* dl_handle_ = nullptr;
    ModelHandle model_ = nullptr;
    TensorPtr inputs_ = nullptr;
    TensorPtr outputs_ = nullptr;
    int32_t input_num_ = 0;
    int32_t output_num_ = 0;

    int (*fn_register_)(const char*, ModelHandle*) = nullptr;
    int (*fn_get_io_)(ModelHandle, TensorPtr*, int32_t*, TensorPtr*, int32_t*) = nullptr;
    void* (*fn_tensor_ptr_)(TensorPtr) = nullptr;
    size_t (*fn_tensor_size_)(TensorPtr) = nullptr;
    size_t (*fn_tensor_count_)(TensorPtr) = nullptr;
    float (*fn_tensor_qscale_)(TensorPtr) = nullptr;
    int (*fn_forward_)(ModelHandle, TensorPtr, int32_t, TensorPtr, int32_t) = nullptr;
    int (*fn_cleanup_)(ModelHandle) = nullptr;

    LetterboxTransform tf_{};
    float conf_thresh_ = 0.28f;
    float nms_iou_thresh_ = 0.45f;
    size_t in_count_ = 0;
    size_t in_bytes_ = 0;
    size_t out_count_ = 0;
    size_t out_bytes_ = 0;
    bool in_is_int8_ = false;
    float in_qscale_ = 1.0f;
    int8_t q_lut_[256]{};
    int num_anchors_ = 2100;
    bool ready_ = false;
    std::vector<uint8_t> suppressed_;
};

/// Fast nearest-neighbor NV12 (full-res cropped) -> 320x320 letterboxed RGB888 (<0.4ms on SG2002 C906).
inline void nv12_to_letterbox_rgb320(const uint8_t* y_plane, const uint8_t* uv_plane,
                                     int y_stride, int uv_stride,
                                     const LetterboxTransform& tf,
                                     std::vector<uint8_t>& out_rgb) {
    const int dst_w = tf.dst_width;
    const int dst_h = tf.dst_height;
    out_rgb.resize(static_cast<size_t>(dst_w) * dst_h * 3);

    const int crop_w = (tf.src_crop_width > 0 && tf.src_crop_width < tf.src_width)
        ? tf.src_crop_width : tf.src_width;
    const int crop_x0 = (tf.src_width - crop_w) / 2;

    const float scale = std::min(static_cast<float>(dst_w) / static_cast<float>(crop_w),
                                 static_cast<float>(dst_h) / static_cast<float>(tf.src_height));
    const int new_w = static_cast<int>(std::lround(crop_w * scale));
    const int new_h = static_cast<int>(std::lround(tf.src_height * scale));
    const int pad_x = (dst_w - new_w) / 2;
    const int pad_y = (dst_h - new_h) / 2;
    const float inv_scale = 1.0f / scale;

    // Fill letterbox gray (114) matching Ultralytics / TPU-MLIR letterbox
    std::memset(out_rgb.data(), 114, out_rgb.size());

    for (int dy = 0; dy < new_h; ++dy) {
        int sy = static_cast<int>(dy * inv_scale);
        if (sy >= tf.src_height) sy = tf.src_height - 1;
        const uint8_t* y_row = y_plane + static_cast<size_t>(sy) * y_stride;
        const uint8_t* uv_row = uv_plane + static_cast<size_t>(sy >> 1) * uv_stride;
        uint8_t* dst_row = out_rgb.data() + static_cast<size_t>(pad_y + dy) * dst_w * 3 + static_cast<size_t>(pad_x) * 3;

        for (int dx = 0; dx < new_w; ++dx) {
            int sx = crop_x0 + static_cast<int>(dx * inv_scale);
            if (sx >= tf.src_width) sx = tf.src_width - 1;
            const int Y = static_cast<int>(y_row[sx]);
            const int uv_idx = (sx & ~1);
            const int U = static_cast<int>(uv_row[uv_idx + 0]) - 128;
            const int V = static_cast<int>(uv_row[uv_idx + 1]) - 128;

            // Fast integer BT.601 YUV->RGB
            int R = Y + ((359 * V) >> 8);
            int G = Y - ((88 * U + 183 * V) >> 8);
            int B = Y + ((454 * U) >> 8);
            if (R < 0) R = 0; else if (R > 255) R = 255;
            if (G < 0) G = 0; else if (G > 255) G = 255;
            if (B < 0) B = 0; else if (B > 255) B = 255;

            dst_row[3 * dx + 0] = static_cast<uint8_t>(R);
            dst_row[3 * dx + 1] = static_cast<uint8_t>(G);
            dst_row[3 * dx + 2] = static_cast<uint8_t>(B);
        }
    }
}

} // namespace rl_vision
