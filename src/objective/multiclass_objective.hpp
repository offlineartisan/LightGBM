/*!
 * Copyright (c) 2016-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2016-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef LIGHTGBM_SRC_OBJECTIVE_MULTICLASS_OBJECTIVE_HPP_
#define LIGHTGBM_SRC_OBJECTIVE_MULTICLASS_OBJECTIVE_HPP_

#include <LightGBM/network.h>
#include <LightGBM/objective_function.h>
#include <LightGBM/utils/threading.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "binary_objective.hpp"

#if defined(_MSC_VER)
#define LIGHTGBM_MULTICLASS_RESTRICT __restrict
#elif defined(__GNUC__) || defined(__clang__)
#define LIGHTGBM_MULTICLASS_RESTRICT __restrict__
#else
#define LIGHTGBM_MULTICLASS_RESTRICT
#endif

#if defined(__x86_64__) && !defined(__AVX2__) && \
    ((defined(__clang__) && __clang_major__ >= 6) || \
     (defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 6)) && \
    !defined(__EMSCRIPTEN__)
#define LIGHTGBM_MULTICLASS_RUNTIME_AVX2_FMA 1
#define LIGHTGBM_MULTICLASS_ALWAYS_INLINE __attribute__((always_inline)) inline
#else
#define LIGHTGBM_MULTICLASS_RUNTIME_AVX2_FMA 0
#define LIGHTGBM_MULTICLASS_ALWAYS_INLINE inline
#endif

namespace LightGBM {
/*!
* \brief Objective function for multiclass classification, use softmax as objective functions
*/
class MulticlassSoftmax: public ObjectiveFunction {
 public:
  explicit MulticlassSoftmax(const Config& config) {
    num_class_ = config.num_class;
    // This factor is to rescale the redundant form of K-classification, to the non-redundant form.
    // In the traditional settings of K-classification, there is one redundant class, whose output is set to 0 (like the class 0 in binary classification).
    // This is from the Friedman GBDT paper.
    factor_ = static_cast<double>(num_class_) / (num_class_ - 1.0f);
  }

  explicit MulticlassSoftmax(const std::vector<std::string>& strs) {
    num_class_ = -1;
    for (auto str : strs) {
      auto tokens = Common::Split(str.c_str(), ':');
      if (tokens.size() == 2) {
        if (tokens[0] == std::string("num_class")) {
          Common::Atoi(tokens[1].c_str(), &num_class_);
        }
      }
    }
    if (num_class_ < 0) {
      Log::Fatal("Objective should contain num_class field");
    }
    factor_ = static_cast<double>(num_class_) / (num_class_ - 1.0f);
  }

  ~MulticlassSoftmax() {
  }

  void Init(const Metadata& metadata, data_size_t num_data) override {
    num_data_ = num_data;
    label_ = metadata.label();
    weights_ = metadata.weights();
    label_int_.resize(num_data_);
    class_init_probs_.resize(num_class_, 0.0);
    double sum_weight = 0.0;
    for (int i = 0; i < num_data_; ++i) {
      label_int_[i] = static_cast<int>(label_[i]);
      if (label_int_[i] < 0 || label_int_[i] >= num_class_) {
        Log::Fatal("Label must be in [0, %d), but found %d in label", num_class_, label_int_[i]);
      }
      if (weights_ == nullptr) {
        class_init_probs_[label_int_[i]] += 1.0;
      } else {
        class_init_probs_[label_int_[i]] += weights_[i];
        sum_weight += weights_[i];
      }
    }
    if (weights_ == nullptr) {
      sum_weight = num_data_;
    }
    if (Network::num_machines() > 1) {
      sum_weight = Network::GlobalSyncUpBySum(sum_weight);
      for (int i = 0; i < num_class_; ++i) {
        class_init_probs_[i] = Network::GlobalSyncUpBySum(class_init_probs_[i]);
      }
    }
    for (int i = 0; i < num_class_; ++i) {
      class_init_probs_[i] /= sum_weight;
    }
  }

  void GetGradients(const double* score, score_t* gradients, score_t* hessians) const override {
    if (num_data_ <= 0 || num_class_ <= 0) {
      return;
    }
    const int* label_int = label_int_.data();
    const label_t* weights = weights_;
    const data_size_t num_data = num_data_;
    const int num_class = num_class_;
    const double factor = factor_;
#if LIGHTGBM_MULTICLASS_RUNTIME_AVX2_FMA
    static const bool use_avx2_fma = HasAvx2Fma();
    if (use_avx2_fma) {
      Threading::For<data_size_t>(
          0, num_data, kSoftmaxTileSize,
          [=](int, data_size_t start, data_size_t end) {
            if (weights == nullptr) {
              ComputeGradientsRangeAvx2<false>(
                  score, label_int, nullptr, num_data, num_class, factor,
                  start, end, gradients, hessians);
            } else {
              ComputeGradientsRangeAvx2<true>(
                  score, label_int, weights, num_data, num_class, factor,
                  start, end, gradients, hessians);
            }
          });
      return;
    }
#endif
    Threading::For<data_size_t>(
        0, num_data, kSoftmaxTileSize,
        [=](int, data_size_t start, data_size_t end) {
          if (weights == nullptr) {
            ComputeGradientsRangePortable<false>(
                score, label_int, nullptr, num_data, num_class, factor,
                start, end, gradients, hessians);
          } else {
            ComputeGradientsRangePortable<true>(
                score, label_int, weights, num_data, num_class, factor,
                start, end, gradients, hessians);
          }
        });
  }

  void ConvertOutput(const double* input, double* output) const override {
    Common::Softmax(input, output, num_class_);
  }

  const char* GetName() const override {
    return "multiclass";
  }

  std::string ToString() const override {
    std::stringstream str_buf;
    str_buf << GetName() << " ";
    str_buf << "num_class:" << num_class_;
    return str_buf.str();
  }

  bool SkipEmptyClass() const override { return true; }

  int NumModelPerIteration() const override { return num_class_; }

  int NumPredictOneRow() const override { return num_class_; }

  bool NeedAccuratePrediction() const override { return false; }

  double BoostFromScore(int class_id) const override {
    return std::log(std::max<double>(kEpsilon, class_init_probs_[class_id]));
  }

  bool ClassNeedTrain(int class_id) const override {
    if (std::fabs(class_init_probs_[class_id]) <= kEpsilon
        || std::fabs(class_init_probs_[class_id]) >= 1.0 - kEpsilon) {
      return false;
    } else {
      return true;
    }
  }

 protected:
  double factor_;
  /*! \brief Number of data */
  data_size_t num_data_;
  /*! \brief Number of classes */
  int num_class_;
  /*! \brief Pointer of label */
  const label_t* label_;
  /*! \brief Corresponding integers of label_ */
  std::vector<int> label_int_;
  /*! \brief Weights for data */
  const label_t* weights_;
  std::vector<double> class_init_probs_;

 private:
  static constexpr data_size_t kSoftmaxTileSize = 64;

  static LIGHTGBM_MULTICLASS_ALWAYS_INLINE double BitsToDouble(uint64_t bits) {
    double value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
  }

  static LIGHTGBM_MULTICLASS_ALWAYS_INLINE uint64_t DoubleToBits(double value) {
    uint64_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
  }

  // Vectorizable binary64 exp(x) for x in [-700.0, 0.0] (<= 1 ULP vs std::exp).
  // Uses Cody-Waite range reduction with a 37-bit split of -ln(2) (16 trailing
  // zero bits so q * ln2_hi is exact for |q| <= 1024 even without FMA), a
  // degree-13 Taylor polynomial (1/k!, k = 2..13; remainder < 4.2e-18 << 2^-53)
  // in Estrin form, and IEEE-754 exponent scaling by 2^q (normal for [-700, 0]).
  static LIGHTGBM_MULTICLASS_ALWAYS_INLINE double FastExpNegF64(double x) {
    const double inv_ln2 = BitsToDouble(0x3ff71547652b82feULL);
    const double magic = BitsToDouble(0x4338000000000000ULL);
    const double ln2_hi = BitsToDouble(0xbfe62e42fefa0000ULL);
    const double ln2_lo = BitsToDouble(0xbd7cf79abc9e3b3aULL);

    const double qm = x * inv_ln2 + magic;
    const double qf = qm - magic;
    const double r = (x + qf * ln2_hi) + qf * ln2_lo;

    const double r2 = r * r;
    const double r4 = r2 * r2;
    const double r8 = r4 * r4;
    const double p0 = r * BitsToDouble(0x3fc5555555555555ULL) + BitsToDouble(0x3fe0000000000000ULL);
    const double p1 = r * BitsToDouble(0x3f81111111111111ULL) + BitsToDouble(0x3fa5555555555555ULL);
    const double p2 = r * BitsToDouble(0x3f2a01a01a01a01aULL) + BitsToDouble(0x3f56c16c16c16c17ULL);
    const double p3 = r * BitsToDouble(0x3ec71de3a556c734ULL) + BitsToDouble(0x3efa01a01a01a01aULL);
    const double p4 = r * BitsToDouble(0x3e5ae64567f544e4ULL) + BitsToDouble(0x3e927e4fb7789f5cULL);
    const double p5 = r * BitsToDouble(0x3de6124613a86d09ULL) + BitsToDouble(0x3e21eed8eff8d898ULL);
    const double q0 = r2 * p1 + p0;
    const double q1 = r2 * p3 + p2;
    const double q2 = r2 * p5 + p4;
    const double lo = r4 * q1 + q0;
    const double poly = r8 * q2 + lo;
    const double exp_r = 1.0 + (r2 * poly + r);

    const uint64_t qbits = DoubleToBits(qm);
    const uint64_t scale_bits = (qbits << 52) + 0x3ff0000000000000ULL;
    return exp_r * BitsToDouble(scale_bits);
  }

  template <bool kHasWeights>
  static LIGHTGBM_MULTICLASS_ALWAYS_INLINE void ComputeTile64(
      const double* LIGHTGBM_MULTICLASS_RESTRICT score,
      const int* LIGHTGBM_MULTICLASS_RESTRICT label_int,
      const label_t* LIGHTGBM_MULTICLASS_RESTRICT weights,
      size_t stride,
      data_size_t block_start,
      int num_class,
      double factor,
      double* LIGHTGBM_MULTICLASS_RESTRICT exp_buf,
      score_t* LIGHTGBM_MULTICLASS_RESTRICT gradients,
      score_t* LIGHTGBM_MULTICLASS_RESTRICT hessians) {
    alignas(32) double wmax[kSoftmaxTileSize];
    alignas(32) double wsum[kSoftmaxTileSize];
    alignas(32) double diff[kSoftmaxTileSize];

    const double* score0 = score + block_start;
    for (data_size_t j = 0; j < kSoftmaxTileSize; ++j) {
      wmax[j] = score0[j];
    }
    for (int k = 1; k < num_class; ++k) {
      const double* score_k = score + stride * static_cast<size_t>(k) + block_start;
      for (data_size_t j = 0; j < kSoftmaxTileSize; ++j) {
        const double s = score_k[j];
        wmax[j] = (s < wmax[j]) ? wmax[j] : s;
      }
    }

    for (data_size_t j = 0; j < kSoftmaxTileSize; ++j) {
      wsum[j] = 0.0;
    }
    for (int k = 0; k < num_class; ++k) {
      const double* score_k = score + stride * static_cast<size_t>(k) + block_start;
      double* exp_k = exp_buf + static_cast<size_t>(k) * kSoftmaxTileSize;
      unsigned int out_of_range = 0;
      for (data_size_t j = 0; j < kSoftmaxTileSize; ++j) {
        const double d = score_k[j] - wmax[j];
        diff[j] = d;
        out_of_range |= static_cast<unsigned int>(!(d >= -700.0 && d <= 0.0));
      }
      if (out_of_range == 0) {
        for (data_size_t j = 0; j < kSoftmaxTileSize; ++j) {
          const double e = FastExpNegF64(diff[j]);
          exp_k[j] = e;
          wsum[j] += e;
        }
      } else {
        for (data_size_t j = 0; j < kSoftmaxTileSize; ++j) {
          const double e = std::exp(diff[j]);
          exp_k[j] = e;
          wsum[j] += e;
        }
      }
    }

    if constexpr (!kHasWeights) {
      for (int k = 0; k < num_class; ++k) {
        const double* exp_k = exp_buf + static_cast<size_t>(k) * kSoftmaxTileSize;
        score_t* grad_k = gradients + stride * static_cast<size_t>(k) + block_start;
        score_t* hess_k = hessians + stride * static_cast<size_t>(k) + block_start;
        for (data_size_t j = 0; j < kSoftmaxTileSize; ++j) {
          const double p = exp_k[j] / wsum[j];
          grad_k[j] = static_cast<score_t>(p);
          hess_k[j] = static_cast<score_t>(factor * p * (1.0 - p));
        }
      }
      for (data_size_t j = 0; j < kSoftmaxTileSize; ++j) {
        const int k = label_int[block_start + j];
        if (k >= 0 && k < num_class) {
          const double p = exp_buf[static_cast<size_t>(k) * kSoftmaxTileSize + j] / wsum[j];
          gradients[stride * static_cast<size_t>(k) + block_start + j] =
              static_cast<score_t>(p - 1.0);
        }
      }
    } else {
      alignas(32) double w[kSoftmaxTileSize];
      for (data_size_t j = 0; j < kSoftmaxTileSize; ++j) {
        w[j] = static_cast<double>(weights[block_start + j]);
      }
      for (int k = 0; k < num_class; ++k) {
        const double* exp_k = exp_buf + static_cast<size_t>(k) * kSoftmaxTileSize;
        score_t* grad_k = gradients + stride * static_cast<size_t>(k) + block_start;
        score_t* hess_k = hessians + stride * static_cast<size_t>(k) + block_start;
        for (data_size_t j = 0; j < kSoftmaxTileSize; ++j) {
          const double p = exp_k[j] / wsum[j];
          const double wj = w[j];
          grad_k[j] = static_cast<score_t>(p * wj);
          hess_k[j] = static_cast<score_t>((factor * p * (1.0 - p)) * wj);
        }
      }
      for (data_size_t j = 0; j < kSoftmaxTileSize; ++j) {
        const int k = label_int[block_start + j];
        if (k >= 0 && k < num_class) {
          const double p = exp_buf[static_cast<size_t>(k) * kSoftmaxTileSize + j] / wsum[j];
          gradients[stride * static_cast<size_t>(k) + block_start + j] =
              static_cast<score_t>((p - 1.0) * w[j]);
        }
      }
    }
  }

  template <bool kHasWeights>
  static inline void ComputeScalarTail(
      const double* score,
      const int* label_int,
      const label_t* weights,
      size_t stride,
      data_size_t start,
      data_size_t end,
      int num_class,
      double factor,
      score_t* gradients,
      score_t* hessians) {
    if (start >= end) {
      return;
    }
    std::vector<double> rec(static_cast<size_t>(num_class));
    for (data_size_t i = start; i < end; ++i) {
      for (int k = 0; k < num_class; ++k) {
        rec[k] = score[stride * static_cast<size_t>(k) + i];
      }
      Common::Softmax(&rec);
      const int lbl = label_int[i];
      if constexpr (!kHasWeights) {
        for (int k = 0; k < num_class; ++k) {
          const double p = rec[k];
          const size_t idx = stride * static_cast<size_t>(k) + i;
          gradients[idx] = static_cast<score_t>(lbl == k ? (p - 1.0) : p);
          hessians[idx] = static_cast<score_t>(factor * p * (1.0 - p));
        }
      } else {
        const double wi = static_cast<double>(weights[i]);
        for (int k = 0; k < num_class; ++k) {
          const double p = rec[k];
          const size_t idx = stride * static_cast<size_t>(k) + i;
          gradients[idx] = static_cast<score_t>((lbl == k ? (p - 1.0) : p) * wi);
          hessians[idx] = static_cast<score_t>((factor * p * (1.0 - p)) * wi);
        }
      }
    }
  }

  template <bool kHasWeights>
  static void ComputeGradientsRangePortable(
      const double* score,
      const int* label_int,
      const label_t* weights,
      data_size_t num_data,
      int num_class,
      double factor,
      data_size_t start,
      data_size_t end,
      score_t* gradients,
      score_t* hessians) {
    const size_t stride = static_cast<size_t>(num_data);
    data_size_t bs = start;
    if (end - start >= kSoftmaxTileSize) {
      std::vector<double> exp_buf(static_cast<size_t>(num_class) * kSoftmaxTileSize);
      for (; bs + kSoftmaxTileSize <= end; bs += kSoftmaxTileSize) {
        ComputeTile64<kHasWeights>(
            score, label_int, weights, stride, bs, num_class, factor,
            exp_buf.data(), gradients, hessians);
      }
    }
    ComputeScalarTail<kHasWeights>(
        score, label_int, weights, stride, bs, end, num_class, factor,
        gradients, hessians);
  }

#if LIGHTGBM_MULTICLASS_RUNTIME_AVX2_FMA
  static bool HasAvx2Fma() {
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ < 8
    __builtin_cpu_init();
#endif
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
  }

  template <bool kHasWeights>
  __attribute__((target("avx2,fma")))
  static void ComputeGradientsRangeAvx2(
      const double* score,
      const int* label_int,
      const label_t* weights,
      data_size_t num_data,
      int num_class,
      double factor,
      data_size_t start,
      data_size_t end,
      score_t* gradients,
      score_t* hessians) {
    const size_t stride = static_cast<size_t>(num_data);
    data_size_t bs = start;
    if (end - start >= kSoftmaxTileSize) {
      std::vector<double> exp_buf(static_cast<size_t>(num_class) * kSoftmaxTileSize);
      for (; bs + kSoftmaxTileSize <= end; bs += kSoftmaxTileSize) {
        ComputeTile64<kHasWeights>(
            score, label_int, weights, stride, bs, num_class, factor,
            exp_buf.data(), gradients, hessians);
      }
    }
    ComputeScalarTail<kHasWeights>(
        score, label_int, weights, stride, bs, end, num_class, factor,
        gradients, hessians);
  }
#endif
};

/*!
* \brief Objective function for multiclass classification, use one-vs-all binary objective function
*/
class MulticlassOVA: public ObjectiveFunction {
 public:
  explicit MulticlassOVA(const Config& config) {
    num_class_ = config.num_class;
    for (int i = 0; i < num_class_; ++i) {
      binary_loss_.emplace_back(
        new BinaryLogloss(config, [i](label_t label) { return static_cast<int>(label) == i; }));
    }
    sigmoid_ = config.sigmoid;
  }

  explicit MulticlassOVA(const std::vector<std::string>& strs) {
    num_class_ = -1;
    sigmoid_ = -1;
    for (auto str : strs) {
      auto tokens = Common::Split(str.c_str(), ':');
      if (tokens.size() == 2) {
        if (tokens[0] == std::string("num_class")) {
          Common::Atoi(tokens[1].c_str(), &num_class_);
        } else if (tokens[0] == std::string("sigmoid")) {
          Common::Atof(tokens[1].c_str(), &sigmoid_);
        }
      }
    }
    if (num_class_ < 0) {
      Log::Fatal("Objective should contain num_class field");
    }
    if (sigmoid_ <= 0.0) {
      Log::Fatal("Sigmoid parameter %f should be greater than zero", sigmoid_);
    }
  }

  ~MulticlassOVA() {
  }

  void Init(const Metadata& metadata, data_size_t num_data) override {
    num_data_ = num_data;
    for (int i = 0; i < num_class_; ++i) {
      binary_loss_[i]->Init(metadata, num_data);
    }
  }

  void GetGradients(const double* score, score_t* gradients, score_t* hessians) const override {
    for (int i = 0; i < num_class_; ++i) {
      int64_t offset = static_cast<int64_t>(num_data_) * i;
      binary_loss_[i]->GetGradients(score + offset, gradients + offset, hessians + offset);
    }
  }

  const char* GetName() const override {
    return "multiclassova";
  }

  void ConvertOutput(const double* input, double* output) const override {
    for (int i = 0; i < num_class_; ++i) {
      output[i] = 1.0f / (1.0f + std::exp(-sigmoid_ * input[i]));
    }
  }

  std::string ToString() const override {
    std::stringstream str_buf;
    str_buf << GetName() << " ";
    str_buf << "num_class:" << num_class_ << " ";
    str_buf << "sigmoid:" << sigmoid_;
    return str_buf.str();
  }

  bool SkipEmptyClass() const override { return true; }

  int NumModelPerIteration() const override { return num_class_; }

  int NumPredictOneRow() const override { return num_class_; }

  bool NeedAccuratePrediction() const override { return false; }

  double BoostFromScore(int class_id) const override {
    return binary_loss_[class_id]->BoostFromScore(0);
  }

  bool ClassNeedTrain(int class_id) const override {
    return binary_loss_[class_id]->ClassNeedTrain(0);
  }

 protected:
  /*! \brief Number of data */
  data_size_t num_data_;
  /*! \brief Number of classes */
  int num_class_;
  std::vector<std::unique_ptr<BinaryLogloss>> binary_loss_;
  double sigmoid_;
};

}  // namespace LightGBM

#undef LIGHTGBM_MULTICLASS_ALWAYS_INLINE
#undef LIGHTGBM_MULTICLASS_RUNTIME_AVX2_FMA
#undef LIGHTGBM_MULTICLASS_RESTRICT

#endif   // LIGHTGBM_SRC_OBJECTIVE_MULTICLASS_OBJECTIVE_HPP_
