/*!
 * Copyright (c) 2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <gtest/gtest.h>

#include <LightGBM/config.h>
#include <LightGBM/meta.h>
#include <LightGBM/utils/common.h>
#include <LightGBM/utils/openmp_wrapper.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "../../src/objective/multiclass_objective.hpp"

namespace {

using LightGBM::Config;
using LightGBM::Metadata;
using LightGBM::MulticlassSoftmax;
using LightGBM::data_size_t;
using LightGBM::label_t;
using LightGBM::score_t;

uint64_t NextSplitMix64(uint64_t* state) {
  uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

void ComputeReferenceGradients(
    const double* score,
    const std::vector<label_t>& labels,
    const std::vector<label_t>* weights,
    data_size_t num_data,
    int num_class,
    std::vector<score_t>* gradients,
    std::vector<score_t>* hessians) {
  const double factor = static_cast<double>(num_class) / (num_class - 1.0f);
  const size_t total = static_cast<size_t>(num_data) * static_cast<size_t>(num_class);
  gradients->assign(total, static_cast<score_t>(0.0));
  hessians->assign(total, static_cast<score_t>(0.0));
  std::vector<double> rec(static_cast<size_t>(num_class));
  for (data_size_t i = 0; i < num_data; ++i) {
    for (int k = 0; k < num_class; ++k) {
      rec[k] = score[static_cast<size_t>(num_data) * static_cast<size_t>(k) + i];
    }
    LightGBM::Common::Softmax(&rec);
    const int lbl = static_cast<int>(labels[i]);
    for (int k = 0; k < num_class; ++k) {
      const double p = rec[k];
      const size_t idx = static_cast<size_t>(num_data) * static_cast<size_t>(k) + i;
      if (weights == nullptr) {
        (*gradients)[idx] = static_cast<score_t>(lbl == k ? (p - 1.0f) : p);
        (*hessians)[idx] = static_cast<score_t>(factor * p * (1.0f - p));
      } else {
        const double w = static_cast<double>((*weights)[i]);
        (*gradients)[idx] = static_cast<score_t>((lbl == k ? (p - 1.0f) : p) * w);
        (*hessians)[idx] = static_cast<score_t>((factor * p * (1.0f - p)) * w);
      }
    }
  }
}

void VerifyCaseMatchesReference(
    data_size_t num_data,
    int num_class,
    bool weighted,
    const std::vector<double>& scores,
    const std::vector<label_t>& labels,
    const std::vector<label_t>& weights,
    double tol) {
  Config config;
  config.num_class = num_class;
  Metadata metadata;
  metadata.Init(num_data, weighted ? 1 : 0, 0, 0, 0);
  if (num_data > 0) {
    metadata.SetLabel(labels.data(), num_data);
    if (weighted) {
      metadata.SetWeights(weights.data(), num_data);
    }
  }

  MulticlassSoftmax objective(config);
  objective.Init(metadata, num_data);

  const size_t total = static_cast<size_t>(num_data) * static_cast<size_t>(num_class);
  std::vector<score_t> grads(total, static_cast<score_t>(-99.0));
  std::vector<score_t> hess(total, static_cast<score_t>(-99.0));
  objective.GetGradients(scores.data(), grads.data(), hess.data());

  std::vector<score_t> ref_grads;
  std::vector<score_t> ref_hess;
  ComputeReferenceGradients(
      scores.data(), labels, weighted ? &weights : nullptr,
      num_data, num_class, &ref_grads, &ref_hess);

  ASSERT_EQ(grads.size(), ref_grads.size());
  ASSERT_EQ(hess.size(), ref_hess.size());
  for (size_t idx = 0; idx < total; ++idx) {
    if (std::isnan(ref_grads[idx])) {
      EXPECT_TRUE(std::isnan(grads[idx])) << "idx=" << idx;
    } else {
      EXPECT_NEAR(static_cast<double>(grads[idx]), static_cast<double>(ref_grads[idx]), tol)
          << "grad mismatch at idx=" << idx << " n=" << num_data << " k=" << num_class;
    }
    if (std::isnan(ref_hess[idx])) {
      EXPECT_TRUE(std::isnan(hess[idx])) << "idx=" << idx;
    } else {
      EXPECT_NEAR(static_cast<double>(hess[idx]), static_cast<double>(ref_hess[idx]), tol)
          << "hess mismatch at idx=" << idx << " n=" << num_data << " k=" << num_class;
    }
  }
}

}  // namespace

TEST(MulticlassSoftmaxTest, TileBoundariesUnweightedAndWeighted) {
  const data_size_t sizes[] = {0, 1, 3, 4, 63, 64, 65, 127, 128, 129, 257, 513};
  const int classes[] = {2, 3, 4, 10, 65};
  constexpr double kTol = sizeof(score_t) == sizeof(double) ? 1e-13 : 1e-6;

  for (data_size_t n : sizes) {
    for (int k : classes) {
      if (n > 257 && k > 10) {
        continue;
      }
      for (int w_mode = 0; w_mode < 2; ++w_mode) {
        const bool weighted = (w_mode == 1);
        const size_t total = static_cast<size_t>(n) * static_cast<size_t>(k);
        std::vector<double> scores(total);
        std::vector<label_t> labels(static_cast<size_t>(n));
        std::vector<label_t> weights(static_cast<size_t>(n));
        uint64_t rng = 0xfeedfacecafebeefULL ^ (static_cast<uint64_t>(n) << 16) ^
                       (static_cast<uint64_t>(k) << 4) ^ static_cast<uint64_t>(w_mode);
        for (data_size_t i = 0; i < n; ++i) {
          labels[i] = static_cast<label_t>(NextSplitMix64(&rng) % static_cast<uint64_t>(k));
          const double u = (NextSplitMix64(&rng) >> 11) * (1.0 / 9007199254740992.0);
          weights[i] = static_cast<label_t>((i % 13 == 0) ? 0.0 : (0.1 + 3.5 * u));
        }
        for (size_t idx = 0; idx < total; ++idx) {
          const double u = (NextSplitMix64(&rng) >> 11) * (1.0 / 9007199254740992.0);
          scores[idx] = (u - 0.5) * 16.0;
        }
        VerifyCaseMatchesReference(n, k, weighted, scores, labels, weights, kTol);
      }
    }
  }
}

TEST(MulticlassSoftmaxTest, ExtremeAndNonFiniteInputsFallbackExact) {
  const data_size_t n = 194;
  const int k = 5;
  const size_t total = static_cast<size_t>(n) * static_cast<size_t>(k);
  std::vector<double> scores(total, 0.0);
  std::vector<label_t> labels(static_cast<size_t>(n), static_cast<label_t>(0));
  std::vector<label_t> weights(static_cast<size_t>(n), static_cast<label_t>(1.0));
  for (data_size_t i = 0; i < n; ++i) {
    labels[i] = static_cast<label_t>(i % k);
    weights[i] = static_cast<label_t>(0.5 + 0.25 * (i % 4));
  }

  // Tile 0 (rows 0..63): isolated -700.. -1000 boundary (no huge 1e6 masking it).
  scores[0 * n + 0] = 0.0;
  scores[1 * n + 0] = -700.0;
  scores[0 * n + 1] = 0.0;
  scores[1 * n + 1] = -700.0001;
  scores[0 * n + 2] = 0.0;
  scores[1 * n + 2] = -708.5;
  scores[0 * n + 3] = 0.0;
  scores[1 * n + 3] = -745.0;
  scores[0 * n + 4] = 0.0;
  scores[1 * n + 4] = -1000.0;
  scores[0 * n + 5] = -0.0;
  scores[1 * n + 5] = 0.0;

  // Tile 1 (rows 64..127): huge finite dynamic range (including class 1 max).
  scores[2 * n + 64] = 1e6;
  scores[3 * n + 64] = -1e6;
  scores[0 * n + 65] = 1e300;
  scores[1 * n + 65] = 1e300;
  scores[1 * n + 66] = 1e6;

  // Tile 2 (rows 128..191): NaN in class 0 and later classes, +Inf, -Inf.
  scores[0 * n + 128] = std::numeric_limits<double>::quiet_NaN();
  scores[2 * n + 129] = std::numeric_limits<double>::quiet_NaN();
  scores[0 * n + 130] = std::numeric_limits<double>::infinity();
  scores[1 * n + 131] = -std::numeric_limits<double>::infinity();

  // Tail (rows 192..193): exercise underflow and NaN on scalar tail.
  scores[0 * n + 192] = 0.0;
  scores[1 * n + 192] = -745.0;
  scores[1 * n + 193] = std::numeric_limits<double>::quiet_NaN();

  constexpr double kTol = sizeof(score_t) == sizeof(double) ? 1e-13 : 1e-6;
  VerifyCaseMatchesReference(n, k, false, scores, labels, weights, kTol);
  VerifyCaseMatchesReference(n, k, true, scores, labels, weights, kTol);
}

TEST(MulticlassSoftmaxTest, MultiThreadDeterminism) {
  const data_size_t n = 1029;
  const int k = 11;
  const size_t total = static_cast<size_t>(n) * static_cast<size_t>(k);
  std::vector<double> scores(total);
  std::vector<label_t> labels(static_cast<size_t>(n));
  std::vector<label_t> weights(static_cast<size_t>(n));
  uint64_t rng = 0x123456789abcdef0ULL;
  for (data_size_t i = 0; i < n; ++i) {
    labels[i] = static_cast<label_t>(NextSplitMix64(&rng) % static_cast<uint64_t>(k));
    weights[i] = static_cast<label_t>(0.25 + ((NextSplitMix64(&rng) >> 11) * (1.0 / 9007199254740992.0)));
  }
  for (size_t idx = 0; idx < total; ++idx) {
    scores[idx] = (((NextSplitMix64(&rng) >> 11) * (1.0 / 9007199254740992.0)) - 0.5) * 20.0;
  }

  for (int weighted = 0; weighted < 2; ++weighted) {
    Config config;
    config.num_class = k;
    Metadata metadata;
    metadata.Init(n, weighted, 0, 0, 0);
    metadata.SetLabel(labels.data(), n);
    if (weighted) {
      metadata.SetWeights(weights.data(), n);
    }
    MulticlassSoftmax objective(config);
    objective.Init(metadata, n);

    const int prev_threads = OMP_NUM_THREADS();
    std::vector<score_t> g1(total), h1(total);
    OMP_SET_NUM_THREADS(1);
    objective.GetGradients(scores.data(), g1.data(), h1.data());

    for (int nt : {2, 4}) {
      std::vector<score_t> g2(total), h2(total);
      OMP_SET_NUM_THREADS(nt);
      objective.GetGradients(scores.data(), g2.data(), h2.data());
      EXPECT_EQ(std::memcmp(g1.data(), g2.data(), total * sizeof(score_t)), 0)
          << "gradient mismatch between 1 and " << nt << " threads (weighted=" << weighted << ")";
      EXPECT_EQ(std::memcmp(h1.data(), h2.data(), total * sizeof(score_t)), 0)
          << "hessian mismatch between 1 and " << nt << " threads (weighted=" << weighted << ")";
    }
    OMP_SET_NUM_THREADS(prev_threads);
  }
}
