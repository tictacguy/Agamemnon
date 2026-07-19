// tensor.hpp — activation tensor (owning, F32) used inside the forward pass.
//
// Weights are handled separately as read-only, possibly-quantized views
// (see WeightRef in ops.hpp) that point straight into mmap'd files. Activations
// are small and short-lived, so we keep them dense F32 and owning for clarity.
#pragma once
#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <vector>

namespace aga {

class Tensor {
 public:
  Tensor() = default;
  explicit Tensor(std::vector<int64_t> shape) : shape_(std::move(shape)) {
    data_.resize(static_cast<size_t>(numel()), 0.0f);
  }
  Tensor(std::initializer_list<int64_t> shape) : shape_(shape) {
    data_.resize(static_cast<size_t>(numel()), 0.0f);
  }

  int64_t numel() const {
    int64_t n = 1;
    for (int64_t d : shape_) n *= d;
    return shape_.empty() ? 0 : n;
  }
  const std::vector<int64_t>& shape() const { return shape_; }
  int64_t dim(int i) const { return shape_[i]; }
  int ndim() const { return static_cast<int>(shape_.size()); }

  float* data() { return data_.data(); }
  const float* data() const { return data_.data(); }
  float& operator[](size_t i) { return data_[i]; }
  float operator[](size_t i) const { return data_[i]; }

  // Row pointer for a [rows, cols] tensor.
  float* row(int64_t r) { return data_.data() + r * shape_.back(); }
  const float* row(int64_t r) const { return data_.data() + r * shape_.back(); }

  void zero() { std::fill(data_.begin(), data_.end(), 0.0f); }
  void resize(std::vector<int64_t> shape) {
    shape_ = std::move(shape);
    data_.assign(static_cast<size_t>(numel()), 0.0f);
  }

 private:
  std::vector<int64_t> shape_;
  std::vector<float> data_;
};

}  // namespace aga
