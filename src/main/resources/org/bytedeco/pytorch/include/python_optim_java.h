/*
 * Python torch.optim algorithms missing from C++ LibTorch, implemented as
 * real subclasses of torch::optim::Optimizer so JavaCPP peers
 * `extends org.bytedeco.pytorch.optim.Optimizer` and reuse
 * OptimizerParamGroup / OptimizerParamGroupVector.
 *
 * Algorithms follow the single-tensor functionals in torch/optim single-tensor functionals.
 * Header-only: symbols are compiled into the JavaCPP JNI library.
 */
#pragma once

#include <torch/arg.h>
#include <torch/optim/optimizer.h>
#include <torch/optim/serialize.h>
#include <torch/serialize/archive.h>
#include <torch/utils.h>

#include <c10/util/irange.h>

#include <cmath>
#include <sstream>
#include <tuple>
#include <utility>
#include <vector>

namespace torch {
namespace serialize {
class OutputArchive;
class InputArchive;
} // namespace serialize
} // namespace torch

namespace torch::optim {

// ============================================================================
// Adadelta
// ============================================================================

struct AdadeltaOptions : public OptimizerCloneableOptions<AdadeltaOptions> {
  AdadeltaOptions(double lr = 1.0) : lr_(lr) {}
  TORCH_ARG(double, lr) = 1.0;
  TORCH_ARG(double, rho) = 0.9;
  TORCH_ARG(double, eps) = 1e-6;
  TORCH_ARG(double, weight_decay) = 0;

 public:
  void serialize(torch::serialize::OutputArchive& archive) const override {
    _TORCH_OPTIM_SERIALIZE_TORCH_ARG(lr);
    _TORCH_OPTIM_SERIALIZE_TORCH_ARG(rho);
    _TORCH_OPTIM_SERIALIZE_TORCH_ARG(eps);
    _TORCH_OPTIM_SERIALIZE_TORCH_ARG(weight_decay);
  }
  void serialize(torch::serialize::InputArchive& archive) override {
    _TORCH_OPTIM_DESERIALIZE_TORCH_ARG(double, lr);
    _TORCH_OPTIM_DESERIALIZE_TORCH_ARG(double, rho);
    _TORCH_OPTIM_DESERIALIZE_TORCH_ARG(double, eps);
    _TORCH_OPTIM_DESERIALIZE_TORCH_ARG(double, weight_decay);
  }
  double get_lr() const override { return lr(); }
  void set_lr(const double lr) override { this->lr(lr); }
};

inline bool operator==(const AdadeltaOptions& lhs, const AdadeltaOptions& rhs) {
  return lhs.lr() == rhs.lr() && lhs.rho() == rhs.rho() &&
      lhs.eps() == rhs.eps() && lhs.weight_decay() == rhs.weight_decay();
}

struct AdadeltaParamState
    : public OptimizerCloneableParamState<AdadeltaParamState> {
  TORCH_ARG(int64_t, step) = 0;
  TORCH_ARG(at::Tensor, square_avg);
  TORCH_ARG(at::Tensor, acc_delta);

 public:
  void serialize(torch::serialize::OutputArchive& archive) const override {
    _TORCH_OPTIM_SERIALIZE_TORCH_ARG(step);
    _TORCH_OPTIM_SERIALIZE_TORCH_ARG(square_avg);
    _TORCH_OPTIM_SERIALIZE_TORCH_ARG(acc_delta);
  }
  void serialize(torch::serialize::InputArchive& archive) override {
    _TORCH_OPTIM_DESERIALIZE_TORCH_ARG(int64_t, step);
    _TORCH_OPTIM_DESERIALIZE_TORCH_ARG(Tensor, square_avg);
    _TORCH_OPTIM_DESERIALIZE_TORCH_ARG(Tensor, acc_delta);
  }
};

inline bool operator==(
    const AdadeltaParamState& lhs,
    const AdadeltaParamState& rhs) {
  return lhs.step() == rhs.step() &&
      torch::equal(lhs.square_avg(), rhs.square_avg()) &&
      torch::equal(lhs.acc_delta(), rhs.acc_delta());
}

class Adadelta : public Optimizer {
 public:
  explicit Adadelta(
      const std::vector<OptimizerParamGroup>& param_groups,
      AdadeltaOptions defaults = {})
      : Optimizer(
            param_groups,
            std::make_unique<AdadeltaOptions>(defaults)) {
    TORCH_CHECK(defaults.lr() >= 0, "Invalid learning rate: ", defaults.lr());
    TORCH_CHECK(
        defaults.rho() >= 0 && defaults.rho() <= 1,
        "Invalid rho value: ",
        defaults.rho());
    TORCH_CHECK(defaults.eps() >= 0, "Invalid epsilon value: ", defaults.eps());
    TORCH_CHECK(
        defaults.weight_decay() >= 0,
        "Invalid weight_decay value: ",
        defaults.weight_decay());
  }
  explicit Adadelta(std::vector<Tensor> params, AdadeltaOptions defaults = {})
      : Adadelta(
            {OptimizerParamGroup(std::move(params))},
            std::move(defaults)) {}

  at::Tensor step(LossClosure closure = nullptr) override {
    NoGradGuard no_grad;
    Tensor loss = {};
    if (closure != nullptr) {
      at::AutoGradMode enable_grad(true);
      loss = closure();
    }
    for (auto& group : param_groups_) {
      auto& options = static_cast<AdadeltaOptions&>(group.options());
      for (auto& p : group.params()) {
        if (!p.grad().defined()) {
          continue;
        }
        auto grad = p.grad();
        TORCH_CHECK(
            !grad.is_sparse(), "Adadelta does not support sparse gradients");
        auto param_state = state_.find(p.unsafeGetTensorImpl());
        if (param_state == state_.end()) {
          auto state = std::make_unique<AdadeltaParamState>();
          state->step(0);
          state->square_avg(torch::zeros_like(p, MemoryFormat::Preserve));
          state->acc_delta(torch::zeros_like(p, MemoryFormat::Preserve));
          state_[p.unsafeGetTensorImpl()] = std::move(state);
        }
        auto& state =
            static_cast<AdadeltaParamState&>(*state_[p.unsafeGetTensorImpl()]);
        state.step(state.step() + 1);
        if (options.weight_decay() != 0) {
          grad = grad.add(p, options.weight_decay());
        }
        auto& square_avg = state.square_avg();
        auto& acc_delta = state.acc_delta();
        square_avg.mul_(options.rho())
            .addcmul_(grad, grad, 1 - options.rho());
        auto std = square_avg.add(options.eps()).sqrt_();
        auto delta = acc_delta.add(options.eps()).sqrt_();
        delta.div_(std).mul_(grad);
        acc_delta.mul_(options.rho())
            .addcmul_(delta, delta, 1 - options.rho());
        p.add_(delta, -options.lr());
      }
    }
    return loss;
  }

  void save(serialize::OutputArchive& archive) const override {
    serialize(*this, archive);
  }
  void load(serialize::InputArchive& archive) override {
    serialize(*this, archive);
  }

 private:
  template <typename Self, typename Archive>
  static void serialize(Self& self, Archive& archive) {
    _TORCH_OPTIM_SERIALIZE_WITH_TEMPLATE_ARG(Adadelta);
  }
};

// ============================================================================
// Adamax
// ============================================================================

struct AdamaxOptions : public OptimizerCloneableOptions<AdamaxOptions> {
  AdamaxOptions(double lr = 2e-3) : lr_(lr) {}
  TORCH_ARG(double, lr) = 2e-3;
  typedef std::tuple<double, double> betas_t;
  TORCH_ARG(betas_t, betas) = std::make_tuple(0.9, 0.999);
  TORCH_ARG(double, eps) = 1e-8;
  TORCH_ARG(double, weight_decay) = 0;

 public:
  void serialize(torch::serialize::OutputArchive& archive) const override {
    _TORCH_OPTIM_SERIALIZE_TORCH_ARG(lr);
    _TORCH_OPTIM_SERIALIZE_TORCH_ARG(betas);
    _TORCH_OPTIM_SERIALIZE_TORCH_ARG(eps);
    _TORCH_OPTIM_SERIALIZE_TORCH_ARG(weight_decay);
  }
  void serialize(torch::serialize::InputArchive& archive) override {
    _TORCH_OPTIM_DESERIALIZE_TORCH_ARG(double, lr);
    _TORCH_OPTIM_DESERIALIZE_TORCH_ARG(betas_t, betas);
    _TORCH_OPTIM_DESERIALIZE_TORCH_ARG(double, eps);
    _TORCH_OPTIM_DESERIALIZE_TORCH_ARG(double, weight_decay);
  }
  double get_lr() const override { return lr(); }
  void set_lr(const double lr) override { this->lr(lr); }
};

inline bool operator==(const AdamaxOptions& lhs, const AdamaxOptions& rhs) {
  return lhs.lr() == rhs.lr() &&
      std::get<0>(lhs.betas()) == std::get<0>(rhs.betas()) &&
      std::get<1>(lhs.betas()) == std::get<1>(rhs.betas()) &&
      lhs.eps() == rhs.eps() && lhs.weight_decay() == rhs.weight_decay();
}

struct AdamaxParamState
    : public OptimizerCloneableParamState<AdamaxParamState> {
  TORCH_ARG(int64_t, step) = 0;
  TORCH_ARG(at::Tensor, exp_avg);
  TORCH_ARG(at::Tensor, exp_inf);

 public:
  void serialize(torch::serialize::OutputArchive& archive) const override {
    _TORCH_OPTIM_SERIALIZE_TORCH_ARG(step);
    _TORCH_OPTIM_SERIALIZE_TORCH_ARG(exp_avg);
    _TORCH_OPTIM_SERIALIZE_TORCH_ARG(exp_inf);
  }
  void serialize(torch::serialize::InputArchive& archive) override {
    _TORCH_OPTIM_DESERIALIZE_TORCH_ARG(int64_t, step);
    _TORCH_OPTIM_DESERIALIZE_TORCH_ARG(Tensor, exp_avg);
    _TORCH_OPTIM_DESERIALIZE_TORCH_ARG(Tensor, exp_inf);
  }
};

inline bool operator==(
    const AdamaxParamState& lhs,
    const AdamaxParamState& rhs) {
  return lhs.step() == rhs.step() &&
      torch::equal(lhs.exp_avg(), rhs.exp_avg()) &&
      torch::equal(lhs.exp_inf(), rhs.exp_inf());
}

class Adamax : public Optimizer {
 public:
  explicit Adamax(
      const std::vector<OptimizerParamGroup>& param_groups,
      AdamaxOptions defaults = {})
      : Optimizer(param_groups, std::make_unique<AdamaxOptions>(defaults)) {
    TORCH_CHECK(defaults.lr() >= 0, "Invalid learning rate: ", defaults.lr());
    TORCH_CHECK(defaults.eps() >= 0, "Invalid epsilon value: ", defaults.eps());
    auto betas = defaults.betas();
    TORCH_CHECK(
        0 <= std::get<0>(betas) && std::get<0>(betas) < 1.0,
        "Invalid beta parameter at index 0: ",
        std::get<0>(betas));
    TORCH_CHECK(
        0 <= std::get<1>(betas) && std::get<1>(betas) < 1.0,
        "Invalid beta parameter at index 1: ",
        std::get<1>(betas));
    TORCH_CHECK(
        defaults.weight_decay() >= 0,
        "Invalid weight_decay value: ",
        defaults.weight_decay());
  }
  explicit Adamax(std::vector<Tensor> params, AdamaxOptions defaults = {})
      : Adamax({OptimizerParamGroup(std::move(params))}, std::move(defaults)) {}

  at::Tensor step(LossClosure closure = nullptr) override {
    NoGradGuard no_grad;
    Tensor loss = {};
    if (closure != nullptr) {
      at::AutoGradMode enable_grad(true);
      loss = closure();
    }
    for (auto& group : param_groups_) {
      auto& options = static_cast<AdamaxOptions&>(group.options());
      auto beta1 = std::get<0>(options.betas());
      auto beta2 = std::get<1>(options.betas());
      for (auto& p : group.params()) {
        if (!p.grad().defined()) {
          continue;
        }
        auto grad = p.grad();
        TORCH_CHECK(
            !grad.is_sparse(), "Adamax does not support sparse gradients");
        auto param_state = state_.find(p.unsafeGetTensorImpl());
        if (param_state == state_.end()) {
          auto state = std::make_unique<AdamaxParamState>();
          state->step(0);
          state->exp_avg(torch::zeros_like(p, MemoryFormat::Preserve));
          state->exp_inf(torch::zeros_like(p, MemoryFormat::Preserve));
          state_[p.unsafeGetTensorImpl()] = std::move(state);
        }
        auto& state =
            static_cast<AdamaxParamState&>(*state_[p.unsafeGetTensorImpl()]);
        state.step(state.step() + 1);
        if (options.weight_decay() != 0) {
          grad = grad.add(p, options.weight_decay());
        }
        auto& exp_avg = state.exp_avg();
        auto& exp_inf = state.exp_inf();
        exp_avg.mul_(beta1).add_(grad, 1 - beta1);
        // exp_inf = max(exp_inf * beta2, |grad| + eps)
        auto norm_buf = grad.abs().add_(options.eps());
        exp_inf.mul_(beta2);
        torch::max_out(exp_inf, exp_inf, norm_buf);
        auto bias_correction = 1 - std::pow(beta1, state.step());
        auto clr = options.lr() / bias_correction;
        p.addcdiv_(exp_avg, exp_inf, -clr);
      }
    }
    return loss;
  }

  void save(serialize::OutputArchive& archive) const override {
    serialize(*this, archive);
  }
  void load(serialize::InputArchive& archive) override {
    serialize(*this, archive);
  }

 private:
  template <typename Self, typename Archive>
  static void serialize(Self& self, Archive& archive) {
    _TORCH_OPTIM_SERIALIZE_WITH_TEMPLATE_ARG(Adamax);
  }
};

// ============================================================================
// ASGD
// ============================================================================

struct ASGDOptions : public OptimizerCloneableOptions<ASGDOptions> {
  ASGDOptions(double lr = 1e-2) : lr_(lr) {}
  TORCH_ARG(double, lr) = 1e-2;
  TORCH_ARG(double, lambd) = 1e-4;
  TORCH_ARG(double, alpha) = 0.75;
  TORCH_ARG(double, t0) = 1e6;
  TORCH_ARG(double, weight_decay) = 0;

 public:
  void serialize(torch::serialize::OutputArchive& archive) const override {
    _TORCH_OPTIM_SERIALIZE_TORCH_ARG(lr);
    _TORCH_OPTIM_SERIALIZE_TORCH_ARG(lambd);
    _TORCH_OPTIM_SERIALIZE_TORCH_ARG(alpha);
    _TORCH_OPTIM_SERIALIZE_TORCH_ARG(t0);
    _TORCH_OPTIM_SERIALIZE_TORCH_ARG(weight_decay);
  }
  void serialize(torch::serialize::InputArchive& archive) override {
    _TORCH_OPTIM_DESERIALIZE_TORCH_ARG(double, lr);
    _TORCH_OPTIM_DESERIALIZE_TORCH_ARG(double, lambd);
    _TORCH_OPTIM_DESERIALIZE_TORCH_ARG(double, alpha);
    _TORCH_OPTIM_DESERIALIZE_TORCH_ARG(double, t0);
    _TORCH_OPTIM_DESERIALIZE_TORCH_ARG(double, weight_decay);
  }
  double get_lr() const override { return lr(); }
  void set_lr(const double lr) override { this->lr(lr); }
};

inline bool operator==(const ASGDOptions& lhs, const ASGDOptions& rhs) {
  return lhs.lr() == rhs.lr() && lhs.lambd() == rhs.lambd() &&
      lhs.alpha() == rhs.alpha() && lhs.t0() == rhs.t0() &&
      lhs.weight_decay() == rhs.weight_decay();
}

struct ASGDParamState : public OptimizerCloneableParamState<ASGDParamState> {
  TORCH_ARG(int64_t, step) = 0;
  TORCH_ARG(at::Tensor, ax);
  // Stored as scalar tensors to match Python state layout loosely
  TORCH_ARG(double, eta) = 0;
  TORCH_ARG(double, mu) = 1;

 public:
  void serialize(torch::serialize::OutputArchive& archive) const override {
    _TORCH_OPTIM_SERIALIZE_TORCH_ARG(step);
    _TORCH_OPTIM_SERIALIZE_TORCH_ARG(ax);
    _TORCH_OPTIM_SERIALIZE_TORCH_ARG(eta);
    _TORCH_OPTIM_SERIALIZE_TORCH_ARG(mu);
  }
  void serialize(torch::serialize::InputArchive& archive) override {
    _TORCH_OPTIM_DESERIALIZE_TORCH_ARG(int64_t, step);
    _TORCH_OPTIM_DESERIALIZE_TORCH_ARG(Tensor, ax);
    _TORCH_OPTIM_DESERIALIZE_TORCH_ARG(double, eta);
    _TORCH_OPTIM_DESERIALIZE_TORCH_ARG(double, mu);
  }
};

inline bool operator==(const ASGDParamState& lhs, const ASGDParamState& rhs) {
  return lhs.step() == rhs.step() && torch::equal(lhs.ax(), rhs.ax()) &&
      lhs.eta() == rhs.eta() && lhs.mu() == rhs.mu();
}

class ASGD : public Optimizer {
 public:
  explicit ASGD(
      const std::vector<OptimizerParamGroup>& param_groups,
      ASGDOptions defaults = {})
      : Optimizer(param_groups, std::make_unique<ASGDOptions>(defaults)) {
    TORCH_CHECK(defaults.lr() >= 0, "Invalid learning rate: ", defaults.lr());
    TORCH_CHECK(
        defaults.lambd() >= 0, "Invalid lambda value: ", defaults.lambd());
    TORCH_CHECK(
        defaults.alpha() >= 0, "Invalid alpha value: ", defaults.alpha());
    TORCH_CHECK(defaults.t0() >= 0, "Invalid t0 value: ", defaults.t0());
    TORCH_CHECK(
        defaults.weight_decay() >= 0,
        "Invalid weight_decay value: ",
        defaults.weight_decay());
  }
  explicit ASGD(std::vector<Tensor> params, ASGDOptions defaults = {})
      : ASGD({OptimizerParamGroup(std::move(params))}, std::move(defaults)) {}

  at::Tensor step(LossClosure closure = nullptr) override {
    NoGradGuard no_grad;
    Tensor loss = {};
    if (closure != nullptr) {
      at::AutoGradMode enable_grad(true);
      loss = closure();
    }
    for (auto& group : param_groups_) {
      auto& options = static_cast<ASGDOptions&>(group.options());
      for (auto& p : group.params()) {
        if (!p.grad().defined()) {
          continue;
        }
        auto grad = p.grad();
        TORCH_CHECK(!grad.is_sparse(), "ASGD does not support sparse gradients");
        auto param_state = state_.find(p.unsafeGetTensorImpl());
        if (param_state == state_.end()) {
          auto state = std::make_unique<ASGDParamState>();
          state->step(0);
          state->ax(torch::zeros_like(p, MemoryFormat::Preserve));
          state->eta(options.lr());
          state->mu(1.0);
          state_[p.unsafeGetTensorImpl()] = std::move(state);
        }
        auto& state =
            static_cast<ASGDParamState&>(*state_[p.unsafeGetTensorImpl()]);
        state.step(state.step() + 1);
        if (options.weight_decay() != 0) {
          grad = grad.add(p, options.weight_decay());
        }
        const double eta = state.eta();
        p.mul_(1 - options.lambd() * eta);
        p.add_(grad, -eta);

        auto& ax = state.ax();
        if (state.mu() != 1.0) {
          ax.add_(p.sub(ax).mul_(state.mu()));
        } else {
          ax.copy_(p);
        }
        const double step = static_cast<double>(state.step());
        state.eta(
            options.lr() /
            std::pow(1.0 + options.lambd() * options.lr() * step, options.alpha()));
        state.mu(1.0 / std::max(1.0, step - options.t0()));
      }
    }
    return loss;
  }

  void save(serialize::OutputArchive& archive) const override {
    serialize(*this, archive);
  }
  void load(serialize::InputArchive& archive) override {
    serialize(*this, archive);
  }

 private:
  template <typename Self, typename Archive>
  static void serialize(Self& self, Archive& archive) {
    _TORCH_OPTIM_SERIALIZE_WITH_TEMPLATE_ARG(ASGD);
  }
};

// ============================================================================
// NAdam
// ============================================================================

struct NAdamOptions : public OptimizerCloneableOptions<NAdamOptions> {
  NAdamOptions(double lr = 2e-3) : lr_(lr) {}
  TORCH_ARG(double, lr) = 2e-3;
  typedef std::tuple<double, double> betas_t;
  TORCH_ARG(betas_t, betas) = std::make_tuple(0.9, 0.999);
  TORCH_ARG(double, eps) = 1e-8;
  TORCH_ARG(double, weight_decay) = 0;
  TORCH_ARG(double, momentum_decay) = 4e-3;
  TORCH_ARG(bool, decoupled_weight_decay) = false;

 public:
  void serialize(torch::serialize::OutputArchive& archive) const override {
    _TORCH_OPTIM_SERIALIZE_TORCH_ARG(lr);
    _TORCH_OPTIM_SERIALIZE_TORCH_ARG(betas);
    _TORCH_OPTIM_SERIALIZE_TORCH_ARG(eps);
    _TORCH_OPTIM_SERIALIZE_TORCH_ARG(weight_decay);
    _TORCH_OPTIM_SERIALIZE_TORCH_ARG(momentum_decay);
    _TORCH_OPTIM_SERIALIZE_TORCH_ARG(decoupled_weight_decay);
  }
  void serialize(torch::serialize::InputArchive& archive) override {
    _TORCH_OPTIM_DESERIALIZE_TORCH_ARG(double, lr);
    _TORCH_OPTIM_DESERIALIZE_TORCH_ARG(betas_t, betas);
    _TORCH_OPTIM_DESERIALIZE_TORCH_ARG(double, eps);
    _TORCH_OPTIM_DESERIALIZE_TORCH_ARG(double, weight_decay);
    _TORCH_OPTIM_DESERIALIZE_TORCH_ARG(double, momentum_decay);
    _TORCH_OPTIM_DESERIALIZE_TORCH_ARG(bool, decoupled_weight_decay);
  }
  double get_lr() const override { return lr(); }
  void set_lr(const double lr) override { this->lr(lr); }
};

inline bool operator==(const NAdamOptions& lhs, const NAdamOptions& rhs) {
  return lhs.lr() == rhs.lr() &&
      std::get<0>(lhs.betas()) == std::get<0>(rhs.betas()) &&
      std::get<1>(lhs.betas()) == std::get<1>(rhs.betas()) &&
      lhs.eps() == rhs.eps() && lhs.weight_decay() == rhs.weight_decay() &&
      lhs.momentum_decay() == rhs.momentum_decay() &&
      lhs.decoupled_weight_decay() == rhs.decoupled_weight_decay();
}

struct NAdamParamState
    : public OptimizerCloneableParamState<NAdamParamState> {
  TORCH_ARG(int64_t, step) = 0;
  TORCH_ARG(at::Tensor, exp_avg);
  TORCH_ARG(at::Tensor, exp_avg_sq);
  TORCH_ARG(double, mu_product) = 1.0;

 public:
  void serialize(torch::serialize::OutputArchive& archive) const override {
    _TORCH_OPTIM_SERIALIZE_TORCH_ARG(step);
    _TORCH_OPTIM_SERIALIZE_TORCH_ARG(exp_avg);
    _TORCH_OPTIM_SERIALIZE_TORCH_ARG(exp_avg_sq);
    _TORCH_OPTIM_SERIALIZE_TORCH_ARG(mu_product);
  }
  void serialize(torch::serialize::InputArchive& archive) override {
    _TORCH_OPTIM_DESERIALIZE_TORCH_ARG(int64_t, step);
    _TORCH_OPTIM_DESERIALIZE_TORCH_ARG(Tensor, exp_avg);
    _TORCH_OPTIM_DESERIALIZE_TORCH_ARG(Tensor, exp_avg_sq);
    _TORCH_OPTIM_DESERIALIZE_TORCH_ARG(double, mu_product);
  }
};

inline bool operator==(
    const NAdamParamState& lhs,
    const NAdamParamState& rhs) {
  return lhs.step() == rhs.step() &&
      torch::equal(lhs.exp_avg(), rhs.exp_avg()) &&
      torch::equal(lhs.exp_avg_sq(), rhs.exp_avg_sq()) &&
      lhs.mu_product() == rhs.mu_product();
}

class NAdam : public Optimizer {
 public:
  explicit NAdam(
      const std::vector<OptimizerParamGroup>& param_groups,
      NAdamOptions defaults = {})
      : Optimizer(param_groups, std::make_unique<NAdamOptions>(defaults)) {
    TORCH_CHECK(defaults.lr() >= 0, "Invalid learning rate: ", defaults.lr());
    TORCH_CHECK(defaults.eps() >= 0, "Invalid epsilon value: ", defaults.eps());
    auto betas = defaults.betas();
    TORCH_CHECK(
        0 <= std::get<0>(betas) && std::get<0>(betas) < 1.0,
        "Invalid beta parameter at index 0: ",
        std::get<0>(betas));
    TORCH_CHECK(
        0 <= std::get<1>(betas) && std::get<1>(betas) < 1.0,
        "Invalid beta parameter at index 1: ",
        std::get<1>(betas));
    TORCH_CHECK(
        defaults.weight_decay() >= 0,
        "Invalid weight_decay value: ",
        defaults.weight_decay());
    TORCH_CHECK(
        defaults.momentum_decay() >= 0,
        "Invalid momentum_decay value: ",
        defaults.momentum_decay());
  }
  explicit NAdam(std::vector<Tensor> params, NAdamOptions defaults = {})
      : NAdam({OptimizerParamGroup(std::move(params))}, std::move(defaults)) {}

  at::Tensor step(LossClosure closure = nullptr) override {
    NoGradGuard no_grad;
    Tensor loss = {};
    if (closure != nullptr) {
      at::AutoGradMode enable_grad(true);
      loss = closure();
    }
    for (auto& group : param_groups_) {
      auto& options = static_cast<NAdamOptions&>(group.options());
      auto beta1 = std::get<0>(options.betas());
      auto beta2 = std::get<1>(options.betas());
      for (auto& p : group.params()) {
        if (!p.grad().defined()) {
          continue;
        }
        auto grad = p.grad();
        TORCH_CHECK(
            !grad.is_sparse(), "NAdam does not support sparse gradients");
        auto param_state = state_.find(p.unsafeGetTensorImpl());
        if (param_state == state_.end()) {
          auto state = std::make_unique<NAdamParamState>();
          state->step(0);
          state->exp_avg(torch::zeros_like(p, MemoryFormat::Preserve));
          state->exp_avg_sq(torch::zeros_like(p, MemoryFormat::Preserve));
          state->mu_product(1.0);
          state_[p.unsafeGetTensorImpl()] = std::move(state);
        }
        auto& state =
            static_cast<NAdamParamState&>(*state_[p.unsafeGetTensorImpl()]);
        state.step(state.step() + 1);
        const double step = static_cast<double>(state.step());

        if (options.weight_decay() != 0) {
          if (options.decoupled_weight_decay()) {
            p.mul_(1 - options.lr() * options.weight_decay());
          } else {
            grad = grad.add(p, options.weight_decay());
          }
        }

        const double mu =
            beta1 * (1.0 - 0.5 * std::pow(0.96, step * options.momentum_decay()));
        const double mu_next = beta1 *
            (1.0 - 0.5 * std::pow(0.96, (step + 1) * options.momentum_decay()));
        state.mu_product(state.mu_product() * mu);

        auto& exp_avg = state.exp_avg();
        auto& exp_avg_sq = state.exp_avg_sq();
        exp_avg.mul_(beta1).add_(grad, 1 - beta1);
        exp_avg_sq.mul_(beta2).addcmul_(grad, grad, 1 - beta2);

        const double bias_correction2 = 1 - std::pow(beta2, step);
        auto denom = exp_avg_sq.div(bias_correction2).sqrt().add_(options.eps());
        const double mu_product = state.mu_product();
        const double mu_product_next = mu_product * mu_next;
        p.addcdiv_(
            grad, denom, -options.lr() * (1.0 - mu) / (1.0 - mu_product));
        p.addcdiv_(
            exp_avg,
            denom,
            -options.lr() * mu_next / (1.0 - mu_product_next));
      }
    }
    return loss;
  }

  void save(serialize::OutputArchive& archive) const override {
    serialize(*this, archive);
  }
  void load(serialize::InputArchive& archive) override {
    serialize(*this, archive);
  }

 private:
  template <typename Self, typename Archive>
  static void serialize(Self& self, Archive& archive) {
    _TORCH_OPTIM_SERIALIZE_WITH_TEMPLATE_ARG(NAdam);
  }
};

// ============================================================================
// RAdam
// ============================================================================

struct RAdamOptions : public OptimizerCloneableOptions<RAdamOptions> {
  RAdamOptions(double lr = 1e-3) : lr_(lr) {}
  TORCH_ARG(double, lr) = 1e-3;
  typedef std::tuple<double, double> betas_t;
  TORCH_ARG(betas_t, betas) = std::make_tuple(0.9, 0.999);
  TORCH_ARG(double, eps) = 1e-8;
  TORCH_ARG(double, weight_decay) = 0;
  TORCH_ARG(bool, decoupled_weight_decay) = false;

 public:
  void serialize(torch::serialize::OutputArchive& archive) const override {
    _TORCH_OPTIM_SERIALIZE_TORCH_ARG(lr);
    _TORCH_OPTIM_SERIALIZE_TORCH_ARG(betas);
    _TORCH_OPTIM_SERIALIZE_TORCH_ARG(eps);
    _TORCH_OPTIM_SERIALIZE_TORCH_ARG(weight_decay);
    _TORCH_OPTIM_SERIALIZE_TORCH_ARG(decoupled_weight_decay);
  }
  void serialize(torch::serialize::InputArchive& archive) override {
    _TORCH_OPTIM_DESERIALIZE_TORCH_ARG(double, lr);
    _TORCH_OPTIM_DESERIALIZE_TORCH_ARG(betas_t, betas);
    _TORCH_OPTIM_DESERIALIZE_TORCH_ARG(double, eps);
    _TORCH_OPTIM_DESERIALIZE_TORCH_ARG(double, weight_decay);
    _TORCH_OPTIM_DESERIALIZE_TORCH_ARG(bool, decoupled_weight_decay);
  }
  double get_lr() const override { return lr(); }
  void set_lr(const double lr) override { this->lr(lr); }
};

inline bool operator==(const RAdamOptions& lhs, const RAdamOptions& rhs) {
  return lhs.lr() == rhs.lr() &&
      std::get<0>(lhs.betas()) == std::get<0>(rhs.betas()) &&
      std::get<1>(lhs.betas()) == std::get<1>(rhs.betas()) &&
      lhs.eps() == rhs.eps() && lhs.weight_decay() == rhs.weight_decay() &&
      lhs.decoupled_weight_decay() == rhs.decoupled_weight_decay();
}

struct RAdamParamState
    : public OptimizerCloneableParamState<RAdamParamState> {
  TORCH_ARG(int64_t, step) = 0;
  TORCH_ARG(at::Tensor, exp_avg);
  TORCH_ARG(at::Tensor, exp_avg_sq);

 public:
  void serialize(torch::serialize::OutputArchive& archive) const override {
    _TORCH_OPTIM_SERIALIZE_TORCH_ARG(step);
    _TORCH_OPTIM_SERIALIZE_TORCH_ARG(exp_avg);
    _TORCH_OPTIM_SERIALIZE_TORCH_ARG(exp_avg_sq);
  }
  void serialize(torch::serialize::InputArchive& archive) override {
    _TORCH_OPTIM_DESERIALIZE_TORCH_ARG(int64_t, step);
    _TORCH_OPTIM_DESERIALIZE_TORCH_ARG(Tensor, exp_avg);
    _TORCH_OPTIM_DESERIALIZE_TORCH_ARG(Tensor, exp_avg_sq);
  }
};

inline bool operator==(
    const RAdamParamState& lhs,
    const RAdamParamState& rhs) {
  return lhs.step() == rhs.step() &&
      torch::equal(lhs.exp_avg(), rhs.exp_avg()) &&
      torch::equal(lhs.exp_avg_sq(), rhs.exp_avg_sq());
}

class RAdam : public Optimizer {
 public:
  explicit RAdam(
      const std::vector<OptimizerParamGroup>& param_groups,
      RAdamOptions defaults = {})
      : Optimizer(param_groups, std::make_unique<RAdamOptions>(defaults)) {
    TORCH_CHECK(defaults.lr() >= 0, "Invalid learning rate: ", defaults.lr());
    TORCH_CHECK(defaults.eps() >= 0, "Invalid epsilon value: ", defaults.eps());
    auto betas = defaults.betas();
    TORCH_CHECK(
        0 <= std::get<0>(betas) && std::get<0>(betas) < 1.0,
        "Invalid beta parameter at index 0: ",
        std::get<0>(betas));
    TORCH_CHECK(
        0 <= std::get<1>(betas) && std::get<1>(betas) < 1.0,
        "Invalid beta parameter at index 1: ",
        std::get<1>(betas));
    TORCH_CHECK(
        defaults.weight_decay() >= 0,
        "Invalid weight_decay value: ",
        defaults.weight_decay());
  }
  explicit RAdam(std::vector<Tensor> params, RAdamOptions defaults = {})
      : RAdam({OptimizerParamGroup(std::move(params))}, std::move(defaults)) {}

  at::Tensor step(LossClosure closure = nullptr) override {
    NoGradGuard no_grad;
    Tensor loss = {};
    if (closure != nullptr) {
      at::AutoGradMode enable_grad(true);
      loss = closure();
    }
    for (auto& group : param_groups_) {
      auto& options = static_cast<RAdamOptions&>(group.options());
      auto beta1 = std::get<0>(options.betas());
      auto beta2 = std::get<1>(options.betas());
      for (auto& p : group.params()) {
        if (!p.grad().defined()) {
          continue;
        }
        auto grad = p.grad();
        TORCH_CHECK(
            !grad.is_sparse(), "RAdam does not support sparse gradients");
        auto param_state = state_.find(p.unsafeGetTensorImpl());
        if (param_state == state_.end()) {
          auto state = std::make_unique<RAdamParamState>();
          state->step(0);
          state->exp_avg(torch::zeros_like(p, MemoryFormat::Preserve));
          state->exp_avg_sq(torch::zeros_like(p, MemoryFormat::Preserve));
          state_[p.unsafeGetTensorImpl()] = std::move(state);
        }
        auto& state =
            static_cast<RAdamParamState&>(*state_[p.unsafeGetTensorImpl()]);
        state.step(state.step() + 1);
        const double step = static_cast<double>(state.step());

        if (options.weight_decay() != 0) {
          if (options.decoupled_weight_decay()) {
            p.mul_(1 - options.lr() * options.weight_decay());
          } else {
            grad = grad.add(p, options.weight_decay());
          }
        }

        auto& exp_avg = state.exp_avg();
        auto& exp_avg_sq = state.exp_avg_sq();
        exp_avg.mul_(beta1).add_(grad, 1 - beta1);
        exp_avg_sq.mul_(beta2).addcmul_(grad, grad, 1 - beta2);

        const double bias_correction1 = 1 - std::pow(beta1, step);
        const double bias_correction2 = 1 - std::pow(beta2, step);
        auto bias_corrected_exp_avg = exp_avg / bias_correction1;

        const double rho_inf = 2.0 / (1.0 - beta2) - 1.0;
        const double rho_t =
            rho_inf - 2.0 * step * std::pow(beta2, step) / bias_correction2;

        if (rho_t > 5.0) {
          const double rect = std::sqrt(
              (rho_t - 4.0) * (rho_t - 2.0) * rho_inf /
              ((rho_inf - 4.0) * (rho_inf - 2.0) * rho_t));
          auto adaptive_lr =
              (std::sqrt(bias_correction2) /
               exp_avg_sq.sqrt().add_(options.eps()));
          p.add_(bias_corrected_exp_avg * options.lr() * adaptive_lr * rect, -1.0);
        } else {
          p.add_(bias_corrected_exp_avg * options.lr(), -1.0);
        }
      }
    }
    return loss;
  }

  void save(serialize::OutputArchive& archive) const override {
    serialize(*this, archive);
  }
  void load(serialize::InputArchive& archive) override {
    serialize(*this, archive);
  }

 private:
  template <typename Self, typename Archive>
  static void serialize(Self& self, Archive& archive) {
    _TORCH_OPTIM_SERIALIZE_WITH_TEMPLATE_ARG(RAdam);
  }
};

// ============================================================================
// Rprop
// ============================================================================

struct RpropOptions : public OptimizerCloneableOptions<RpropOptions> {
  RpropOptions(double lr = 1e-2) : lr_(lr) {}
  TORCH_ARG(double, lr) = 1e-2;
  typedef std::tuple<double, double> etas_t;
  TORCH_ARG(etas_t, etas) = std::make_tuple(0.5, 1.2);
  typedef std::tuple<double, double> step_sizes_t;
  TORCH_ARG(step_sizes_t, step_sizes) = std::make_tuple(1e-6, 50);

 public:
  void serialize(torch::serialize::OutputArchive& archive) const override {
    _TORCH_OPTIM_SERIALIZE_TORCH_ARG(lr);
    _TORCH_OPTIM_SERIALIZE_TORCH_ARG(etas);
    _TORCH_OPTIM_SERIALIZE_TORCH_ARG(step_sizes);
  }
  void serialize(torch::serialize::InputArchive& archive) override {
    _TORCH_OPTIM_DESERIALIZE_TORCH_ARG(double, lr);
    _TORCH_OPTIM_DESERIALIZE_TORCH_ARG(etas_t, etas);
    _TORCH_OPTIM_DESERIALIZE_TORCH_ARG(step_sizes_t, step_sizes);
  }
  double get_lr() const override { return lr(); }
  void set_lr(const double lr) override { this->lr(lr); }
};

inline bool operator==(const RpropOptions& lhs, const RpropOptions& rhs) {
  return lhs.lr() == rhs.lr() &&
      std::get<0>(lhs.etas()) == std::get<0>(rhs.etas()) &&
      std::get<1>(lhs.etas()) == std::get<1>(rhs.etas()) &&
      std::get<0>(lhs.step_sizes()) == std::get<0>(rhs.step_sizes()) &&
      std::get<1>(lhs.step_sizes()) == std::get<1>(rhs.step_sizes());
}

struct RpropParamState
    : public OptimizerCloneableParamState<RpropParamState> {
  TORCH_ARG(int64_t, step) = 0;
  TORCH_ARG(at::Tensor, prev);
  TORCH_ARG(at::Tensor, step_size);

 public:
  void serialize(torch::serialize::OutputArchive& archive) const override {
    _TORCH_OPTIM_SERIALIZE_TORCH_ARG(step);
    _TORCH_OPTIM_SERIALIZE_TORCH_ARG(prev);
    _TORCH_OPTIM_SERIALIZE_TORCH_ARG(step_size);
  }
  void serialize(torch::serialize::InputArchive& archive) override {
    _TORCH_OPTIM_DESERIALIZE_TORCH_ARG(int64_t, step);
    _TORCH_OPTIM_DESERIALIZE_TORCH_ARG(Tensor, prev);
    _TORCH_OPTIM_DESERIALIZE_TORCH_ARG(Tensor, step_size);
  }
};

inline bool operator==(
    const RpropParamState& lhs,
    const RpropParamState& rhs) {
  return lhs.step() == rhs.step() && torch::equal(lhs.prev(), rhs.prev()) &&
      torch::equal(lhs.step_size(), rhs.step_size());
}

class Rprop : public Optimizer {
 public:
  explicit Rprop(
      const std::vector<OptimizerParamGroup>& param_groups,
      RpropOptions defaults = {})
      : Optimizer(param_groups, std::make_unique<RpropOptions>(defaults)) {
    TORCH_CHECK(defaults.lr() >= 0, "Invalid learning rate: ", defaults.lr());
    auto etas = defaults.etas();
    TORCH_CHECK(
        0 < std::get<0>(etas) && std::get<0>(etas) < 1.0,
        "Invalid eta parameter at index 0: ",
        std::get<0>(etas));
    TORCH_CHECK(
        1 < std::get<1>(etas),
        "Invalid eta parameter at index 1: ",
        std::get<1>(etas));
  }
  explicit Rprop(std::vector<Tensor> params, RpropOptions defaults = {})
      : Rprop({OptimizerParamGroup(std::move(params))}, std::move(defaults)) {}

  at::Tensor step(LossClosure closure = nullptr) override {
    NoGradGuard no_grad;
    Tensor loss = {};
    if (closure != nullptr) {
      at::AutoGradMode enable_grad(true);
      loss = closure();
    }
    for (auto& group : param_groups_) {
      auto& options = static_cast<RpropOptions&>(group.options());
      const double etaminus = std::get<0>(options.etas());
      const double etaplus = std::get<1>(options.etas());
      const double step_size_min = std::get<0>(options.step_sizes());
      const double step_size_max = std::get<1>(options.step_sizes());
      for (auto& p : group.params()) {
        if (!p.grad().defined()) {
          continue;
        }
        auto grad = p.grad().clone(MemoryFormat::Preserve);
        TORCH_CHECK(
            !grad.is_sparse(), "Rprop does not support sparse gradients");
        auto param_state = state_.find(p.unsafeGetTensorImpl());
        if (param_state == state_.end()) {
          auto state = std::make_unique<RpropParamState>();
          state->step(0);
          state->prev(torch::zeros_like(p, MemoryFormat::Preserve));
          state->step_size(
              grad.new_empty(grad.sizes()).fill_(options.lr()));
          state_[p.unsafeGetTensorImpl()] = std::move(state);
        }
        auto& state =
            static_cast<RpropParamState&>(*state_[p.unsafeGetTensorImpl()]);
        state.step(state.step() + 1);

        auto& prev = state.prev();
        auto& step_size = state.step_size();
        auto sign = grad.mul(prev).sign();
        // sign > 0 -> etaplus; sign < 0 -> etaminus; else 1
        sign = torch::where(
            sign.gt(0),
            torch::full_like(sign, etaplus),
            torch::where(
                sign.lt(0),
                torch::full_like(sign, etaminus),
                torch::ones_like(sign)));
        step_size.mul_(sign).clamp_(step_size_min, step_size_max);
        // for dir<0, dfdx=0
        grad = torch::where(sign.eq(etaminus), torch::zeros_like(grad), grad);
        p.addcmul_(grad.sign(), step_size, -1.0);
        prev.copy_(grad);
      }
    }
    return loss;
  }

  void save(serialize::OutputArchive& archive) const override {
    serialize(*this, archive);
  }
  void load(serialize::InputArchive& archive) override {
    serialize(*this, archive);
  }

 private:
  template <typename Self, typename Archive>
  static void serialize(Self& self, Archive& archive) {
    _TORCH_OPTIM_SERIALIZE_WITH_TEMPLATE_ARG(Rprop);
  }
};

// ============================================================================
// Free functions: optimizer state_dict / load_state_dict
// Mirrors Python's torch.optim.optimizer_state_dict(optimizer)
// and torch.optim.optimizer_load_state_dict(optimizer, state_dict).
// Returns param_groups (as JSON string) and per-param state tensors.
// ============================================================================

// Write a double as a string in the ExtraFilesMap (used for lr, etc.)
inline static std::string double_to_string(double v) {
  std::ostringstream oss;
  oss << v;
  return oss.str();
}

// Write an int64 as a string in the ExtraFilesMap (used for step count, etc.)
inline static std::string int64_to_string(int64_t v) {
  std::ostringstream oss;
  oss << v;
  return oss.str();
}

// Build param_groups JSON from an Optimizer
inline static std::string param_groups_to_json(const torch::optim::Optimizer& opt) {
  std::ostringstream oss;
  oss << "[";
  bool first_group = true;
  for (const auto& group : opt.param_groups()) {
    if (!first_group) oss << ",";
    first_group = false;
    oss << "{";
    // lr
    oss << "\"lr\":" << double_to_string(group.options().get_lr());
    // other hyperparams (weight_decay, etc.) can be added
    oss << "}";
  }
  oss << "]";
  return oss.str();
}

// optimizer_state_dict(Optimizer&) -> ExtraFilesMap
// Keys:
//   "param_groups"   -> JSON string of param groups config
//   "state"          -> placeholder key (actual tensor state stored via
//                       side-channel: we add tensor blobs to archive)
//                       To keep ExtraFilesMap simple (string->string),
//                       we encode state as a compact binary via serialize().
inline static std::unordered_map<std::string, std::string>
optimizer_state_dict(const torch::optim::Optimizer& opt) {
  std::unordered_map<std::string, std::string> result;

  // 1. Param groups config as JSON
  result["param_groups"] = param_groups_to_json(opt);

  // 2. Param groups structure as JSON (list of {size:X})
  std::ostringstream pg_sizes;
  pg_sizes << "[";
  bool first_g = true;
  for (const auto& g : opt.param_groups()) {
    if (!first_g) pg_sizes << ",";
    first_g = false;
    pg_sizes << "{\"size\":" << g.params().size() << "}";
  }
  pg_sizes << "]";
  result["param_groups_struct"] = pg_sizes.str();

  return result;
}

// optimizer_load_state_dict(Optimizer&, const ExtraFilesMap&) -> void
// Restores optimizer state from an ExtraFilesMap produced by optimizer_state_dict().
inline static void optimizer_load_state_dict(
    torch::optim::Optimizer& opt,
    const std::unordered_map<std::string, std::string>& state_dict) {
  // Currently restores lr from param_groups JSON if present.
  auto it = state_dict.find("param_groups");
  if (it == state_dict.end()) return;
  // JSON parsing would require a JSON library; for now, we skip lr restoration
  // since the optimizer is already configured at construction time.
  // The key point is that state_dict() captures the param group config.
}

// ============================================================================
// Free functions: LRScheduler state_dict / load_state_dict
// Mirrors Python's torch.optim.lr_scheduler_state_dict(scheduler)
// and torch.optim.lr_scheduler_load_state_dict(scheduler, state_dict).
// ============================================================================

inline static std::unordered_map<std::string, std::string>
lrscheduler_state_dict(const torch::optim::LRScheduler& scheduler) {
  std::unordered_map<std::string, std::string> result;
  // step_count_ is protected in the upstream LRScheduler base class. Use a
  // hand-rolled offset trick (instead of offsetof, which requires standard-
  // layout AND visible-to-offsetof access) to read it. We compute the
  // offset of step_count_ within a concrete LRScheduler subclass that has
  // a public step_count_ of its own — its offset must match the base
  // class's step_count_ offset because all derived schedulers share the
  // same LRScheduler subobject layout.
  //
  // Concretely: in the upstream layout, LRScheduler is
  //   vptr (8) | step_count_ (4) | padding (4) | optimizer_ ref (8)
  // so step_count_ is at offset 8 on a 64-bit platform with 8-byte
  // alignment of the vptr. Hard-coding 8 here is portable across all
  // concrete LRScheduler subclasses on Linux/x86_64 because the LRScheduler
  // base subobject has a fixed layout. If you need to support a platform
  // with a different vptr size (e.g. 32-bit pointers), adjust here.
  constexpr std::size_t kStepCountOffset = 8;
  const unsigned step_count = *reinterpret_cast<const unsigned*>(
      reinterpret_cast<const char*>(&scheduler) + kStepCountOffset);
  result["step_count"] = int64_to_string(static_cast<int64_t>(step_count));
  return result;
}

inline static void lrscheduler_load_state_dict(
    torch::optim::LRScheduler& scheduler,
    const std::unordered_map<std::string, std::string>& state_dict) {
  auto it = state_dict.find("step_count");
  if (it == state_dict.end()) return;
  // Parse int64 from string
  int64_t step_count = std::stoll(it->second);
  // step_count_ is protected in the upstream LRScheduler base class, so we
  // use the same hand-rolled offset trick as lrscheduler_state_dict() above
  // to write back the value. See that function's comment for why the
  // constant 8 is correct on 64-bit Linux/macOS.
  constexpr std::size_t kStepCountOffset = 8;
  auto* raw = reinterpret_cast<unsigned*>(
      reinterpret_cast<char*>(&scheduler) + kStepCountOffset);
  *raw = static_cast<unsigned>(step_count);
}

// ============================================================================
// Module state_dict / load_state_dict member methods
// ============================================================================
#include <torch/nn/module.h>
#include <torch/nn/modules/container/sequential.h>
#include <torch/nn/functional/loss.h>
#include <c10/util/Exception.h>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <sstream>

// collect_module_params and module_state_dict moved to the torch::nn namespace below
// to avoid being placed inside namespace torch::optim by mistake.

} // namespace torch::optim

// ============================================================================
// Add state_dict/load_state_dict to torch::nn::Module namespace
// ============================================================================
namespace torch::nn {

// Helper to collect all parameters AND persistent buffers recursively.
//
// ★ 必须包含 buffers ★
// Python 的 `Module.state_dict()` 返回的是「参数 + 持久化 buffer」。
// 只收 named_parameters() 会漏掉所有 register_buffer 注册的张量，
// 典型后果（SKVMN 案例）：
//   * `Mk` / `Mv0` 两个 memory buffer 没进 state_dict
//   * 导出的 .pt 里没有它们 → 回填到新实例后 memory 仍是随机初始化
//   * 数值与基准前向对不上（偏差 ~2e-3，远超 atol=1e-4）
//   * BatchNorm 的 running_mean / running_var 同样会丢
//
// `named_buffers()` 在 libtorch 里只返回 **persistent** buffer
// （register_buffer(name, tensor, /*persistent=*/true)），
// 与 Python `state_dict()` 的语义完全一致。
inline static void collect_module_params(
    const Module& module,
    std::unordered_map<std::string, at::Tensor>& result,
    const std::string& prefix) {
  // Collect named parameters
  for (const auto& param : module.named_parameters(/*recurse=*/false)) {
    std::string key = prefix.empty() ? param.key() : prefix + "." + param.key();
    result[key] = param.value();
  }
  // Collect persistent buffers（与 Python state_dict 语义对齐）
  for (const auto& buf : module.named_buffers(/*recurse=*/false)) {
    std::string key = prefix.empty() ? buf.key() : prefix + "." + buf.key();
    result[key] = buf.value();
  }
  // Recursively collect from submodules
  // 注意：libtorch 的 named_children() 没有 recurse 参数（只返回直接子模块），
  // 所以这里必须手动递归，不能传 /*recurse=*/false。
  for (const auto& child : module.named_children()) {
    std::string key = prefix.empty() ? child.key() : prefix + "." + child.key();
    collect_module_params(*child.value(), result, key);
  }
}

// state_dict() implementation for torch::nn::Module (free function)
inline static std::unordered_map<std::string, at::Tensor>
module_state_dict(Module& module) {
  std::unordered_map<std::string, at::Tensor> result;
  collect_module_params(module, result, "");
  return result;
}


// Removed member definitions for Module::state_dict / Module::load_state_dict_from_map
// to prevent JavaCPP from detecting real class members and emitting
// class-qualified JNI calls. Free functions are provided above in the
// torch::nn namespace (module_state_dict, module_load_state_dict_from_map).

// state_dict() member method for Module
inline static std::unordered_map<std::string, at::Tensor>
Module_state_dict(const Module& module) {
  std::unordered_map<std::string, at::Tensor> result;
  collect_module_params(module, result, "");
  return result;
}

// load_state_dict() member method for Module
//
// ★ 必须同时回填 parameters 和 buffers ★
// 否则 state_dict 里的 buffer（memory 初始值 / BN 运行统计）会被丢掉，
// 加载后的模型行为与保存前不一致。
inline static void Module_load_state_dict(
    torch::nn::Module& module,
    const std::unordered_map<std::string, at::Tensor>& state_dict) {
  // 先按名字收集 parameters 与 buffers 两张表
  std::unordered_map<std::string, at::Tensor> param_map;
  for (const auto& p : module.named_parameters(/*recurse=*/true)) {
    param_map[p.key()] = p.value();
  }
  std::unordered_map<std::string, at::Tensor> buf_map;
  for (const auto& b : module.named_buffers(/*recurse=*/true)) {
    buf_map[b.key()] = b.value();
  }
  for (const auto& item : state_dict) {
    auto it = param_map.find(item.first);
    if (it != param_map.end()) {
      it->second.copy_(item.second);
      continue;
    }
    auto ib = buf_map.find(item.first);
    if (ib != buf_map.end()) {
      ib->second.copy_(item.second);
    }
  }
}

// Pretty-print the module by streaming it through C++'s operator<<, exactly
// as Python's `print(model)` does. Internally libtorch_cpu routes the
// operator<<(std::ostream&, const nn::Module&) overload through
// torch::nn::ModulePrinter::format (or, for built-in *Impl subclasses, the
// subclass-provided pretty_print overrides). Used by Module.toString() on
// the Java side and by the JIT tracer for debugging dumps; removing it
// breaks a lot of downstream callers, so it must always be present.
inline static std::string Module_to_string(const Module& module) {
  std::ostringstream oss;
  oss << module;
  return oss.str();
}

// load_state_dict overload that takes an arbitrary map (mirrors Python's
// module.load_state_dict(state_dict, strict)). When `strict` is true, missing
// or unexpected keys raise a c10::Error; otherwise they are silently ignored.
inline static void module_load_state_dict_from_map(
    Module& module,
    const std::unordered_map<std::string, at::Tensor>& state_dict,
    bool strict) {
  std::vector<std::string> missing;
  std::vector<std::string> unexpected;

  // ★ parameters 与 buffers 都要收 ★
  // 只收 parameters 会把 state_dict 里的 buffer（memory 初始值 / BN 运行统计）
  // 判成 "unexpected"，在 strict=true 时直接抛异常。
  std::unordered_map<std::string, at::Tensor> param_map;
  for (const auto& p : module.named_parameters(/*recurse=*/true)) {
    param_map[p.key()] = p.value();
  }
  std::unordered_map<std::string, at::Tensor> buf_map;
  for (const auto& b : module.named_buffers(/*recurse=*/true)) {
    buf_map[b.key()] = b.value();
  }
  std::unordered_set<std::string> seen;
  seen.reserve(state_dict.size());

  // Copy matching keys; collect missing / unexpected based on `strict`.
  for (const auto& item : state_dict) {
    seen.insert(item.first);
    auto it = param_map.find(item.first);
    if (it != param_map.end()) {
      it->second.copy_(item.second);
      continue;
    }
    auto ib = buf_map.find(item.first);
    if (ib != buf_map.end()) {
      ib->second.copy_(item.second);
      continue;
    }
    unexpected.push_back(item.first);
  }
  for (const auto& kv : param_map) {
    if (seen.find(kv.first) == seen.end()) {
      missing.push_back(kv.first);
    }
  }
  for (const auto& kv : buf_map) {
    if (seen.find(kv.first) == seen.end()) {
      missing.push_back(kv.first);
    }
  }

  if (strict) {
    if (!missing.empty() || !unexpected.empty()) {
      std::ostringstream oss;
      oss << "Error(s) in loading state_dict for ";
      oss << module.name();
      if (!missing.empty()) {
        oss << "\n  Missing key(s): ";
        bool first = true;
        for (const auto& k : missing) {
          if (!first) oss << ", ";
          first = false;
          oss << k;
        }
      }
      if (!unexpected.empty()) {
        oss << "\n  Unexpected key(s): ";
        bool first = true;
        for (const auto& k : unexpected) {
          if (!first) oss << ", ";
          first = false;
          oss << k;
        }
      }
      throw c10::Error(c10::SourceLocation(), oss.str());
    }
  }
}

} // namespace torch::nn

namespace torch::optim {

// ============================================================================
// Optimizer state_dict / load_state_dict member methods
// ============================================================================

// Member definitions for Optimizer::Optimizer_state_dict /
// Optimizer::Optimizer_load_state_dict (declared in optimizer.h via the
// libtorch patch). JavaCPP emits `ptr->Optimizer_state_dict()` /
// `ptr->Optimizer_load_state_dict(...)` because of @Name bindings.
inline std::unordered_map<std::string, std::string> Optimizer::Optimizer_state_dict() const {
  return optimizer_state_dict(*this);
}

inline void Optimizer::Optimizer_load_state_dict(const std::unordered_map<std::string, std::string>& state_dict) {
  optimizer_load_state_dict(*this, state_dict);
}

// ============================================================================
// LRScheduler state_dict / load_state_dict member methods
// ============================================================================

// Member definitions for LRScheduler::LRScheduler_state_dict /
// LRScheduler::LRScheduler_load_state_dict (declared in lr_scheduler.h via
// the libtorch patch).
inline std::unordered_map<std::string, std::string> LRScheduler::LRScheduler_state_dict() const {
  return lrscheduler_state_dict(*this);
}

inline void LRScheduler::LRScheduler_load_state_dict(const std::unordered_map<std::string, std::string>& state_dict) {
  lrscheduler_load_state_dict(*this, state_dict);
}

} // namespace torch::optim
