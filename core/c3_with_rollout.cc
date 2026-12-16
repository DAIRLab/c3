#include "c3_with_rollout.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <utility>

#include "multibody/lcs_factory.h"
#include "solver_options_io.h"
#include "systems/common/quaternion_error_hessian.h"

#include "drake/common/find_runfiles.h"
#include "drake/common/text_logging.h"
#include "drake/solvers/moby_lcp_solver.h"

namespace c3 {

using Eigen::MatrixXd;
using Eigen::VectorXd;
using std::vector;

using drake::solvers::MathematicalProgramResult;

namespace {
constexpr double kInf = std::numeric_limits<double>::infinity();

LCSSimulateConfig DefaultRolloutLcpConfig() {
  LCSSimulateConfig config;
  config.regularized = true;
  config.min_exp = -16;
  config.max_exp = -2;
  return config;
}

VectorXd GetSlackCosts(const std::optional<std::vector<double>>& option,
                       const std::string& name, int n_lambda) {
  if (!option.has_value()) {
    throw std::runtime_error(fmt::format(
        "C3Options: do_final_rollout is true, but {} is not set.", name));
  }
  const auto& costs = option.value();
  if (static_cast<int>(costs.size()) != n_lambda) {
    throw std::runtime_error(fmt::format(
        "C3Options: {} has size {}, expected {} (one entry per contact "
        "variable).",
        name, costs.size(), n_lambda));
  }
  VectorXd slack_costs = Eigen::Map<const VectorXd>(costs.data(), n_lambda);
  if (n_lambda > 0 && slack_costs.minCoeff() < 0) {
    throw std::runtime_error(
        fmt::format("C3Options: {} must be non-negative.", name));
  }
  return slack_costs;
}
}  // namespace

RolloutModeFixedQP::RolloutModeFixedQP(int N, int n_x, int n_lambda, int n_u,
                                       int n_z,
                                       bool augmented_cost_on_contacts_only,
                                       const C3Options& options,
                                       multibody::LCSFactory& lcs_factory)
    : N_(N),
      n_x_(n_x),
      n_lambda_(n_lambda),
      n_u_(n_u),
      n_z_(n_z),
      augmented_cost_on_contacts_only_(augmented_cost_on_contacts_only),
      active_lambda_tolerance_(
          options.rollout_active_lambda_tolerance.value_or(1e-5)),
      lambda_slack_costs_(GetSlackCosts(options.rollout_lambda_slack_costs,
                                        "rollout_lambda_slack_costs",
                                        n_lambda)),
      eta_slack_costs_(GetSlackCosts(options.rollout_eta_slack_costs,
                                     "rollout_eta_slack_costs", n_lambda)),
      lcp_config_(DefaultRolloutLcpConfig()),
      lcs_factory_(lcs_factory),
      quaternion_indices_(
          options.rollout_quaternion_indices.value_or(std::vector<int>())),
      quaternion_weight_(options.rollout_quaternion_weight.value_or(0.0)),
      quaternion_regularizer_fraction_(
          options.rollout_quaternion_regularizer_fraction.value_or(0.0)) {
  for (int index : quaternion_indices_) {
    DRAKE_THROW_UNLESS(index >= 0 && index + 4 <= n_x_);
  }
  DRAKE_DEMAND(n_z_ == n_x_ + n_lambda_ + n_u_ ||
               n_z_ == n_x_ + 2 * n_lambda_ + n_u_);

  rollout_x_.assign(N_ + 1, VectorXd::Zero(n_x_));
  rollout_u_.assign(N_, VectorXd::Zero(n_u_));
  rollout_lambda_.assign(N_, VectorXd::Zero(n_lambda_));

  x_sol_.assign(N_ + 1, VectorXd::Zero(n_x_));
  u_sol_.assign(N_, VectorXd::Zero(n_u_));
  lambda_sol_.assign(N_, VectorXd::Zero(n_lambda_));
  eta_sol_.assign(N_, VectorXd::Zero(n_lambda_));
  lambda_slack_sol_.assign(N_, VectorXd::Zero(n_lambda_));
  eta_slack_sol_.assign(N_, VectorXd::Zero(n_lambda_));
  state_slack_lo_.resize(N_);
  state_slack_hi_.resize(N_);
  state_slack_used_.assign(N_, 0);

  InitializeQP();
  SetDefaultSolverOptions();
}

void RolloutModeFixedQP::InitializeQP() {
  for (int i = 0; i < N_ + 1; ++i) {
    x_.push_back(prog_.NewContinuousVariables(n_x_, "x" + std::to_string(i)));
    if (i == N_) break;
    lambda_.push_back(
        prog_.NewContinuousVariables(n_lambda_, "lambda" + std::to_string(i)));
    u_.push_back(prog_.NewContinuousVariables(n_u_, "u" + std::to_string(i)));
    eta_.push_back(
        prog_.NewContinuousVariables(n_lambda_, "eta" + std::to_string(i)));
    lambda_slack_.push_back(prog_.NewContinuousVariables(
        n_lambda_, "lambda_slack" + std::to_string(i)));
    eta_slack_.push_back(prog_.NewContinuousVariables(
        n_lambda_, "eta_slack" + std::to_string(i)));
  }

  // Initial state constraint (placeholder)
  initial_state_constraint_ =
      prog_
          .AddLinearEqualityConstraint(MatrixXd::Identity(n_x_, n_x_),
                                       VectorXd::Zero(n_x_), x_[0])
          .evaluator();

  // Dynamics:  [A D B −I] [x; λ; u; x_next] = −d   (placeholder)
  // Eta:       [E F H −I] [x; λ; u; η]      = −c   (placeholder)
  dynamics_constraints_.resize(N_);
  eta_constraints_.resize(N_);
  for (int i = 0; i < N_; ++i) {
    dynamics_constraints_[i] =
        prog_
            .AddLinearEqualityConstraint(
                MatrixXd::Zero(n_x_, 2 * n_x_ + n_lambda_ + n_u_),
                VectorXd::Zero(n_x_), {x_[i], lambda_[i], u_[i], x_[i + 1]})
            .evaluator();
    eta_constraints_[i] =
        prog_
            .AddLinearEqualityConstraint(
                MatrixXd::Zero(n_lambda_, n_x_ + 2 * n_lambda_ + n_u_),
                VectorXd::Zero(n_lambda_), {x_[i], lambda_[i], u_[i], eta_[i]})
            .evaluator();
  }

  // Mode constraints on [λ; η; ε_λ; ε_η], with rows (for each contact j)
  //   λⱼ + ε_λⱼ,  λⱼ − ε_λⱼ,  ηⱼ + ε_ηⱼ,  ηⱼ − ε_ηⱼ
  // The bounds set in SolveQP select the mode. Initially unconstrained.
  const int m = n_lambda_;
  const MatrixXd I = MatrixXd::Identity(m, m);
  mode_constraint_A_ = MatrixXd::Zero(4 * m, 4 * m);
  mode_constraint_A_.block(0, 0, m, m) = I;
  mode_constraint_A_.block(0, 2 * m, m, m) = I;
  mode_constraint_A_.block(m, 0, m, m) = I;
  mode_constraint_A_.block(m, 2 * m, m, m) = -I;
  mode_constraint_A_.block(2 * m, m, m, m) = I;
  mode_constraint_A_.block(2 * m, 3 * m, m, m) = I;
  mode_constraint_A_.block(3 * m, m, m, m) = I;
  mode_constraint_A_.block(3 * m, 3 * m, m, m) = -I;
  mode_constraints_.resize(N_);
  for (int i = 0; i < N_; ++i) {
    mode_constraints_[i] =
        prog_
            .AddLinearConstraint(
                mode_constraint_A_, VectorXd::Constant(4 * m, -kInf),
                VectorXd::Constant(4 * m, kInf),
                {lambda_[i], eta_[i], lambda_slack_[i], eta_slack_[i]})
            .evaluator();
    prog_.AddBoundingBoxConstraint(0, kInf, lambda_slack_[i]);
    prog_.AddBoundingBoxConstraint(0, kInf, eta_slack_[i]);
  }

  // Costs (coefficients set in SolveQP)
  target_costs_.resize(N_ + 1);
  input_costs_.resize(N_);
  augmented_costs_.resize(N_);
  const MatrixXd lambda_slack_hessian = 2 * lambda_slack_costs_.asDiagonal();
  const MatrixXd eta_slack_hessian = 2 * eta_slack_costs_.asDiagonal();
  for (int i = 0; i < N_ + 1; ++i) {
    target_costs_[i] =
        prog_
            .AddQuadraticCost(MatrixXd::Zero(n_x_, n_x_), VectorXd::Zero(n_x_),
                              x_[i], true)
            .evaluator();
    if (i == N_) break;
    input_costs_[i] =
        prog_
            .AddQuadraticCost(MatrixXd::Zero(n_u_, n_u_), VectorXd::Zero(n_u_),
                              u_[i], true)
            .evaluator();
    prog_.AddQuadraticCost(lambda_slack_hessian, VectorXd::Zero(n_lambda_),
                           lambda_slack_[i], true);
    prog_.AddQuadraticCost(eta_slack_hessian, VectorXd::Zero(n_lambda_),
                           eta_slack_[i], true);

    // ADMM augmented Lagrangian term on z = [x, λ, u] or [x, λ, u, η] (C3+)
    drake::solvers::VariableRefList z_vars = {x_[i], lambda_[i], u_[i]};
    if (n_z_ == n_x_ + 2 * n_lambda_ + n_u_) z_vars.push_back(eta_[i]);
    augmented_costs_[i] =
        prog_
            .AddQuadraticCost(MatrixXd::Zero(n_z_, n_z_), VectorXd::Zero(n_z_),
                              z_vars, true)
            .evaluator();
  }
}

void RolloutModeFixedQP::SetDefaultSolverOptions() {
  // Same defaults as C3::SetDefaultSolverOptions
  auto main_runfile =
      drake::FindRunfile("_main/core/configs/solver_options_default.yaml");
  auto external_runfile =
      drake::FindRunfile("c3/core/configs/solver_options_default.yaml");
  if (main_runfile.abspath.empty() && external_runfile.abspath.empty()) {
    throw std::runtime_error(fmt::format(
        "Could not find the default solver options YAML file. {}, {}",
        main_runfile.error, external_runfile.error));
  }
  prog_.SetSolverOptions(
      drake::yaml::LoadYamlFile<c3::SolverOptionsFromYaml>(
          main_runfile.abspath.empty() ? external_runfile.abspath
                                       : main_runfile.abspath)
          .GetAsSolverOptions(drake::solvers::OsqpSolver::id()));
}

void RolloutModeFixedQP::AddStateConstraint(const MatrixXd& A,
                                            const VectorXd& lb,
                                            const VectorXd& ub) {
  // As C3::AddLinearConstraint: every planned state, the terminal one
  // included. Elastic here: with the contact mode hard on the forces, a hard
  // state limit can be unreachable from x0 (a joint already past its
  // velocity limit, which the effort limits cannot stop within a step), and
  // the QP would be infeasible. Each row's violation s >= 0 costs
  // kStateViolationLinearCost s + kStateViolationQuadraticCost s², far above
  // the tracking costs' pull, so it acts as hard whenever it can be met.
  const int rows = A.rows();
  for (int i = 1; i <= N_; ++i) {
    const int k = i - 1;
    while (state_slack_used_[k] + rows > static_cast<int>(state_slack_lo_[k].size())) {
      auto lo = prog_.NewContinuousVariables(1, "state_slack_lo")(0);
      auto hi = prog_.NewContinuousVariables(1, "state_slack_hi")(0);
      for (const auto& s : {lo, hi}) {
        prog_.AddBoundingBoxConstraint(0, kInf, s);
        prog_.AddLinearCost(kStateViolationLinearCost * s);
        prog_.AddQuadraticCost(kStateViolationQuadraticCost * s * s, true);
      }
      state_slack_lo_[k].push_back(lo);
      state_slack_hi_[k].push_back(hi);
    }
    drake::solvers::VectorXDecisionVariable lo(rows), hi(rows);
    for (int r = 0; r < rows; ++r) {
      lo(r) = state_slack_lo_[k][state_slack_used_[k] + r];
      hi(r) = state_slack_hi_[k][state_slack_used_[k] + r];
    }
    state_slack_used_[k] += rows;
    const MatrixXd I = MatrixXd::Identity(rows, rows);
    MatrixXd A_lo(rows, A.cols() + rows), A_hi(rows, A.cols() + rows);
    A_lo << A, I;   // A x + s_lo >= lb
    A_hi << A, -I;  // A x - s_hi <= ub
    user_constraints_.push_back(prog_.AddLinearConstraint(
        A_lo, lb, VectorXd::Constant(rows, kInf), {x_[i], lo}));
    user_constraints_.push_back(prog_.AddLinearConstraint(
        A_hi, VectorXd::Constant(rows, -kInf), ub, {x_[i], hi}));
    state_slack_rows_.push_back({lo, hi});
  }
}

void RolloutModeFixedQP::AddInputConstraint(const MatrixXd& A,
                                            const VectorXd& lb,
                                            const VectorXd& ub) {
  for (int i = 0; i < N_; ++i) {
    user_constraints_.push_back(prog_.AddLinearConstraint(A, lb, ub, u_[i]));
  }
}

void RolloutModeFixedQP::AddScaledConstraint(
    const MatrixXd& A, const VectorXd& lb, const VectorXd& ub,
    const Eigen::Array<bool, Eigen::Dynamic, 1>& scaled_column,
    const drake::solvers::VectorXDecisionVariable& vars) {
  DRAKE_DEMAND(A.cols() == vars.size());
  DRAKE_DEMAND(scaled_column.size() == A.cols());
  // Coefficients for a scaling of 1; SolveQP sets them for the actual one.
  auto binding = prog_.AddLinearConstraint(A, lb, ub, vars);
  user_constraints_.push_back(binding);
  scaled_constraints_.push_back({binding, A, lb, ub, scaled_column});
}

void RolloutModeFixedQP::AddForceConstraint(const MatrixXd& A,
                                            const VectorXd& lb,
                                            const VectorXd& ub) {
  const Eigen::Array<bool, Eigen::Dynamic, 1> scaled =
      Eigen::Array<bool, Eigen::Dynamic, 1>::Constant(n_lambda_, true);
  for (int i = 0; i < N_; ++i) {
    AddScaledConstraint(A, lb, ub, scaled, lambda_[i]);
  }
}

void RolloutModeFixedQP::AddStageConstraint(const MatrixXd& A,
                                            const VectorXd& lb,
                                            const VectorXd& ub) {
  const int m = n_lambda_;
  DRAKE_THROW_UNLESS(n_z_ == n_x_ + 2 * m + n_u_);
  DRAKE_THROW_UNLESS(A.cols() == n_z_ + n_x_);
  // [x_k, λ_k, u_k, η_k, x_{k+1}]: λ and η are scaled in C3
  Eigen::Array<bool, Eigen::Dynamic, 1> scaled =
      Eigen::Array<bool, Eigen::Dynamic, 1>::Constant(A.cols(), false);
  scaled.segment(n_x_, m) = true;
  scaled.segment(n_x_ + m + n_u_, m) = true;
  for (int k = 0; k < N_; ++k) {
    drake::solvers::VectorXDecisionVariable vars(A.cols());
    vars << x_[k], lambda_[k], u_[k], eta_[k], x_[k + 1];
    AddScaledConstraint(A, lb, ub, scaled, vars);
  }
}

void RolloutModeFixedQP::RemoveConstraints() {
  for (auto& constraint : user_constraints_) {
    prog_.RemoveConstraint(constraint);
  }
  user_constraints_.clear();
  scaled_constraints_.clear();
  // The state constraints' slack variables stay in the program (it cannot
  // remove variables) for reuse; unused ones settle at 0 under their cost.
  std::fill(state_slack_used_.begin(), state_slack_used_.end(), 0);
  state_slack_rows_.clear();
}

RolloutModeFixedQP::Status RolloutModeFixedQP::Solve(const VectorXd& x0,
                                                     const C3Data& data) {
  DRAKE_DEMAND(static_cast<int>(data.u.size()) == N_);
  DRAKE_DEMAND(static_cast<int>(data.x_desired.size()) == N_ + 1);
  if (!Rollout(x0, data)) {
    status_ = Status::kLcpFailed;
  } else {
    status_ = SolveQP(x0, data) ? Status::kSuccess : Status::kQpFailed;
  }
  return status_;
}

bool RolloutModeFixedQP::SimulateStep(const LCS& lcs, const VectorXd& x,
                                      const VectorXd& u,
                                      const LCSSimulateConfig& config,
                                      VectorXd* x_next, VectorXd* lambda) {
  // Same as LCS::SimulateAndReturnForce, but reporting LCP failures instead
  // of silently returning x.
  drake::solvers::MobyLcpSolver lcp_solver;
  const VectorXd q = lcs.E()[0] * x + lcs.H()[0] * u + lcs.c()[0];
  bool success;
  if (config.regularized) {
    success = lcp_solver.SolveLcpLemkeRegularized(
        lcs.F()[0], q, lambda, config.min_exp, config.step_exp,
        config.max_exp, config.piv_tol, config.zero_tol);
  } else {
    success = lcp_solver.SolveLcpLemke(lcs.F()[0], q, lambda, config.piv_tol,
                                       config.zero_tol);
  }
  if (!success || !lambda->allFinite()) return false;
  *x_next =
      lcs.A()[0] * x + lcs.B()[0] * u + lcs.D()[0] * (*lambda) + lcs.d()[0];
  return x_next->allFinite();
}

bool RolloutModeFixedQP::Rollout(const VectorXd& x0, const C3Data& data) {
  vector<MatrixXd> A(N_), B(N_), D(N_), E(N_), F(N_), H(N_);
  vector<VectorXd> d(N_), c(N_);

  VectorXd x_curr = x0;
  rollout_x_[0] = x_curr;
  for (int i = 0; i < N_; ++i) {
    VectorXd u = data.u[i];

    // Linearize about the current state
    lcs_factory_.UpdateStateAndInput(x_curr, u);
    const LCS lcs = lcs_factory_.GenerateLCS();
    DRAKE_DEMAND(lcs.num_states() == n_x_);
    DRAKE_DEMAND(lcs.num_lambdas() == n_lambda_);
    DRAKE_DEMAND(lcs.num_inputs() == n_u_);
    A[i] = lcs.A()[0];
    B[i] = lcs.B()[0];
    D[i] = lcs.D()[0];
    d[i] = lcs.d()[0];
    E[i] = lcs.E()[0];
    F[i] = lcs.F()[0];
    H[i] = lcs.H()[0];
    c[i] = lcs.c()[0];

    // Solve the LCP and step the LCS
    VectorXd x_next, lambda;
    if (!SimulateStep(lcs, x_curr, u, lcp_config_, &x_next, &lambda)) {
      drake::log()->warn(
          "C3: LCP solve failed at rollout step {}; the mode-fixed QP is "
          "skipped and C3 uses its failed-solve fallback.",
          i);
      return false;
    }
    rollout_u_[i] = u;
    rollout_lambda_[i] = lambda;

    x_curr = x_next;
    rollout_x_[i + 1] = x_curr;
  }

  rollout_lcs_ = LCS(A, B, D, d, E, F, H, c, data.dt);
  return true;
}

MatrixXd RolloutModeFixedQP::QuaternionCenteredQ(int i,
                                                 const C3Data& data) const {
  MatrixXd Q = data.Q.at(i);
  if (quaternion_indices_.empty()) return Q;

  // Same construction as C3Controller::UpdateQuaternionCosts, but with the
  // hessian evaluated at the rollout state instead of the current state.
  // The discount matches C3::CreateCostMatricesFromC3Options.
  const double discount = std::pow(data.gamma, i);
  for (int index : quaternion_indices_) {
    const VectorXd quat_nom = rollout_x_[i].segment(index, 4);
    const VectorXd quat_des = data.x_desired[i].segment(index, 4);

    const MatrixXd quat_hessian =
        systems::common::hessian_of_squared_quaternion_angle_difference(
            quat_nom, quat_des);

    // Regularize hessian so Q is always PSD
    const double min_eigenval = quat_hessian.eigenvalues().real().minCoeff();
    const MatrixXd quat_regularizer_1 =
        std::max(0.0, -min_eigenval) * MatrixXd::Identity(4, 4);
    const MatrixXd quat_regularizer_2 = quat_des * quat_des.transpose();
    const MatrixXd quat_regularizer_3 = 1e-8 * MatrixXd::Identity(4, 4);

    Q.block(index, index, 4, 4) =
        discount * quaternion_weight_ *
        (quat_hessian + quat_regularizer_1 +
         quaternion_regularizer_fraction_ * quat_regularizer_2 +
         quat_regularizer_3);
  }
  return Q;
}

bool RolloutModeFixedQP::SolveQP(const VectorXd& x0, const C3Data& data) {
  const int m = n_lambda_;

  initial_state_constraint_->UpdateCoefficients(MatrixXd::Identity(n_x_, n_x_),
                                                x0);

  // Time-varying LCS from the rollout
  MatrixXd dyn_A(n_x_, 2 * n_x_ + m + n_u_);
  dyn_A.rightCols(n_x_) = -MatrixXd::Identity(n_x_, n_x_);
  MatrixXd eta_A(m, n_x_ + 2 * m + n_u_);
  eta_A.rightCols(m) = -MatrixXd::Identity(m, m);
  for (int i = 0; i < N_; ++i) {
    dyn_A.block(0, 0, n_x_, n_x_) = rollout_lcs_.A()[i];
    dyn_A.block(0, n_x_, n_x_, m) = rollout_lcs_.D()[i];
    dyn_A.block(0, n_x_ + m, n_x_, n_u_) = rollout_lcs_.B()[i];
    dynamics_constraints_[i]->UpdateCoefficients(dyn_A, -rollout_lcs_.d()[i]);

    eta_A.block(0, 0, m, n_x_) = rollout_lcs_.E()[i];
    eta_A.block(0, n_x_, m, m) = rollout_lcs_.F()[i];
    eta_A.block(0, n_x_ + m, m, n_u_) = rollout_lcs_.H()[i];
    eta_constraints_[i]->UpdateCoefficients(eta_A, -rollout_lcs_.c()[i]);
  }

  // Fix the mode from the rollout forces
  //   active   (λ̂ > tol): λ + ε_λ ≥ 0,     −ε_η ≤ η ≤ ε_η
  //   inactive (λ̂ ≤ tol): −ε_λ ≤ λ ≤ ε_λ,  η + ε_η ≥ 0
  for (int i = 0; i < N_; ++i) {
    VectorXd lb = VectorXd::Constant(4 * m, -kInf);
    VectorXd ub = VectorXd::Constant(4 * m, kInf);
    for (int j = 0; j < m; ++j) {
      lb(j) = 0;          // λ + ε_λ ≥ 0
      lb(2 * m + j) = 0;  // η + ε_η ≥ 0
      if (rollout_lambda_[i](j) > active_lambda_tolerance_) {
        ub(3 * m + j) = 0;  // η − ε_η ≤ 0
      } else {
        ub(m + j) = 0;  // λ − ε_λ ≤ 0
      }
    }
    mode_constraints_[i]->UpdateCoefficients(mode_constraint_A_, lb, ub);
  }

  // User constraints on C3's scaled λ, η: C3 enforces A [.., λ/s, .., η/s, ..]
  // in [lb, ub], so the physical-unit columns are A's divided by s.
  for (const auto& c : scaled_constraints_) {
    const VectorXd column_scale =
        c.scaled_column.select(VectorXd::Constant(c.A.cols(),
                                                  1.0 / data.lambda_scaling),
                               VectorXd::Ones(c.A.cols()));
    c.binding.evaluator()->UpdateCoefficients(c.A * column_scale.asDiagonal(),
                                              c.lb, c.ub);
  }

  // Target cost w.r.t. x_desired, with quaternion blocks centered about the
  // rollout, and input cost
  for (int i = 0; i < N_ + 1; ++i) {
    const MatrixXd Q = QuaternionCenteredQ(i, data);
    target_costs_[i]->UpdateCoefficients(2 * Q, -2 * Q * data.x_desired[i]);
    if (i == N_) break;
    input_costs_[i]->UpdateCoefficients(2 * data.R.at(i),
                                        -2 * data.R.at(i) * data.u_target[i]);
  }

  // ADMM terms ||S z − (δ − w)||²_G, where S maps the physical z to C3's
  // internally scaled z (λ and η are divided by the scaling factor).
  VectorXd S = VectorXd::Ones(n_z_);
  S.segment(n_x_, m) /= data.lambda_scaling;
  if (n_z_ == n_x_ + 2 * m + n_u_) {
    S.segment(n_x_ + m + n_u_, m) /= data.lambda_scaling;
  }
  for (int i = 0; i < N_; ++i) {
    MatrixXd G = data.G.at(i);
    if (augmented_cost_on_contacts_only_) {
      // Matches C3Plus::AddAugmentedCost (without the final-solve variant)
      MatrixXd G_contact = MatrixXd::Zero(n_z_, n_z_);
      G_contact.block(n_x_, n_x_, m, m) = G.block(n_x_, n_x_, m, m);
      G_contact.block(n_x_ + m + n_u_, n_x_ + m + n_u_, m, m) =
          G.block(n_x_ + m + n_u_, n_x_ + m + n_u_, m, m);
      G = G_contact;
    }
    augmented_costs_[i]->UpdateCoefficients(
        2 * S.asDiagonal() * G * S.asDiagonal(),
        -2 * S.asDiagonal() * G * data.WD.at(i));
  }

  // Warm start from the rollout
  for (int i = 0; i < N_ + 1; ++i) {
    prog_.SetInitialGuess(x_[i], rollout_x_[i]);
    if (i == N_) break;
    prog_.SetInitialGuess(u_[i], rollout_u_[i]);
    prog_.SetInitialGuess(lambda_[i], rollout_lambda_[i]);
    prog_.SetInitialGuess(eta_[i], rollout_lcs_.E()[i] * rollout_x_[i] +
                                       rollout_lcs_.F()[i] * rollout_lambda_[i] +
                                       rollout_lcs_.H()[i] * rollout_u_[i] +
                                       rollout_lcs_.c()[i]);
    prog_.SetInitialGuess(lambda_slack_[i], VectorXd::Zero(m));
    prog_.SetInitialGuess(eta_slack_[i], VectorXd::Zero(m));
  }

  const MathematicalProgramResult result = osqp_.Solve(prog_);
  if (!result.is_success()) {
    drake::log()->warn(
        "C3: mode-fixed rollout QP failed with status {}; C3 uses its "
        "failed-solve fallback.",
        result.get_solution_result());
    UseRolloutAsSolution();
    return false;
  }

  for (int i = 0; i < N_ + 1; ++i) {
    x_sol_[i] = result.GetSolution(x_[i]);
    if (i == N_) break;
    u_sol_[i] = result.GetSolution(u_[i]);
    lambda_sol_[i] = result.GetSolution(lambda_[i]);
    eta_sol_[i] = result.GetSolution(eta_[i]);
    lambda_slack_sol_[i] = result.GetSolution(lambda_slack_[i]);
    eta_slack_sol_[i] = result.GetSolution(eta_slack_[i]);
  }
  state_violation_ = 0;
  for (const auto& [lo, hi] : state_slack_rows_) {
    state_violation_ = std::max({state_violation_, result.GetSolution(lo).maxCoeff(),
                                 result.GetSolution(hi).maxCoeff()});
  }
  if (state_violation_ > 1e-3) {
    drake::log()->debug("C3: mode-fixed rollout QP bends a state constraint by {:.4g}",
                        state_violation_);
  }
  return true;
}

void RolloutModeFixedQP::UseRolloutAsSolution() {
  for (int i = 0; i < N_ + 1; ++i) {
    x_sol_[i] = rollout_x_[i];
    if (i == N_) break;
    u_sol_[i] = rollout_u_[i];
    lambda_sol_[i] = rollout_lambda_[i];
    eta_sol_[i] = rollout_lcs_.E()[i] * rollout_x_[i] +
                  rollout_lcs_.F()[i] * rollout_lambda_[i] +
                  rollout_lcs_.H()[i] * rollout_u_[i] + rollout_lcs_.c()[i];
    lambda_slack_sol_[i] = VectorXd::Zero(n_lambda_);
    eta_slack_sol_[i] = VectorXd::Zero(n_lambda_);
  }
}

}  // namespace c3
