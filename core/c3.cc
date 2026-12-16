#include "c3.h"

#include <chrono>
#include <iostream>

#include <Eigen/Core>
#include <drake/common/find_runfiles.h>
#include <omp.h>

#include "common/logging_utils.hpp"
#include "lcs.h"
#include "solver_options_io.h"

#include "drake/common/text_logging.h"
#include "drake/solvers/mathematical_program.h"
#include "drake/solvers/moby_lcp_solver.h"
#include "drake/solvers/osqp_solver.h"
#include "drake/solvers/solve.h"

namespace c3 {

using Eigen::MatrixXd;
using Eigen::VectorXd;
using std::vector;

using drake::solvers::MathematicalProgram;
using drake::solvers::MathematicalProgramResult;
using drake::solvers::SolutionResult;
using drake::solvers::SolverOptions;

using drake::solvers::OsqpSolver;
using drake::solvers::OsqpSolverDetails;
using drake::solvers::Solve;

C3::CostMatrices::CostMatrices(const vector<MatrixXd>& Q,
                               const vector<MatrixXd>& R,
                               const vector<MatrixXd>& G,
                               const vector<MatrixXd>& U) {
  this->Q = Q;
  this->R = R;
  this->G = G;
  this->U = U;
}

C3::C3(const LCS& lcs, const CostMatrices& costs,
       const vector<VectorXd>& x_desired, const C3Options& options,
       const int z_size, multibody::LCSFactory* lcs_factory)
    : warm_start_(options.warm_start),
      N_(lcs.N()),
      n_x_(lcs.num_states()),
      n_lambda_(lcs.num_lambdas()),
      n_u_(lcs.num_inputs()),
      n_z_(z_size),
      lcs_(lcs),
      cost_matrices_(costs),
      x_desired_(x_desired),
      options_(options),
      h_is_zero_(lcs.H()[0].isZero(0)),
      prog_(MathematicalProgram()),
      osqp_(OsqpSolver()) {
  if (warm_start_) {
    warm_start_x_.resize(options_.admm_iter + 1);
    warm_start_lambda_.resize(options_.admm_iter + 1);
    warm_start_u_.resize(options_.admm_iter + 1);
    for (int iter = 0; iter < options_.admm_iter + 1; ++iter) {
      warm_start_x_[iter].resize(N_ + 1);
      for (int i = 0; i < N_ + 1; ++i) {
        warm_start_x_[iter][i] = VectorXd::Zero(n_x_);
      }
      warm_start_lambda_[iter].resize(N_);
      for (int i = 0; i < N_; ++i) {
        warm_start_lambda_[iter][i] = VectorXd::Zero(n_lambda_);
      }
      warm_start_u_[iter].resize(N_);
      for (int i = 0; i < N_; ++i) {
        warm_start_u_[iter][i] = VectorXd::Zero(n_u_);
      }
    }
  }

  ScaleLCS();
  x_ = vector<drake::solvers::VectorXDecisionVariable>();
  u_ = vector<drake::solvers::VectorXDecisionVariable>();
  lambda_ = vector<drake::solvers::VectorXDecisionVariable>();

  z_sol_ = std::make_unique<vector<VectorXd>>();
  x_sol_ = std::make_unique<vector<VectorXd>>();
  lambda_sol_ = std::make_unique<vector<VectorXd>>();
  u_sol_ = std::make_unique<vector<VectorXd>>();
  w_sol_ = std::make_unique<vector<VectorXd>>();
  delta_sol_ = std::make_unique<vector<VectorXd>>();
  for (int i = 0; i < N_; ++i) {
    x_sol_->push_back(VectorXd::Zero(n_x_));
    lambda_sol_->push_back(VectorXd::Zero(n_lambda_));
    u_sol_->push_back(VectorXd::Zero(n_u_));
    z_sol_->push_back(VectorXd::Zero(n_z_));
    w_sol_->push_back(VectorXd::Zero(n_z_));
    delta_sol_->push_back(VectorXd::Zero(n_z_));
  }

  z_.resize(N_);
  for (int i = 0; i < N_ + 1; ++i) {
    x_.push_back(prog_.NewContinuousVariables(n_x_, "x" + std::to_string(i)));
    if (i < N_) {
      lambda_.push_back(prog_.NewContinuousVariables(
          n_lambda_, "lambda" + std::to_string(i)));
      u_.push_back(prog_.NewContinuousVariables(n_u_, "k" + std::to_string(i)));
      z_.at(i).push_back(x_.back());
      z_.at(i).push_back(lambda_.back());
      z_.at(i).push_back(u_.back());
    }
  }

  // initialize the constraint bindings
  initial_state_constraint_ = nullptr;
  initial_force_constraint_ = nullptr;

  // Add dynamics constraints
  dynamics_constraints_.resize(N_);
  MatrixXd LinEq(n_x_, 2 * n_x_ + n_lambda_ + n_u_);
  LinEq.block(0, n_x_ + n_lambda_ + n_u_, n_x_, n_x_) =
      -1 * MatrixXd::Identity(n_x_, n_x_);
  for (int i = 0; i < N_; ++i) {
    LinEq.block(0, 0, n_x_, n_x_) = lcs_.A().at(i);
    LinEq.block(0, n_x_, n_x_, n_lambda_) = lcs_.D().at(i);
    LinEq.block(0, n_x_ + n_lambda_, n_x_, n_u_) = lcs_.B().at(i);

    dynamics_constraints_[i] =
        prog_
            .AddLinearEqualityConstraint(
                LinEq, -lcs_.d().at(i),
                {x_.at(i), lambda_.at(i), u_.at(i), x_.at(i + 1)})
            .evaluator()
            .get();
  }

  // Setup QP costs
  target_costs_.resize(N_ + 1);
  input_costs_.resize(N_);
  augmented_costs_.clear();
  for (int i = 0; i < N_ + 1; ++i) {
    target_costs_[i] =
        prog_
            .AddQuadraticCost(2 * cost_matrices_.Q.at(i),
                              -2 * cost_matrices_.Q.at(i) * x_desired_.at(i),
                              x_.at(i), 1)
            .evaluator()
            .get();
    // Skip input cost at the (N + 1)th time step
    if (i == N_) break;
    input_costs_[i] = prog_
                          .AddQuadraticCost(2 * cost_matrices_.R.at(i),
                                            VectorXd::Zero(n_u_), u_.at(i), 1)
                          .evaluator();
  }

  // Set default solver options
  SetDefaultSolverOptions();

  // Final rollout + mode-fixed QP. For C3+ (z = [x, λ, u, η]), the augmented
  // cost only acts on λ and η, as in C3Plus::AddAugmentedCost.
  if (options_.do_final_rollout.value_or(false)) {
    if (lcs_factory == nullptr) {
      throw std::runtime_error(
          "C3: do_final_rollout is true, but no LCSFactory was given to the "
          "constructor.");
    }
    const bool is_c3_plus = (n_z_ == n_x_ + 2 * n_lambda_ + n_u_);
    rollout_qp_ = std::make_unique<RolloutModeFixedQP>(
        N_, n_x_, n_lambda_, n_u_, n_z_, is_c3_plus, options_, *lcs_factory);
  }
}

void C3::SetRolloutQPSolverOptions(
    const drake::solvers::SolverOptions& options) {
  if (rollout_qp_) rollout_qp_->SetSolverOptions(options);
}

void C3::SetDefaultSolverOptions() {
  // Set default solver options
  auto main_runfile =
      drake::FindRunfile("_main/core/configs/solver_options_default.yaml");
  auto external_runfile =
      drake::FindRunfile("c3/core/configs/solver_options_default.yaml");
  if (main_runfile.abspath.empty() && external_runfile.abspath.empty()) {
    throw std::runtime_error(fmt::format(
        "Could not find the default solver options YAML file. {}, {}",
        main_runfile.error, external_runfile.error));
  }
  drake::solvers::SolverOptions solver_options =
      drake::yaml::LoadYamlFile<c3::SolverOptionsFromYaml>(
          main_runfile.abspath.empty() ? external_runfile.abspath
                                       : main_runfile.abspath)
          .GetAsSolverOptions(drake::solvers::OsqpSolver::id());
  SetSolverOptions(solver_options);
}

C3::C3(const LCS& lcs, const CostMatrices& costs,
       const vector<VectorXd>& x_desired, const C3Options& options,
       multibody::LCSFactory* lcs_factory)
    : C3(lcs, costs, x_desired, options,
         lcs.num_states() + lcs.num_lambdas() + lcs.num_inputs(),
         lcs_factory) {}

C3::CostMatrices C3::CreateCostMatricesFromC3Options(const C3Options& options,
                                                     int N) {
  vector<MatrixXd> Q;  // State cost matrices.
  vector<MatrixXd> R;  // Input cost matrices.

  vector<MatrixXd> G(N, options.G);  // State-input cross-term matrices.
  vector<MatrixXd> U(N, options.U);  // Constraint matrices.

  double discount_factor = 1.0;
  for (int i = 0; i < N; ++i) {
    Q.push_back(discount_factor * options.Q);
    R.push_back(discount_factor * options.R);
    discount_factor *= options.gamma;
  }
  Q.push_back(discount_factor * options.Q);

  return CostMatrices(Q, R, G, U);  // Initialize the cost matrices.
}

void C3::ScaleLCS() {
  if (!options_.scale_lcs) {
    // If the LCS is a placeholder or scaling is disabled, we do not scale
    // the complementarity dynamics.
    AnDn_ = 1.0;
    return;
  }

  AnDn_ = lcs_.ScaleComplementarityDynamics();
}

void C3::UpdateLCS(const LCS& lcs) {
  DRAKE_DEMAND(lcs_.HasSameDimensionsAs(lcs));

  lcs_ = lcs;
  h_is_zero_ = lcs_.H()[0].isZero(0);
  ScaleLCS();

  MatrixXd LinEq = MatrixXd::Zero(n_x_, 2 * n_x_ + n_lambda_ + n_u_);
  LinEq.block(0, n_x_ + n_u_ + n_lambda_, n_x_, n_x_) =
      -1 * MatrixXd::Identity(n_x_, n_x_);
  for (int i = 0; i < N_; ++i) {
    LinEq.block(0, 0, n_x_, n_x_) = lcs_.A().at(i);
    LinEq.block(0, n_x_, n_x_, n_lambda_) = lcs_.D().at(i);
    LinEq.block(0, n_x_ + n_lambda_, n_x_, n_u_) = lcs_.B().at(i);

    dynamics_constraints_[i]->UpdateCoefficients(LinEq, -lcs_.d().at(i));
  }
}

const vector<drake::solvers::LinearEqualityConstraint*>&
C3::GetDynamicConstraints() {
  return dynamics_constraints_;
}

void C3::AddAccelerationCost(int n_q, int n_v, double weight) {
  DRAKE_DEMAND(n_q >= 0 && n_v > 0 && n_q + n_v <= n_x_);
  // (v[i] - v[i+1])' (v[i] - v[i+1]) as a quadratic in [v[i]; v[i+1]].
  MatrixXd cost_matrix = MatrixXd::Zero(2 * n_v, 2 * n_v);
  cost_matrix.block(0, 0, n_v, n_v) = MatrixXd::Identity(n_v, n_v);
  cost_matrix.block(n_v, n_v, n_v, n_v) = MatrixXd::Identity(n_v, n_v);
  cost_matrix.block(n_v, 0, n_v, n_v) = -MatrixXd::Identity(n_v, n_v);
  cost_matrix.block(0, n_v, n_v, n_v) = -MatrixXd::Identity(n_v, n_v);
  for (int i = 0; i < N_; ++i) {
    drake::solvers::VariableRefList vars;
    vars.push_back(x_.at(i).segment(n_q, n_v));
    vars.push_back(x_.at(i + 1).segment(n_q, n_v));
    prog_.AddQuadraticCost(2 * weight * cost_matrix, VectorXd::Zero(2 * n_v),
                           drake::solvers::ConcatenateVariableRefList(vars));
  }
}

void C3::UpdateTarget(const vector<VectorXd>& x_des) {
  x_desired_ = x_des;
  for (int i = 0; i < N_ + 1; ++i) {
    target_costs_[i]->UpdateCoefficients(
        2 * cost_matrices_.Q.at(i),
        -2 * cost_matrices_.Q.at(i) * x_desired_.at(i));
  }
}

void C3::UpdateInputTarget(const std::vector<Eigen::VectorXd>& u_des) {
  u_desired_ = u_des;
  for (int i = 0; i < N_; ++i) {
    input_costs_[i]->UpdateCoefficients(
                    2 * cost_matrices_.R.at(i),
                    -2 * cost_matrices_.R.at(i) * u_desired_.at(i));
  }
}

void C3::UpdateCostMatrices(const CostMatrices& costs) {
  DRAKE_DEMAND(cost_matrices_.HasSameDimensionsAs(costs));
  cost_matrices_ = costs;

  for (int i = 0; i < N_ + 1; ++i) {
    target_costs_[i]->UpdateCoefficients(
        2 * cost_matrices_.Q.at(i),
        -2 * cost_matrices_.Q.at(i) * x_desired_.at(i));
    if (i < N_) {
      if (u_desired_.size() == N_) {
        for (int i = 0; i < N_; ++i) {
          input_costs_[i]->UpdateCoefficients(
                          2 * cost_matrices_.R.at(i),
                          -2 * cost_matrices_.R.at(i) * u_desired_.at(i));
        }
      } else {
        input_costs_[i]->UpdateCoefficients(2 * cost_matrices_.R.at(i),
                                          VectorXd::Zero(n_u_));
      }
    }
  }
}

void C3::UpdateFinalCost(const Eigen::MatrixXd Q_final, const Eigen::VectorXd bias) {  

  std::vector<Eigen::MatrixXd> Q = cost_matrices_.Q;
  
  // Convert to symmetric, want 2 * Qf to match rest of C3's cost convention
  Q[N_] = Q_final + Q_final.transpose(); 

  auto* qf_evaluator = target_costs_[N_];
  qf_evaluator->UpdateCoefficients(Q[N_], 2 * bias);

  UpdateCostMatrices(CostMatrices(Q, cost_matrices_.R, cost_matrices_.G, cost_matrices_.U));
}

void C3::AddEETrackingCost(int ee_start_idx, int ee_size) {  
  ee_tracking_costs_.resize(N_+1);

  double discount_factor = 1;
  for (int i = 0; i < N_+1; i++) {
    drake::solvers::VectorXDecisionVariable ee_x = x_.at(i).segment(ee_start_idx, ee_size);

    ee_tracking_costs_[i] = 
        prog_.AddQuadraticCost(MatrixXd::Identity(ee_size, ee_size), VectorXd::Zero(ee_size), ee_x)
              .evaluator()
              .get();

    discount_factor *= options_.gamma;
  }
}

void C3::UpdateEETrackingTargetAndCost(std::vector<Eigen::VectorXd> ee_tracking_target, MatrixXd Q_ee) {
  DRAKE_DEMAND(ee_tracking_target.size() == N_+1);
  DRAKE_DEMAND(ee_tracking_costs_.size() == N_+1);
  DRAKE_DEMAND(Q_ee.rows() == Q_ee.cols());

  double discount_factor = 1;
  int ee_size = Q_ee.rows();

  for (int i = 0; i < N_+1; i++) {
    MatrixXd Q = discount_factor * Q_ee;

    ee_tracking_costs_[i]->UpdateCoefficients(
        2 * Q, -2 * Q * ee_tracking_target.at(i));

    discount_factor *= options_.gamma;
  }
}




const std::vector<drake::solvers::QuadraticCost*>& C3::GetTargetCost() {
  return target_costs_;
}

void C3::Solve(const VectorXd& x0) {
  drake::log()->debug("C3::Solve called");
  last_solve_failed_ = false;
  // The fallback inputs if the final rollout's LCP fails (SolveFinalRollout).
  previous_u_sol_ = *u_sol_;
  auto start = std::chrono::high_resolution_clock::now();
  // Set the initial state constraint
  if (initial_state_constraint_) {
    initial_state_constraint_->UpdateCoefficients(
        MatrixXd::Identity(n_x_, n_x_), x0);
  } else {
    initial_state_constraint_ =
        prog_
            .AddLinearEqualityConstraint(MatrixXd::Identity(n_x_, n_x_), x0,
                                         x_[0])
            .evaluator();
  }

  // Set the initial force constraint
  if (h_is_zero_ == 1) {  // No dependence on u, so just simulate passive system
    drake::solvers::MobyLcpSolver LcpSolver;
    VectorXd lambda0;
    LcpSolver.SolveLcpLemke(lcs_.F()[0], lcs_.E()[0] * x0 + lcs_.c()[0],
                            &lambda0);
    // Force constraints to be updated before every solve if no dependence on
    // u
    if (initial_force_constraint_) {
      initial_force_constraint_->UpdateCoefficients(
          MatrixXd::Identity(n_lambda_, n_lambda_), lambda0);
    } else {
      initial_force_constraint_ =
          prog_
              .AddLinearEqualityConstraint(
                  MatrixXd::Identity(n_lambda_, n_lambda_), lambda0, lambda_[0])
              .evaluator();
    }
  }

  // Input target used in the QP costs (also needed by the final rollout QP)
  vector<VectorXd> u_target(N_, VectorXd::Zero(n_u_));
  if (options_.penalize_input_change.value_or(true)) {
    u_target = *u_sol_;
  } else if (static_cast<int>(u_desired_.size()) == N_) {
    u_target = u_desired_;
  }

  if (options_.penalize_input_change.value_or(true)) {
    for (int i = 0; i < N_; ++i) {
      // Penalize deviation from previous input solution:  input cost is
      // (u-u_prev)' * R * (u-u_prev).
      input_costs_[i]->UpdateCoefficients(
          2 * cost_matrices_.R.at(i),
          -2 * cost_matrices_.R.at(i) * u_sol_->at(i));
    }
  }

  VectorXd delta_init = VectorXd::Zero(n_z_);
  if (options_.delta_option == 1) {
    delta_init.head(n_x_) = x0;
  }
  vector<VectorXd> delta(N_, delta_init);
  if (!initial_projection_.empty()) delta = initial_projection_;
  vector<VectorXd> w(N_, VectorXd::Zero(n_z_));
  vector<MatrixXd> G = cost_matrices_.G;

  qp_iterates_.clear();
  drake::log()->debug("C3::Solve starting ADMM iterations.");

  for (int iter = 0; iter < options_.admm_iter; iter++) {
    ADMMStep(x0, &delta, &w, &G, iter);
  }

  vector<VectorXd> WD(N_, VectorXd::Zero(n_z_));
  for (int i = 0; i < N_; ++i) {
    WD.at(i) = delta.at(i) - w.at(i);
  }

  SolveQP(x0, G, WD, delta, options_.admm_iter, true);

  *w_sol_ = w;
  *delta_sol_ = delta;

  if (!options_.end_on_qp_step) {
    drake::log()->debug("C3::Solve compute a half step.");
    *z_sol_ = delta;
    z_sol_->at(0).segment(0, n_x_) = x0;
    x_sol_->at(0) = x0;
    for (int i = 1; i < N_; ++i) {
      z_sol_->at(i).segment(0, n_x_) =
          lcs_.A().at(i - 1) * x_sol_->at(i - 1) +
          lcs_.B().at(i - 1) * u_sol_->at(i - 1) +
          lcs_.D().at(i - 1) * lambda_sol_->at(i - 1) + lcs_.d().at(i - 1);
    }
  }

  // Undoing to scaling to put variables back into correct units
  // This only scales lambda
  for (int i = 0; i < N_; ++i) {
    lambda_sol_->at(i) *= AnDn_;
    z_sol_->at(i).segment(n_x_, n_lambda_) *= AnDn_;
  }

  if (record_iterates_) {
    // z_sol_'s λ is already unscaled here.
    pre_rollout_solution_ = RecordCurrentSolution(options_.admm_iter, true,
                                                  last_solve_failed_);
  }
  if (rollout_qp_) SolveFinalRollout(x0, G, WD, u_target);

  auto finish = std::chrono::high_resolution_clock::now();
  auto elapsed = finish - start;
  solve_time_ =
      std::chrono::duration_cast<std::chrono::microseconds>(elapsed).count() /
      1e6;
  drake::log()->debug("C3::Solve completed in {} seconds.", solve_time_);
}

void C3::SolveFinalRollout(const VectorXd& x0, const vector<MatrixXd>& G,
                           const vector<VectorXd>& WD,
                           const vector<VectorXd>& u_target) {
  const RolloutModeFixedQP::C3Data data{
      .u = *u_sol_,
      .x_desired = x_desired_,
      .Q = cost_matrices_.Q,
      .R = cost_matrices_.R,
      .u_target = u_target,
      .G = G,
      .WD = WD,
      .lambda_scaling = AnDn_,
      .gamma = options_.gamma,
      .dt = lcs_.dt()};
  // If the LCP failed in the rollout or the mode-fixed QP failed, fall back
  // as for a failed C3 QP: hold x0 with the previous solve's inputs, and flag
  // the solve as failed (last_solve_failed).
  if (rollout_qp_->Solve(x0, data) != RolloutModeFixedQP::Status::kSuccess) {
    *u_sol_ = previous_u_sol_;
    SetFallbackSolution(x0, /*is_final_solve=*/true);
    return;
  }

  // Replace the C3 solution with the mode-fixed QP solution (physical units)
  const auto& x = rollout_qp_->GetStateSolution();
  const auto& u = rollout_qp_->GetInputSolution();
  const auto& lambda = rollout_qp_->GetForceSolution();
  const auto& eta = rollout_qp_->GetEtaSolution();
  for (int i = 0; i < N_; ++i) {
    x_sol_->at(i) = x[i];
    u_sol_->at(i) = u[i];
    lambda_sol_->at(i) = lambda[i];
    z_sol_->at(i).segment(0, n_x_) = x[i];
    z_sol_->at(i).segment(n_x_, n_lambda_) = lambda[i];
    z_sol_->at(i).segment(n_x_ + n_lambda_, n_u_) = u[i];
    if (n_z_ == n_x_ + 2 * n_lambda_ + n_u_) {
      z_sol_->at(i).segment(n_x_ + n_lambda_ + n_u_, n_lambda_) = eta[i];
    }
  }
  x_sol_final_ = x[N_];
}

void C3::ADMMStep(const VectorXd& x0, vector<VectorXd>* delta,
                  vector<VectorXd>* w, vector<MatrixXd>* G,
                  int admm_iteration) {
  vector<VectorXd> WD(N_, VectorXd::Zero(n_z_));

  for (int i = 0; i < N_; ++i) {
    WD.at(i) = delta->at(i) - w->at(i);
  }

  vector<VectorXd> z = SolveQP(x0, *G, WD, *delta, admm_iteration, false);

  vector<VectorXd> ZW(N_, VectorXd::Zero(n_z_));
  for (int i = 0; i < N_; ++i) {
    ZW[i] = w->at(i) + z[i];
  }

  drake::log()->debug("C3::ADMMStep SolveProjection step.");
  if (cost_matrices_.U[0].isZero(0)) {
    *delta = SolveProjection(*G, ZW, admm_iteration);
  } else {
    *delta = SolveProjection(cost_matrices_.U, ZW, admm_iteration);
  }

  for (int i = 0; i < N_; ++i) {
    w->at(i) = w->at(i) + z[i] - delta->at(i);
    w->at(i) = w->at(i) / options_.rho_scale;
    G->at(i) = G->at(i) * options_.rho_scale;
  }
}

void C3::SetInitialGuessQP(const VectorXd& x0, int admm_iteration) {
  prog_.SetInitialGuess(x_[0], x0);
  if (!warm_start_ || admm_iteration == 0)
    return;  // No warm start for the first iteration
  int index = solve_time_ / lcs_.dt();
  double weight = (solve_time_ - index * lcs_.dt()) / lcs_.dt();
  for (int i = 0; i < N_ - 1; ++i) {
    prog_.SetInitialGuess(
        x_[i], (1 - weight) * warm_start_x_[admm_iteration - 1][i] +
                   weight * warm_start_x_[admm_iteration - 1][i + 1]);
    prog_.SetInitialGuess(
        lambda_[i], (1 - weight) * warm_start_lambda_[admm_iteration - 1][i] +
                        weight * warm_start_lambda_[admm_iteration - 1][i + 1]);
    prog_.SetInitialGuess(
        u_[i], (1 - weight) * warm_start_u_[admm_iteration - 1][i] +
                   weight * warm_start_u_[admm_iteration - 1][i + 1]);
  }
  prog_.SetInitialGuess(x_[N_], warm_start_x_[admm_iteration - 1][N_]);
}

void C3::StoreQPResults(const MathematicalProgramResult& result,
                        int admm_iteration, bool is_final_solve) {
  for (int i = 0; i < N_; ++i) {
    if (is_final_solve) {
      x_sol_->at(i) = result.GetSolution(x_[i]);
      lambda_sol_->at(i) = result.GetSolution(lambda_[i]);
      u_sol_->at(i) = result.GetSolution(u_[i]);
    }
    z_sol_->at(i).segment(0, n_x_) = result.GetSolution(x_[i]);
    z_sol_->at(i).segment(n_x_, n_lambda_) = result.GetSolution(lambda_[i]);
    z_sol_->at(i).segment(n_x_ + n_lambda_, n_u_) = result.GetSolution(u_[i]);
  }
  x_sol_final_ = result.GetSolution(x_[N_]);

  if (!warm_start_)
    return;  // No warm start, so no need to update warm start parameters

  drake::log()->trace("C3::StoreQPResults storing warm start values.");
  for (int i = 0; i < N_ + 1; ++i) {
    if (i < N_) {
      warm_start_x_[admm_iteration][i] = result.GetSolution(x_[i]);
      warm_start_lambda_[admm_iteration][i] = result.GetSolution(lambda_[i]);
      warm_start_u_[admm_iteration][i] = result.GetSolution(u_[i]);
    }
    warm_start_x_[admm_iteration][N_] = result.GetSolution(x_[N_]);
  }
}

vector<VectorXd> C3::SolveQP(const VectorXd& x0, const vector<MatrixXd>& G,
                             const vector<VectorXd>& WD,
                             const vector<VectorXd>& delta, int admm_iteration,
                             bool is_final_solve) {
  AddAugmentedCost(G, WD, delta, is_final_solve);
  SetInitialGuessQP(x0, admm_iteration);

  drake::log()->trace("C3::SolveQP calling solver.");
  bool qp_ok = false;
  try {
    MathematicalProgramResult result = osqp_.Solve(prog_);
    qp_ok = result.is_success();
    if (!result.is_success()) {
      const auto& details =
          result.get_solver_details<drake::solvers::OsqpSolver>();
      drake::log()->warn(
          "C3::SolveQP failed to solve the QP with status: {} (OSQP status "
          "{}, iter {}, primal res {}, dual res {})",
          result.get_solution_result(), details.status_val, details.iter,
          details.primal_res, details.dual_res);
      SetFallbackSolution(x0, is_final_solve);
    } else {
      StoreQPResults(result, admm_iteration, is_final_solve);
    }
  } catch (const std::exception& e) {
    drake::log()->error("C3::SolveQP failed with exception: {}", e.what());
    SetFallbackSolution(x0, is_final_solve);
  }

  if (record_iterates_) {
    // z_sol_ holds this QP's solution (or the fallback), λ in scaled units.
    const bool failed = !qp_ok;
    RecordedSolution r = RecordCurrentSolution(admm_iteration, is_final_solve,
                                               failed);
    if (failed) r.x[N_] = x0;
    for (auto& lambda : r.lambda) lambda *= AnDn_;
    qp_iterates_.push_back(std::move(r));
  }

  return *z_sol_;
}

C3::RecordedSolution C3::RecordCurrentSolution(int admm_iteration,
                                               bool is_final_solve,
                                               bool qp_failed) const {
  RecordedSolution r;
  r.admm_iteration = admm_iteration;
  r.is_final_solve = is_final_solve;
  r.qp_failed = qp_failed;
  r.x.reserve(N_ + 1);
  for (int i = 0; i < N_; ++i) {
    r.x.push_back(z_sol_->at(i).segment(0, n_x_));
    r.lambda.push_back(z_sol_->at(i).segment(n_x_, n_lambda_));
    r.u.push_back(z_sol_->at(i).segment(n_x_ + n_lambda_, n_u_));
  }
  r.x.push_back(x_sol_final_.size() == n_x_ ? x_sol_final_
                                            : Eigen::VectorXd(r.x.back()));
  return r;
}

/// When the QP solver fails to find a solution (either returns an
/// unsuccessful status or throws an exception), we fall back to holding the
/// current state with the previous solve's inputs. Zero inputs would drop
/// the commanded effort (e.g. a grasp force) for a whole control period.
/// Specifically:
///   - x is set to x0 (current robot state) for all time steps
///   - u keeps the last successful solve's inputs (u_sol_, zero before any)
///   - lambda is set to zero for all time steps
void C3::SetFallbackSolution(const VectorXd& x0, bool is_final_solve) {
  last_solve_failed_ = true;
  drake::log()->warn(
      "C3::SetFallbackSolution: Using current state with the previous "
      "inputs as fallback.");
  for (int i = 0; i < N_; ++i) {
    if (is_final_solve) {
      x_sol_->at(i) = x0;
      lambda_sol_->at(i) = VectorXd::Zero(n_lambda_);
      // u_sol_->at(i) is left as the previous solve's input.
    }
    z_sol_->at(i).segment(0, n_x_) = x0;
    z_sol_->at(i).segment(n_x_, n_lambda_) = VectorXd::Zero(n_lambda_);
    z_sol_->at(i).segment(n_x_ + n_lambda_, n_u_) = u_sol_->at(i);
  }
}

void C3::AddAugmentedCost(const vector<MatrixXd>& G, const vector<VectorXd>& WD,
                          const vector<VectorXd>& delta, bool is_final_solve) {
  // Remove previous augmented costs
  for (auto& cost : augmented_costs_) {
    prog_.RemoveCost(cost);
  }
  augmented_costs_.clear();
  // Add or update augmented costs
  for (int i = 0; i < N_; ++i) {
    DRAKE_ASSERT(G.at(i).cols() == WD.at(i).rows());
    augmented_costs_.push_back(prog_.AddQuadraticCost(
        2 * G.at(i), -2 * G.at(i) * WD.at(i), z_.at(i), 1));
  }
}

vector<VectorXd> C3::SolveProjection(const vector<MatrixXd>& U,
                                     vector<VectorXd>& WZ, int admm_iteration) {
  vector<VectorXd> deltaProj(N_, VectorXd::Zero(n_z_));

  if (options_.num_threads > 0) {
    omp_set_dynamic(0);  // Explicitly disable dynamic teams
    omp_set_num_threads(options_.num_threads);  // Set number of threads
    omp_set_max_active_levels(1);  // Limit to one level of parallelism
    omp_set_schedule(omp_sched_static, 0);
  }

  // clang-format off
#pragma omp parallel for num_threads( \
    options_.num_threads) if (use_parallelization_in_projection_)
  // clang-format on

  for (int i = 0; i < N_; ++i) {
    if (warm_start_) {
      if (i == N_ - 1) {
        deltaProj[i] =
            SolveSingleProjection(U[i], WZ[i], lcs_.E()[i], lcs_.F()[i],
                                  lcs_.H()[i], lcs_.c()[i], admm_iteration, -1);
      } else {
        deltaProj[i] = SolveSingleProjection(
            U[i], WZ[i], lcs_.E()[i], lcs_.F()[i], lcs_.H()[i], lcs_.c()[i],
            admm_iteration, i + 1);
      }
    } else {
      deltaProj[i] =
          SolveSingleProjection(U[i], WZ[i], lcs_.E()[i], lcs_.F()[i],
                                lcs_.H()[i], lcs_.c()[i], admm_iteration, -1);
    }
  }

  return deltaProj;
}

void C3::AddLinearConstraint(const MatrixXd& A, const VectorXd& lower_bound,
                             const VectorXd& upper_bound,
                             ConstraintVariable constraint) {
  DRAKE_DEMAND(lower_bound.size() == A.rows());
  DRAKE_DEMAND(upper_bound.size() == A.rows());
  switch (constraint) {
    case ConstraintVariable::STATE:
      DRAKE_DEMAND(A.cols() == n_x_);
      // Every planned state, the terminal one included (x_0 is fixed).
      for (int i = 1; i <= N_; ++i) {
        user_constraints_.push_back(
            prog_.AddLinearConstraint(A, lower_bound, upper_bound, x_.at(i)));
      }
      break;
    case ConstraintVariable::INPUT:
      DRAKE_DEMAND(A.cols() == n_u_);
      for (int i = 0; i < N_; ++i) {
        user_constraints_.push_back(
            prog_.AddLinearConstraint(A, lower_bound, upper_bound, u_.at(i)));
      }
      break;
    case ConstraintVariable::FORCE:
      DRAKE_DEMAND(A.cols() == n_lambda_);
      for (int i = 0; i < N_; ++i) {
        user_constraints_.push_back(prog_.AddLinearConstraint(
            A, lower_bound, upper_bound, lambda_.at(i)));
      }
      break;
    default:
      throw std::invalid_argument("Invalid constraint variable type.");
  }

  // The final rollout's mode-fixed QP enforces the same constraint
  if (rollout_qp_) {
    if (constraint == ConstraintVariable::STATE) {
      rollout_qp_->AddStateConstraint(A, lower_bound, upper_bound);
    } else if (constraint == ConstraintVariable::INPUT) {
      rollout_qp_->AddInputConstraint(A, lower_bound, upper_bound);
    } else {
      rollout_qp_->AddForceConstraint(A, lower_bound, upper_bound);
    }
  }
}

void C3::AddLinearConstraint(const Eigen::RowVectorXd& A, double lower_bound,
                             double upper_bound,
                             ConstraintVariable constraint) {
  VectorXd lb(1);
  lb << lower_bound;
  VectorXd ub(1);
  ub << upper_bound;
  AddLinearConstraint(A, lb, ub, constraint);
}

void C3::RemoveConstraints() {
  for (auto& userconstraint : user_constraints_) {
    prog_.RemoveConstraint(userconstraint);
  }
  user_constraints_.clear();
  if (rollout_qp_) rollout_qp_->RemoveConstraints();
}

const vector<LinearConstraintBinding>& C3::GetLinearConstraints() {
  return user_constraints_;
}

}  // namespace c3
