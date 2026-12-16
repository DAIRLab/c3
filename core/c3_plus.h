#pragma once

#include <vector>

#include <Eigen/Dense>

#include "c3.h"
#include "c3_options.h"
#include "lcs.h"

namespace c3 {

// C3+ is a variant of C3 that introduces a new slack variable, η, and a new
// equality constraint, η = E * x + F * λ + H * u + c, to the QP step.
// This allows us to solve the projection step in a more efficient way (without
// solving any optimization problem).
// The z and delta vector now have the following structure [x, λ, u, η].
//
// In C3+ QP step, we solve the following problem:
//
//   min_{x, u, λ, η}   g_x ||x - x_des||² + g_u ||u||² +
//                               g_λ ||λ - λ₀||² + g_η ||η - η₀||²
//           s.t.       x_next = A * x + B * u + D * λ + d
//                      η = E * x + F * λ + H * u + c
//                      u_min ≤ u ≤ u_max
//                      x_min ≤ x ≤ x_max
//
// In C3+ projection step, we aim to solve the following problem
//
//   min_{λ, η}   w_λ ||λ - λ₀||² + w_η ||η - η₀||²
//   s.t.        0 ≤ λ ⊥ η ≥ 0
//
// where λ₀ and η₀ are the values of λ and η obtained from the QP step,
// respectively. The solution to this problem is the projection of (λ₀, η₀)
// onto the feasible set defined by the complementarity condition (i.e., λᵢ ηᵢ
// = 0 for all i, with λ ≥ 0 and η ≥ 0).
//
// To get the solution, we can simply do the following steps:
// 1. If η₀ > sqrt(w_λ/w_η) * λ₀, then λ = 0, else η = 0
// 2. [λ, η] = max(0, [λ, η])
class C3Plus final : public C3 {
 public:
  C3Plus(const LCS& LCS, const CostMatrices& costs,
         const std::vector<Eigen::VectorXd>& xdesired,
         const C3Options& options,
         multibody::LCSFactory* lcs_factory = nullptr);
  ~C3Plus() override = default;

  // Apply a coupled constraint to [x_k, lambda_k, u_k, eta_k, x_{k+1}]
  // at every stage, including the terminal next state. This exposes the
  // existing QP variables without changing the C3 projection algorithm.
  // lambda and eta are in C3's internal (scaled) units. Removed by
  // RemoveConstraints, and mirrored in the final rollout's QP.
  void AddStageLinearConstraint(const Eigen::MatrixXd& A,
                                const Eigen::VectorXd& lower,
                                const Eigen::VectorXd& upper) {
    DRAKE_DEMAND(A.cols() == n_z_ + n_x_);
    DRAKE_DEMAND(A.rows() == lower.size() && A.rows() == upper.size());
    for (int k = 0; k < N_; ++k) {
      auto variables = z_.at(k);
      variables.push_back(x_.at(k + 1));
      user_constraints_.push_back(
          prog_.AddLinearConstraint(A, lower, upper, variables));
    }
    // The final rollout's mode-fixed QP enforces the same constraint
    if (rollout_qp_) rollout_qp_->AddStageConstraint(A, lower, upper);
  }

  // A position-actuated command is a rest angle. Penalize changes along
  // the command sequence, anchoring its first entry to the previous commanded rest angle.
  void AddInputDifferenceCost(const Eigen::MatrixXd& R,
                              const Eigen::VectorXd& initial_input) {
    DRAKE_DEMAND(R.rows() == n_u_ && R.cols() == n_u_);
    prog_.AddQuadraticErrorCost(R, initial_input, u_.at(0));
    Eigen::MatrixXd weight(2 * n_u_, 2 * n_u_);
    weight << R, -R, -R, R;
    for (int k = 1; k < N_; ++k)
      prog_.AddQuadraticCost(2 * weight, Eigen::VectorXd::Zero(2 * n_u_),
                            {u_.at(k), u_.at(k - 1)});
  }

  Eigen::VectorXd SolveSingleProjection(
      const Eigen::MatrixXd& U, const Eigen::VectorXd& delta_c,
      const Eigen::MatrixXd& E, const Eigen::MatrixXd& F,
      const Eigen::MatrixXd& H, const Eigen::VectorXd& c,
      const int admm_iteration, const int& warm_start_index = -1) override;


 protected:
  std::vector<std::vector<Eigen::VectorXd>> warm_start_eta_;

 private:
  void AddAugmentedCost(const std::vector<Eigen::MatrixXd>& G,
                        const std::vector<Eigen::VectorXd>& WD,
                        const std::vector<Eigen::VectorXd>& delta,
                        bool is_final_solve) override;
  void StoreQPResults(const drake::solvers::MathematicalProgramResult& result,
                      int admm_iteration, bool is_final_solve) override;
  void UpdateLCS(const LCS& lcs) override;
  void SetInitialGuessQP(const Eigen::VectorXd& x0,
                         int admm_iteration) override;
  std::vector<drake::solvers::VectorXDecisionVariable> eta_;
  std::unique_ptr<std::vector<Eigen::VectorXd>> eta_sol_;

  // Store the following constraint η = E * x + F * λ + H * u + c
  std::vector<drake::solvers::LinearEqualityConstraint*> eta_constraints_;

};

}  // namespace c3
