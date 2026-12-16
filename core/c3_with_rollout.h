#pragma once

#include <vector>

#include <Eigen/Dense>

#include "c3_options.h"
#include "lcs.h"

#include "drake/solvers/mathematical_program.h"
#include "drake/solvers/osqp_solver.h"

namespace c3 {

namespace multibody {
class LCSFactory;
}  // namespace multibody

/*!
 * Final rollout + mode-fixed QP step for C3, enabled with
 * C3Options::do_final_rollout. Owned and called by C3::Solve after the usual
 * C3 solve:
 *
 *  1. Rollout: starting from x0, at each step i the system is linearized about
 *     (x_i, u_i) (u_i from the C3 solution) with the LCSFactory, and the
 *     resulting LCS is simulated (LCP solve) to give x_{i+1} and λ_i.
 *  2. Mode-fixed QP: the C3 final QP, with the following modifications:
 *     - The dynamics are the time-varying LCS from the rollout linearizations.
 *     - The contact mode is fixed by the rollout forces: if λ̂ᵢⱼ > tol then
 *       ηᵢⱼ = 0 and λᵢⱼ ≥ 0, else λᵢⱼ = 0 and ηᵢⱼ ≥ 0, where
 *       η = Ex + Fλ + Hu + c. These are softened by separate slacks
 *       ε_λ ≥ 0 on the force side and ε_η ≥ 0 on the η side:
 *         active   (λ̂ > tol): λ + ε_λ ≥ 0,      −ε_η ≤ η ≤ ε_η
 *         inactive (λ̂ ≤ tol): −ε_λ ≤ λ ≤ ε_λ,   η + ε_η ≥ 0
 *       with cost ε_λᵀ diag(rollout_lambda_slack_costs) ε_λ
 *               + ε_ηᵀ diag(rollout_eta_slack_costs) ε_η.
 *       (Separate slacks, so that an η slack needed for the linearization
 *       mismatch does not also let λ range over ±ε; the force slack can be
 *       priced much higher.) The QP stays feasible: ε_η can absorb any η.
 *     - The cost is the C3 target and input cost plus the ADMM augmented
 *       Lagrangian terms from the last C3 iteration, ||z - (δ - w)||²_G. The
 *       C3+ final-solve augmented cost (final_augmented_cost_contact_*) is NOT
 *       used.
 *     - Quaternion blocks of Q (if C3Options::rollout_quaternion_indices is
 *       set) are replaced by the hessian of the squared angle error centered
 *       about the rollout trajectory, while the target remains x_desired.
 *
 * The mode-fixed QP is formulated in physical (unscaled) units of λ, so the
 * ADMM terms, which C3 stores in scaled units, are transformed accordingly.
 *
 * Fallbacks (see GetStatus()):
 *  - If the LCP solver fails at any rollout step, the QP is not solved and C3
 *    falls back as for a failed QP (C3::SetFallbackSolution with the previous
 *    solve's inputs; C3::last_solve_failed()).
 *  - If the QP fails, this class's solution is the rollout trajectory, and C3
 *    falls back as for a failed QP too.
 */
class RolloutModeFixedQP {
 public:
  enum class Status {
    kNotRun,     // Solve has not been called
    kSuccess,    // Solution is the mode-fixed QP solution
    kLcpFailed,  // LCP failed in the rollout, C3 falls back (failed solve)
    kQpFailed,   // QP failed (solution: rollout), C3 falls back (failed solve)
  };

  /*! Data from the C3 solve needed by the rollout and mode-fixed QP. */
  struct C3Data {
    const std::vector<Eigen::VectorXd>& u;          // C3 input solution
    const std::vector<Eigen::VectorXd>& x_desired;  // N + 1 targets
    const std::vector<Eigen::MatrixXd>& Q;          // N + 1 state costs
    const std::vector<Eigen::MatrixXd>& R;          // N input costs
    const std::vector<Eigen::VectorXd>& u_target;   // N input targets
    // Augmented Lagrangian weights and (δ − w) of the C3 final QP, in C3's
    // internally scaled units.
    const std::vector<Eigen::MatrixXd>& G;
    const std::vector<Eigen::VectorXd>& WD;
    double lambda_scaling;  // λ_unscaled = lambda_scaling * λ_scaled
    double gamma;           // cost discount factor
    double dt;
  };

  /*!
   * @param N, n_x, n_lambda, n_u Problem dimensions
   * @param n_z Size of C3's z vector: n_x + n_lambda + n_u, or
   *            n_x + 2 n_lambda + n_u for C3+ (z = [x, λ, u, η]).
   * @param augmented_cost_on_contacts_only If true (C3+), only the λ and η
   *            blocks of G are used in the augmented cost, matching
   *            C3Plus::AddAugmentedCost.
   * @param options C3 options (rollout_lambda_slack_costs and
   *            rollout_eta_slack_costs must be set)
   * @param lcs_factory Used to linearize the system about the rollout. Must
   *            outlive this object.
   */
  RolloutModeFixedQP(int N, int n_x, int n_lambda, int n_u, int n_z,
                     bool augmented_cost_on_contacts_only,
                     const C3Options& options,
                     multibody::LCSFactory& lcs_factory);

  void SetSolverOptions(const drake::solvers::SolverOptions& options) {
    prog_.SetSolverOptions(options);
  }

  // Mirrors of C3's user constraints, called by C3 whenever one is added, with
  // the same arguments and time indexing (C3::AddLinearConstraint,
  // C3Plus::AddStageLinearConstraint). Each mirror enforces the same
  // constraint as in C3: where C3's variables are in its internal (scaled)
  // units, i.e. λ and η, the columns of A are rescaled at every Solve with the
  // current C3Data::lambda_scaling (which changes with C3::UpdateLCS).
  // State constraints are elastic here (a heavily penalized violation; see
  // AddStateConstraint); all others are hard.
  void AddStateConstraint(const Eigen::MatrixXd& A, const Eigen::VectorXd& lb,
                          const Eigen::VectorXd& ub);
  void AddInputConstraint(const Eigen::MatrixXd& A, const Eigen::VectorXd& lb,
                          const Eigen::VectorXd& ub);
  /*! A constraint on C3's (scaled) λ_k, k = 0..N-1. */
  void AddForceConstraint(const Eigen::MatrixXd& A, const Eigen::VectorXd& lb,
                          const Eigen::VectorXd& ub);
  /*!
   * A constraint on [x_k, λ_k, u_k, η_k, x_{k+1}] (λ, η scaled as in C3),
   * k = 0..N-1. Only for C3+ (n_z = n_x + 2 n_lambda + n_u).
   */
  void AddStageConstraint(const Eigen::MatrixXd& A, const Eigen::VectorXd& lb,
                          const Eigen::VectorXd& ub);
  void RemoveConstraints();

  /*!
   * Runs the rollout from x0 and solves the mode-fixed QP.
   * @return kSuccess, kLcpFailed (rollout aborted, QP not solved, solution
   *         getters are stale) or kQpFailed (solution is the rollout).
   */
  Status Solve(const Eigen::VectorXd& x0, const C3Data& data);

  /*!
   * One rollout step: solves the LCP of the first time step of lcs at (x, u)
   * and steps the dynamics.
   * @return false if the LCP solver fails or the result is not finite.
   */
  static bool SimulateStep(const LCS& lcs, const Eigen::VectorXd& x,
                           const Eigen::VectorXd& u,
                           const LCSSimulateConfig& config,
                           Eigen::VectorXd* x_next, Eigen::VectorXd* lambda);

  // Rollout results: N + 1 states, N inputs and forces. If the LCP failed,
  // only the steps before the failure are updated.
  const std::vector<Eigen::VectorXd>& GetRolloutStateTrajectory() const {
    return rollout_x_;
  }
  const std::vector<Eigen::VectorXd>& GetRolloutInputTrajectory() const {
    return rollout_u_;
  }
  const std::vector<Eigen::VectorXd>& GetRolloutForceTrajectory() const {
    return rollout_lambda_;
  }
  /*! Time-varying LCS from linearizing about the rollout trajectory. */
  const LCS& GetRolloutLCS() const { return rollout_lcs_; }

  // Mode-fixed QP results. States are N + 1 knot points, the rest N.
  const std::vector<Eigen::VectorXd>& GetStateSolution() const {
    return x_sol_;
  }
  const std::vector<Eigen::VectorXd>& GetInputSolution() const {
    return u_sol_;
  }
  const std::vector<Eigen::VectorXd>& GetForceSolution() const {
    return lambda_sol_;
  }
  const std::vector<Eigen::VectorXd>& GetEtaSolution() const {
    return eta_sol_;
  }
  /*! Slack on the force side of the mode constraints (ε_λ). */
  const std::vector<Eigen::VectorXd>& GetLambdaSlackSolution() const {
    return lambda_slack_sol_;
  }
  /*! Slack on the η side of the mode constraints (ε_η). */
  const std::vector<Eigen::VectorXd>& GetEtaSlackSolution() const {
    return eta_slack_sol_;
  }

  /*! The largest state-constraint violation in the last QP solution. */
  double GetStateConstraintViolation() const { return state_violation_; }

  /*! Status of the last call to Solve. */
  Status GetStatus() const { return status_; }

  /*! Whether the last call to Solve produced a mode-fixed QP solution. */
  bool Succeeded() const { return status_ == Status::kSuccess; }

 private:
  void InitializeQP();
  void SetDefaultSolverOptions();
  /*! Returns false if the LCP solver fails at some step. */
  bool Rollout(const Eigen::VectorXd& x0, const C3Data& data);
  bool SolveQP(const Eigen::VectorXd& x0, const C3Data& data);
  Eigen::MatrixXd QuaternionCenteredQ(int i, const C3Data& data) const;
  void UseRolloutAsSolution();

  const int N_;
  const int n_x_;
  const int n_lambda_;
  const int n_u_;
  const int n_z_;
  const bool augmented_cost_on_contacts_only_;
  const double active_lambda_tolerance_;
  Eigen::VectorXd lambda_slack_costs_;
  Eigen::VectorXd eta_slack_costs_;
  const LCSSimulateConfig lcp_config_;

  multibody::LCSFactory& lcs_factory_;

  std::vector<int> quaternion_indices_;
  double quaternion_weight_;
  double quaternion_regularizer_fraction_;

  // Rollout
  std::vector<Eigen::VectorXd> rollout_x_;
  std::vector<Eigen::VectorXd> rollout_u_;
  std::vector<Eigen::VectorXd> rollout_lambda_;
  LCS rollout_lcs_;

  // Mode-fixed QP
  drake::solvers::MathematicalProgram prog_;
  drake::solvers::OsqpSolver osqp_;
  std::vector<drake::solvers::VectorXDecisionVariable> x_;
  std::vector<drake::solvers::VectorXDecisionVariable> u_;
  std::vector<drake::solvers::VectorXDecisionVariable> lambda_;
  std::vector<drake::solvers::VectorXDecisionVariable> eta_;
  std::vector<drake::solvers::VectorXDecisionVariable> lambda_slack_;
  std::vector<drake::solvers::VectorXDecisionVariable> eta_slack_;

  std::shared_ptr<drake::solvers::LinearEqualityConstraint>
      initial_state_constraint_;
  std::vector<std::shared_ptr<drake::solvers::LinearEqualityConstraint>>
      dynamics_constraints_;
  // η = E x + F λ + H u + c
  std::vector<std::shared_ptr<drake::solvers::LinearEqualityConstraint>>
      eta_constraints_;
  // Mode constraints on [λ, η, ε_λ, ε_η], only the bounds change between
  // solves
  Eigen::MatrixXd mode_constraint_A_;
  std::vector<std::shared_ptr<drake::solvers::LinearConstraint>>
      mode_constraints_;
  std::vector<drake::solvers::Binding<drake::solvers::LinearConstraint>>
      user_constraints_;
  // User constraints with columns on C3's scaled variables (λ, η): A as given
  // to C3, and per column whether it multiplies a scaled variable. Their
  // coefficients are set in SolveQP for the current lambda scaling.
  struct ScaledConstraint {
    drake::solvers::Binding<drake::solvers::LinearConstraint> binding;
    Eigen::MatrixXd A;
    Eigen::VectorXd lb;
    Eigen::VectorXd ub;
    Eigen::Array<bool, Eigen::Dynamic, 1> scaled_column;
  };
  std::vector<ScaledConstraint> scaled_constraints_;
  void AddScaledConstraint(
      const Eigen::MatrixXd& A, const Eigen::VectorXd& lb,
      const Eigen::VectorXd& ub,
      const Eigen::Array<bool, Eigen::Dynamic, 1>& scaled_column,
      const drake::solvers::VectorXDecisionVariable& vars);
  // Elastic state constraints: per knot 1..N, a reusable pool of violation
  // variables (s_lo, s_hi >= 0, penalized) and how many are in use.
  static constexpr double kStateViolationLinearCost = 1e7;
  static constexpr double kStateViolationQuadraticCost = 1e9;
  std::vector<std::vector<drake::symbolic::Variable>> state_slack_lo_;
  std::vector<std::vector<drake::symbolic::Variable>> state_slack_hi_;
  std::vector<int> state_slack_used_;
  std::vector<std::pair<drake::solvers::VectorXDecisionVariable,
                        drake::solvers::VectorXDecisionVariable>>
      state_slack_rows_;
  double state_violation_ = 0;

  std::vector<std::shared_ptr<drake::solvers::QuadraticCost>> target_costs_;
  std::vector<std::shared_ptr<drake::solvers::QuadraticCost>> input_costs_;
  std::vector<std::shared_ptr<drake::solvers::QuadraticCost>>
      augmented_costs_;

  // Solutions
  std::vector<Eigen::VectorXd> x_sol_;
  std::vector<Eigen::VectorXd> u_sol_;
  std::vector<Eigen::VectorXd> lambda_sol_;
  std::vector<Eigen::VectorXd> eta_sol_;
  std::vector<Eigen::VectorXd> lambda_slack_sol_;
  std::vector<Eigen::VectorXd> eta_slack_sol_;
  Status status_ = Status::kNotRun;
};

}  // namespace c3
