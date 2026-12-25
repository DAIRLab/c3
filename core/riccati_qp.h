#pragma once

#include <list>
#include <vector>

#include <Eigen/Dense>

#include "lcs.h"

namespace c3 {

/// Direct solver for the QP step of C3+ with a fixed initial state:
///
///   min  Σ_k (x_k - x*_k)'Q_k(x_k - x*_k) + (u_k - u*_k)'R_k(u_k - u*_k)
///        + (λ_k - λ̂_k)'diag(g_λ,k)(λ_k - λ̂_k)
///        + (η_k - η̂_k)'diag(g_η,k)(η_k - η̂_k)
///   s.t. x_{k+1} = A_k x_k + B_k u_k + D_k λ_k + d_k,  x_0 given,
///        η_k = E_k x_k + F_k λ_k + H_k u_k + c_k,
///        lo_j <= a_j' x_k <= hi_j  or  lo_j <= a_j' u_k <= hi_j.
///
/// η is substituted, a Riccati recursion solves the problem without the
/// inequalities, and an active-set method on their dual adds them.  The dual has
/// one variable per violated bound, so this is fast if few bounds are active.
/// The solution is exact up to rounding.  The factorization does not depend on
/// x*, u*, λ̂, η̂, d, c and x_0 and is kept, so more goals for the same weights cost
/// only substitutions.
class RiccatiQP {
 public:
  struct Constraint {
    int k;          // time step
    bool on_state;  // on x_k, otherwise on u_k
    Eigen::VectorXd a;
    double lo, hi;
  };

  /// @p lcs is copied.  Q has N + 1 entries, R has N.
  RiccatiQP(const LCS& lcs, const std::vector<Eigen::MatrixXd>& Q,
            const std::vector<Eigen::MatrixXd>& R,
            std::vector<Constraint> constraints);

  /// Returns false if no solution was found (weights not positive, or bounds
  /// that cannot be met); the outputs are then undefined.  x gets N + 1
  /// entries, the others N.
  bool Solve(const Eigen::VectorXd& x0,
             const std::vector<Eigen::VectorXd>& x_desired,
             const std::vector<Eigen::VectorXd>& u_desired,
             const std::vector<Eigen::VectorXd>& g_lambda,
             const std::vector<Eigen::VectorXd>& g_eta,
             const std::vector<Eigen::VectorXd>& lambda_hat,
             const std::vector<Eigen::VectorXd>& eta_hat,
             std::vector<Eigen::VectorXd>* x,
             std::vector<Eigen::VectorXd>* lambda,
             std::vector<Eigen::VectorXd>* u,
             std::vector<Eigen::VectorXd>* eta);

  int num_factorizations() const { return num_factorizations_; }
  /// Bounds that are active in the last solution.
  int num_active() const { return num_active_; }

 private:
  // States and v_k = [u_k; λ_k] of all steps.
  struct Primal {
    std::vector<Eigen::VectorXd> x, v;
  };
  struct Factor {
    std::vector<Eigen::VectorXd> g_lambda, g_eta;
    std::vector<Eigen::MatrixXd> P;  // cost to go, for x_1 ... x_N
    std::vector<Eigen::LLT<Eigen::MatrixXd>> M;
    std::vector<Eigen::MatrixXd> Y;  // M.L^-1 (∂v∂x block)
    std::vector<Primal> response;    // per constraint; empty until needed
  };

  const Factor* GetFactor(const std::vector<Eigen::VectorXd>& g_lambda,
                          const std::vector<Eigen::VectorXd>& g_eta);
  // Minimizes 1/2 w'Hw + g'w over the dynamics with offsets d (nullptr: 0).
  Primal Substitute(const Factor& f, const Eigen::VectorXd& x0,
                    const std::vector<Eigen::VectorXd>& gx,
                    const std::vector<Eigen::VectorXd>& gv,
                    const std::vector<Eigen::VectorXd>* d) const;
  double Value(const Constraint& c, const Primal& w) const;

  const LCS lcs_;
  const int N_, n_x_, n_u_, n_lambda_, n_v_;
  std::vector<Eigen::MatrixXd> Q_, R_;
  const std::vector<Constraint> constraints_;
  std::vector<Eigen::MatrixXd> Bv_;  // [B D]
  std::vector<Eigen::MatrixXd> J_;   // [E H F]
  std::vector<Eigen::VectorXd> g_eta_base_;
  std::vector<Eigen::MatrixXd> JGJ_base_;  // J' diag(g_eta_base) J
  std::list<Factor> factors_;
  int num_factorizations_ = 0;
  int num_active_ = 0;
};

}  // namespace c3
