#pragma once

#include <vector>

#include <Eigen/Dense>

#include "drake/common/drake_assert.h"

namespace c3 {
struct LCSSimulateConfig {
  // default values found from
  // https://drake.mit.edu/doxygen_cxx/classdrake_1_1solvers_1_1_moby_lcp_solver.html
  bool regularized = false;
  double piv_tol = -1;
  double zero_tol = -1;
  // Only used for regularized solves
  int min_exp = -20;
  int step_exp = 1;
  int max_exp = 1;
  // Optional: recent contact modes (which entries of lambda are positive),
  // most recent first, owned by the caller and updated by every solve.
  // Simulate first tries each one with a linear solve and accepts it only if
  // the result satisfies the LCP; Lemke runs if none does.  Where the LCP has
  // several solutions this can pick a different one than Lemke.  Not thread
  // safe: use one list per thread.
  std::vector<std::vector<int>>* mode_guesses = nullptr;
  int max_mode_guesses = 4;
  // Optional: before Drake's Lemke solver, try LemkeActiveSet (lemke.h), which
  // is much faster on large problems.  Its result is used only if it satisfies
  // the LCP.
  bool fast_lemke = false;

  LCSSimulateConfig() = default;
};

class LCS {
 public:
  LCS() = default;
  /*!
   * Constructor for the time-varying LCS
   *        xₖ₊₁ = Aₖxₖ + Bₖuₖ + Dₖλₖ + dₖ
   *  s.t.  0 ≤ λₖ ⊥ Eₖxₖ +Fₖλₖ + Hₖuₖ + cₖ ≥ 0
   *
   *  N.B. : the dynamics matrices are already assumed to be in discrete form.
   *  dt is only used internally to C3 to properly shift the previous solution
   *  for warm-starting the optimization
   */
  LCS(const std::vector<Eigen::MatrixXd>& A,
      const std::vector<Eigen::MatrixXd>& B,
      const std::vector<Eigen::MatrixXd>& D,
      const std::vector<Eigen::VectorXd>& d,
      const std::vector<Eigen::MatrixXd>& E,
      const std::vector<Eigen::MatrixXd>& F,
      const std::vector<Eigen::MatrixXd>& H,
      const std::vector<Eigen::VectorXd>& c, double dt);

  /*!
   * Constructor for a time-invariant LCS. The same as above, but
   * the dynamics matrices are the same for each time step.
   */
  LCS(const Eigen::MatrixXd& A, const Eigen::MatrixXd& B,
      const Eigen::MatrixXd& D, const Eigen::VectorXd& d,
      const Eigen::MatrixXd& E, const Eigen::MatrixXd& F,
      const Eigen::MatrixXd& H, const Eigen::VectorXd& c, const int& N,
      double dt);

  /*! Default Copy and Assignment */
  LCS(const LCS& other) = default;
  LCS& operator=(const LCS&) = default;
  LCS(LCS&&) = default;
  LCS& operator=(LCS&&) = default;

  /*! Simulate the system for one step
   * @param x_init Initial x value
   * @param u Input value
   * @param config Configuration for the LCP solve
   * @param force_out If non-null, filled with the solved complementarity
   * force (lambda) for this step. Useful for diagnostics/debugging.
   * @param step Which step's matrices to use, for a time-varying LCS.
   *
   * @return The state at the next timestep
   */
  const Eigen::VectorXd Simulate(
      const Eigen::VectorXd& x_init, const Eigen::VectorXd& u,
      const LCSSimulateConfig& config = LCSSimulateConfig(),
      Eigen::VectorXd* force_out = nullptr,
      int step = 0) const;

  /*!
   * Accessors dynamics terms
   */
  [[nodiscard]] const std::vector<Eigen::MatrixXd>& A() const { return A_; }
  [[nodiscard]] const std::vector<Eigen::MatrixXd>& B() const { return B_; }
  [[nodiscard]] const std::vector<Eigen::MatrixXd>& D() const { return D_; }
  [[nodiscard]] const std::vector<Eigen::VectorXd>& d() const { return d_; }
  [[nodiscard]] const std::vector<Eigen::MatrixXd>& E() const { return E_; }
  [[nodiscard]] const std::vector<Eigen::MatrixXd>& F() const { return F_; }
  [[nodiscard]] const std::vector<Eigen::MatrixXd>& H() const { return H_; }
  [[nodiscard]] const std::vector<Eigen::VectorXd>& c() const { return c_; }

  /*!
   * Accessors for system dimensions
   */
  [[nodiscard]] double dt() const { return dt_; }
  [[nodiscard]] int N() const { return N_; }
  [[nodiscard]] int num_states() const { return n_; }
  [[nodiscard]] int num_inputs() const { return k_; }
  [[nodiscard]] int num_lambdas() const { return m_; }

  void set_A(const std::vector<Eigen::MatrixXd>& A) {
    DRAKE_DEMAND(A.size() == N_);
    A_ = A;
  }
  void set_B(const std::vector<Eigen::MatrixXd>& B) {
    DRAKE_DEMAND(B.size() == N_);
    B_ = B;
  }
  void set_D(const std::vector<Eigen::MatrixXd>& D) {
    DRAKE_DEMAND(D.size() == N_);
    D_ = D;
  }
  void set_d(const std::vector<Eigen::VectorXd>& d) {
    DRAKE_DEMAND(d.size() == N_);
    d_ = d;
  }
  void set_E(const std::vector<Eigen::MatrixXd>& E) {
    DRAKE_DEMAND(E.size() == N_);
    E_ = E;
  }
  void set_F(const std::vector<Eigen::MatrixXd>& F) {
    DRAKE_DEMAND(F.size() == N_);
    F_ = F;
  }
  void set_H(const std::vector<Eigen::MatrixXd>& H) {
    DRAKE_DEMAND(H.size() == N_);
    H_ = H;
  }
  void set_c(const std::vector<Eigen::VectorXd>& c) {
    DRAKE_DEMAND(c.size() == N_);
    c_ = c;
  }

  /*!
   * Scales the complementarity dynamics by a factor, ensuring that
   * \lambda_{unscaled} = scale_factor * \lambda_{scaled}
   * preserves the equivalent system behavior. This can be used to adjust
   * the numerical properties of the system for better optimization performance.
   */
  double ScaleComplementarityDynamics();

  /*!
   * Returns true if this LCS has the same horizon and state, input, and
   * lambda dimensions as other. Otherwise returns false.
   */
  bool HasSameDimensionsAs(const LCS& other) const;

  /**
   * @brief Create a temporary placeholder LCS object with all matrix values to
   * be set to some default values
   *
   * @param n_x number of states
   * @param n_u number of action inputs
   * @param n_lambda number of force inputs
   * @return A generated LCS place holder
   */
  static LCS CreatePlaceholderLCS(int n_x, int n_u, int n_lambda, int N,
                                  double dt);

  friend std::ostream& operator<<(std::ostream& os, const LCS& m);

 private:
  std::vector<Eigen::MatrixXd> A_;
  std::vector<Eigen::MatrixXd> B_;
  std::vector<Eigen::MatrixXd> D_;
  std::vector<Eigen::VectorXd> d_;
  std::vector<Eigen::MatrixXd> E_;
  std::vector<Eigen::MatrixXd> F_;
  std::vector<Eigen::MatrixXd> H_;
  std::vector<Eigen::VectorXd> c_;

  size_t N_;
  double dt_;

  int n_;
  int m_;
  int k_;
};

}  // namespace c3
