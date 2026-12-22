#include "lcs.h"

#include <algorithm>
#include <cmath>

#include "core/lemke.h"

#include "drake/solvers/moby_lcp_solver.h"

using Eigen::MatrixXd;
using Eigen::VectorXd;
using std::vector;

namespace c3 {

LCS::LCS(const vector<MatrixXd>& A, const vector<MatrixXd>& B,
         const vector<MatrixXd>& D, const vector<VectorXd>& d,
         const vector<MatrixXd>& E, const vector<MatrixXd>& F,
         const vector<MatrixXd>& H, const vector<VectorXd>& c, double dt)
    : A_(A),
      B_(B),
      D_(D),
      d_(d),
      E_(E),
      F_(F),
      H_(H),
      c_(c),
      N_(A_.size()),
      dt_(dt),
      n_(A_[0].rows()),
      m_(D_[0].cols()),
      k_(B_[0].cols()) {
  // TODO (@Brian-Acosta) validate everything is the correct size
  //  probably should use an assert to avoid checking 8N matrices in non-debug
  //  builds.
}

LCS::LCS(const MatrixXd& A, const MatrixXd& B, const MatrixXd& D,
         const VectorXd& d, const MatrixXd& E, const MatrixXd& F,
         const MatrixXd& H, const VectorXd& c, const int& N, double dt)
    : LCS(vector<MatrixXd>(N, A), vector<MatrixXd>(N, B),
          vector<MatrixXd>(N, D), vector<VectorXd>(N, d),
          vector<MatrixXd>(N, E), vector<MatrixXd>(N, F),
          vector<MatrixXd>(N, H), vector<VectorXd>(N, c), dt) {}

bool LCS::HasSameDimensionsAs(const LCS& other) const {
  return (n_ == other.n_ and m_ == other.m_ and k_ == other.k_ and
          N_ == other.N_);
}

double LCS::ScaleComplementarityDynamics() {
  DRAKE_DEMAND(D_[0].norm() > 0);
  double Dn = D_[0].norm();
  double An = A_[0].norm();
  double scale = An / Dn;
  for (size_t i = 0; i < N_; ++i) {
    D_.at(i) *= scale;
    E_.at(i) /= scale;
    c_.at(i) /= scale;
    H_.at(i) /= scale;
  }
  return scale;
}

namespace {
// Solves 0 <= z _|_ Mz + q >= 0 given which entries of z are positive.
// Returns false if that guess does not solve the LCP.
bool SolveLcpInMode(const MatrixXd& M, const VectorXd& q,
                    const std::vector<int>& active, VectorXd* z) {
  constexpr double kTol = 1e-9;
  const int n = q.size();
  const int n_active = active.size();
  if (n_active > 0 && active.back() >= n) return false;
  z->setZero(n);
  if (n_active > 0) {
    const MatrixXd M_active = M(active, active);
    const VectorXd z_active = M_active.partialPivLu().solve(-q(active));
    if (!z_active.allFinite() || z_active.minCoeff() < -kTol) return false;
    for (int i = 0; i < n_active; i++) (*z)(active[i]) = z_active(i);
  }
  const VectorXd w = M * (*z) + q;
  if (w.minCoeff() < -kTol) return false;
  // Also catches a singular active block.
  for (int i : active) {
    if (std::abs(w(i)) > 1e-7) return false;
  }
  *z = z->cwiseMax(0);
  return true;
}
}  // namespace

const VectorXd LCS::Simulate(const VectorXd& x_init, const VectorXd& u,
                             const LCSSimulateConfig& config,
                             VectorXd* force_out, int step) const {
  DRAKE_DEMAND(0 <= step && step < N_);
  VectorXd x_final;
  VectorXd force;
  const VectorXd q = E_[step] * x_init + c_[step] + H_[step] * u;
  drake::solvers::MobyLcpSolver LcpSolver;
  bool solved = false, guessed = false;
  if (config.mode_guesses != nullptr) {
    auto& modes = *config.mode_guesses;
    for (size_t k = 0; k < modes.size(); k++) {
      if (!SolveLcpInMode(F_[step], q, modes[k], &force)) continue;
      std::rotate(modes.begin(), modes.begin() + k, modes.begin() + k + 1);
      solved = guessed = true;
      break;
    }
  }
  if (!solved && config.fast_lemke) {
    std::vector<int> active;
    solved = LemkeActiveSet(F_[step], q, &active) &&
             SolveLcpInMode(F_[step], q, active, &force);
  }
  if (solved) {
    // force is already set.
  } else if (config.regularized) {
    LcpSolver.SolveLcpLemkeRegularized(
        F_[step], q, &force, config.min_exp,
        config.step_exp, config.max_exp, config.piv_tol, config.zero_tol);
  } else {
    LcpSolver.SolveLcpLemke(F_[step], q, &force, config.piv_tol, config.zero_tol);
  }
  if (!guessed && config.mode_guesses != nullptr) {
    std::vector<int> active;
    for (int i = 0; i < force.size(); i++) {
      if (force(i) > 1e-12) active.push_back(i);
    }
    auto& modes = *config.mode_guesses;
    modes.insert(modes.begin(), std::move(active));
    if (static_cast<int>(modes.size()) > config.max_mode_guesses) {
      modes.pop_back();
    }
  }
  x_final = A_[step] * x_init + B_[step] * u + D_[step] * force + d_[step];
  if (force_out != nullptr) {
    *force_out = force;
  }
  return x_final;
}

LCS LCS::CreatePlaceholderLCS(int n_x, int n_u, int n_lambda, int N,
                              double dt) {
  MatrixXd A = MatrixXd::Ones(n_x, n_x);
  MatrixXd B = MatrixXd::Zero(n_x, n_u);
  VectorXd d = VectorXd::Zero(n_x);
  MatrixXd D = MatrixXd::Ones(n_x, n_lambda);
  MatrixXd E = MatrixXd::Zero(n_lambda, n_x);
  MatrixXd F = MatrixXd::Zero(n_lambda, n_lambda);
  MatrixXd H = MatrixXd::Zero(n_lambda, n_u);
  VectorXd c = VectorXd::Zero(n_lambda);
  LCS placeholder(A, B, D, d, E, F, H, c, N, dt);
  return placeholder;
}

std::ostream& operator<<(std::ostream& os, const LCS& m) {
  os << "LCS with dimensions: " << m.n_ << " states, " << m.m_ << " forces, "
     << m.k_ << " inputs, timestep of " << m.dt_ << "  and horizon of " << m.N_
     << ".";
  os << "\nA: " << m.A_[0] << "\nB: " << m.B_[0] << "\nD: " << m.D_[0]
     << "\nd: " << m.d_[0] << "\nE: " << m.E_[0] << "\nF: " << m.F_[0]
     << "\nH: " << m.H_[0] << "\nc: " << m.c_[0];
  return os;
};

}  // namespace c3
