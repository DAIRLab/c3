#include "riccati_qp.h"

#include <cmath>
#include <utility>

namespace c3 {

using Eigen::MatrixXd;
using Eigen::VectorXd;
using std::vector;

namespace {

constexpr int kMaxFactors = 32;

// Lawson-Hanson active-set method for min 1/2 y'Sy - r'y with y >= 0.
bool SolveNonnegative(const MatrixXd& S, const VectorXd& r, VectorXd* y) {
  const int n = r.size();
  *y = VectorXd::Zero(n);
  vector<char> passive(n, 0);
  const double tol = 1e-12 * (1 + r.cwiseAbs().maxCoeff());
  for (int outer = 0; outer < 10 * n + 10; outer++) {
    const VectorXd grad = r - S * (*y);
    int add = -1;
    double best = tol;
    for (int i = 0; i < n; i++) {
      if (!passive[i] && grad(i) > best) best = grad(add = i);
    }
    if (add < 0) return true;
    passive[add] = 1;
    while (true) {
      vector<int> idx;
      for (int i = 0; i < n; i++) {
        if (passive[i]) idx.push_back(i);
      }
      if (idx.empty()) break;
      const MatrixXd S_p = S(idx, idx);
      const Eigen::LLT<MatrixXd> llt(S_p);
      if (llt.info() != Eigen::Success) return false;
      const VectorXd z = llt.solve(VectorXd(r(idx)));
      if (!z.allFinite()) return false;
      if (z.minCoeff() > 0) {
        y->setZero();
        for (size_t i = 0; i < idx.size(); i++) (*y)(idx[i]) = z(i);
        break;
      }
      double step = 1;
      int leave = -1;
      for (size_t i = 0; i < idx.size(); i++) {
        if (z(i) > 0) continue;
        const double y_i = (*y)(idx[i]);
        const double s = y_i / (y_i - z(i));
        if (leave < 0 || s < step) {
          step = s;
          leave = idx[i];
        }
      }
      if (!(step >= 0)) step = 0;  // 0 / 0: y_i = z_i = 0
      for (size_t i = 0; i < idx.size(); i++) {
        (*y)(idx[i]) += step * (z(i) - (*y)(idx[i]));
      }
      (*y)(leave) = 0;
      passive[leave] = 0;
    }
  }
  return false;
}

}  // namespace

RiccatiQP::RiccatiQP(const LCS& lcs, const vector<MatrixXd>& Q,
                     const vector<MatrixXd>& R, vector<Constraint> constraints)
    : lcs_(lcs),
      N_(lcs.N()),
      n_x_(lcs.num_states()),
      n_u_(lcs.num_inputs()),
      n_lambda_(lcs.num_lambdas()),
      n_v_(n_u_ + n_lambda_),
      Q_(Q),
      R_(R),
      constraints_(std::move(constraints)) {
  for (int k = 0; k < N_; k++) {
    Bv_.emplace_back(n_x_, n_v_);
    Bv_[k] << lcs_.B()[k], lcs_.D()[k];
    J_.emplace_back(n_lambda_, n_x_ + n_v_);
    J_[k] << lcs_.E()[k], lcs_.H()[k], lcs_.F()[k];
  }
}

const RiccatiQP::Factor* RiccatiQP::GetFactor(const vector<VectorXd>& g_lambda,
                                              const vector<VectorXd>& g_eta) {
  for (const Factor& f : factors_) {
    if (f.g_lambda == g_lambda && f.g_eta == g_eta) return &f;
  }
  // J' diag(g_eta) J is the expensive part.  Weights that differ from the first
  // ones by one factor and in a few rows need only an update of that product.
  if (JGJ_base_.empty()) {
    g_eta_base_ = g_eta;
    for (int k = 0; k < N_; k++) {
      if (k > 0 && J_[k] == J_[k - 1] && g_eta[k] == g_eta[k - 1]) {
        JGJ_base_.push_back(JGJ_base_.back());
        continue;
      }
      const MatrixXd GJ = g_eta[k].cwiseSqrt().asDiagonal() * J_[k];
      MatrixXd JGJ = MatrixXd::Zero(J_[k].cols(), J_[k].cols());
      JGJ.selfadjointView<Eigen::Lower>().rankUpdate(GJ.transpose());
      JGJ_base_.push_back(JGJ.selfadjointView<Eigen::Lower>());
    }
  }

  Factor f;
  f.g_lambda = g_lambda;
  f.g_eta = g_eta;
  f.P.resize(N_ + 1);
  f.M.resize(N_);
  f.Y.resize(N_);
  f.response.resize(constraints_.size());
  f.P[N_] = Q_[N_];
  for (int k = N_ - 1; k >= 0; k--) {
    if (g_lambda[k].minCoeff() < 0 || g_eta[k].minCoeff() < 0) return nullptr;
    const VectorXd ratio = g_eta[k].cwiseQuotient(g_eta_base_[k]);
    MatrixXd W;
    double scale = ratio.allFinite() ? ratio(n_lambda_ - 1) : 0;
    vector<int> rows;
    for (int i = 0; i < n_lambda_; i++) {
      if (!(std::abs(ratio(i) - scale) <= 1e-12 * scale)) rows.push_back(i);
    }
    if (scale > 0 && static_cast<int>(rows.size()) <= n_lambda_ / 4) {
      W = scale * JGJ_base_[k];
      if (!rows.empty()) {
        const MatrixXd J_r = J_[k](rows, Eigen::placeholders::all);
        const VectorXd dg =
            VectorXd(g_eta[k](rows)) - scale * VectorXd(g_eta_base_[k](rows));
        W.noalias() += J_r.transpose() * (dg.asDiagonal() * J_r);
      }
    } else {
      W.noalias() = J_[k].transpose() * (g_eta[k].asDiagonal() * J_[k]);
    }
    const MatrixXd PB = f.P[k + 1] * Bv_[k];
    MatrixXd M = W.bottomRightCorner(n_v_, n_v_);
    M.noalias() += Bv_[k].transpose() * PB;
    M.topLeftCorner(n_u_, n_u_) += R_[k];
    M.diagonal().tail(n_lambda_) += g_lambda[k];
    f.M[k].compute(M);
    if (f.M[k].info() != Eigen::Success) return nullptr;
    MatrixXd S = W.bottomLeftCorner(n_v_, n_x_);
    S.noalias() += PB.transpose() * lcs_.A()[k];
    f.M[k].matrixL().solveInPlace(S);
    f.Y[k] = std::move(S);
    if (k > 0) {
      MatrixXd P = W.topLeftCorner(n_x_, n_x_) + Q_[k];
      const MatrixXd PA = f.P[k + 1] * lcs_.A()[k];
      P.noalias() += lcs_.A()[k].transpose() * PA;
      P.noalias() -= f.Y[k].transpose() * f.Y[k];
      f.P[k] = 0.5 * (P + P.transpose());
    }
  }
  num_factorizations_++;
  if (static_cast<int>(factors_.size()) >= kMaxFactors) factors_.pop_front();
  factors_.push_back(std::move(f));
  return &factors_.back();
}

RiccatiQP::Primal RiccatiQP::Substitute(const Factor& f, const VectorXd& x0,
                                        const vector<VectorXd>& gx,
                                        const vector<VectorXd>& gv,
                                        const vector<VectorXd>* d) const {
  vector<VectorXd> y(N_);
  VectorXd p = gx[N_];
  for (int k = N_ - 1; k >= 0; k--) {
    if (d != nullptr) p.noalias() += f.P[k + 1] * (*d)[k];
    y[k] = gv[k];
    y[k].noalias() += Bv_[k].transpose() * p;
    f.M[k].matrixL().solveInPlace(y[k]);
    if (k > 0) {
      VectorXd p_k = gx[k];
      p_k.noalias() += lcs_.A()[k].transpose() * p;
      p_k.noalias() -= f.Y[k].transpose() * y[k];
      p = std::move(p_k);
    }
  }
  Primal w;
  w.x.push_back(x0);
  for (int k = 0; k < N_; k++) {
    VectorXd v = -y[k];
    v.noalias() -= f.Y[k] * w.x[k];
    f.M[k].matrixU().solveInPlace(v);
    VectorXd next = d != nullptr ? (*d)[k] : VectorXd::Zero(n_x_);
    next.noalias() += lcs_.A()[k] * w.x[k];
    next.noalias() += Bv_[k] * v;
    w.v.push_back(std::move(v));
    w.x.push_back(std::move(next));
  }
  return w;
}

double RiccatiQP::Value(const Constraint& c, const Primal& w) const {
  return c.on_state ? c.a.dot(w.x[c.k]) : c.a.dot(w.v[c.k].head(n_u_));
}

bool RiccatiQP::Solve(const VectorXd& x0, const vector<VectorXd>& x_desired,
                      const vector<VectorXd>& u_desired,
                      const vector<VectorXd>& g_lambda,
                      const vector<VectorXd>& g_eta,
                      const vector<VectorXd>& lambda_hat,
                      const vector<VectorXd>& eta_hat, vector<VectorXd>* x,
                      vector<VectorXd>* lambda, vector<VectorXd>* u,
                      vector<VectorXd>* eta) {
  Factor* f = const_cast<Factor*>(GetFactor(g_lambda, g_eta));
  if (f == nullptr) return false;

  vector<VectorXd> gx(N_ + 1), gv(N_);
  for (int k = 0; k <= N_; k++) gx[k] = -Q_[k] * x_desired[k];
  for (int k = 0; k < N_; k++) {
    const VectorXd g_c =
        g_eta[k].cwiseProduct(lcs_.c()[k] - eta_hat[k]);
    gx[k].noalias() += lcs_.E()[k].transpose() * g_c;
    gv[k].resize(n_v_);
    gv[k].head(n_u_).noalias() = lcs_.H()[k].transpose() * g_c;
    gv[k].head(n_u_).noalias() -= R_[k] * u_desired[k];
    gv[k].tail(n_lambda_).noalias() = lcs_.F()[k].transpose() * g_c;
    gv[k].tail(n_lambda_) -= g_lambda[k].cwiseProduct(lambda_hat[k]);
  }
  const Primal free = Substitute(*f, x0, gx, gv, &lcs_.d());
  Primal w = free;

  // Bounds violated so far: index and side (1: upper, -1: lower).
  vector<std::pair<int, int>> set;
  num_active_ = 0;
  const int n_c = constraints_.size();
  for (int round = 0;; round++) {
    bool added = false;
    for (int j = 0; j < n_c; j++) {
      const Constraint& c = constraints_[j];
      const double value = Value(c, w);
      if (!std::isfinite(value)) return false;
      const int side = value > c.hi ? 1 : -1;
      const double bound = side > 0 ? c.hi : c.lo;
      if (side * (value - bound) <= 1e-8 * (1 + std::abs(bound))) continue;
      const std::pair<int, int> entry(j, side);
      bool known = false;
      for (const auto& s : set) known = known || s == entry;
      if (known) return false;  // cannot be met
      set.push_back(entry);
      added = true;
    }
    if (!added) break;
    if (round > 2 * n_c) return false;
    const int n = set.size();
    for (const auto& [j, side] : set) {
      if (!f->response[j].x.empty()) continue;
      const Constraint& c = constraints_[j];
      vector<VectorXd> gx_j(N_ + 1, VectorXd::Zero(n_x_));
      vector<VectorXd> gv_j(N_, VectorXd::Zero(n_v_));
      if (c.on_state) {
        gx_j[c.k] = c.a;
      } else {
        gv_j[c.k].head(n_u_) = c.a;
      }
      f->response[j] =
          Substitute(*f, VectorXd::Zero(n_x_), gx_j, gv_j, nullptr);
    }
    MatrixXd S(n, n);
    VectorXd r(n);
    for (int i = 0; i < n; i++) {
      const auto& [j_i, side_i] = set[i];
      const Constraint& c = constraints_[j_i];
      r(i) = side_i * (Value(c, free) - (side_i > 0 ? c.hi : c.lo));
      for (int l = 0; l < n; l++) {
        S(i, l) =
            -side_i * set[l].second * Value(c, f->response[set[l].first]);
      }
    }
    S = 0.5 * (S + S.transpose()).eval();
    VectorXd multipliers;
    if (!SolveNonnegative(S, r, &multipliers)) return false;
    w = free;
    num_active_ = 0;
    for (int i = 0; i < n; i++) {
      if (multipliers(i) == 0) continue;
      num_active_++;
      const double mu = set[i].second * multipliers(i);
      const Primal& response = f->response[set[i].first];
      for (int k = 0; k < N_; k++) {
        w.x[k + 1] += mu * response.x[k + 1];
        w.v[k] += mu * response.v[k];
      }
    }
  }

  *x = w.x;
  lambda->resize(N_);
  u->resize(N_);
  eta->resize(N_);
  for (int k = 0; k < N_; k++) {
    (*u)[k] = w.v[k].head(n_u_);
    (*lambda)[k] = w.v[k].tail(n_lambda_);
    (*eta)[k] = lcs_.E()[k] * w.x[k] + lcs_.H()[k] * (*u)[k] +
                lcs_.F()[k] * (*lambda)[k] + lcs_.c()[k];
    if (!(*eta)[k].allFinite()) return false;
  }
  return true;
}

}  // namespace c3
