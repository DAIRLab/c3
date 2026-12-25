// RiccatiQP against OSQP on random QPs with the structure of C3+'s QP step.
#include <random>

#include <gtest/gtest.h>

#include "c3_plus.h"
#include "riccati_qp.h"

#include "drake/solvers/mathematical_program.h"
#include "drake/solvers/osqp_solver.h"

using c3::C3Plus;
using c3::LCS;
using c3::RiccatiQP;
using Eigen::MatrixXd;
using Eigen::VectorXd;
using std::vector;

namespace {

constexpr int N = 4, kNx = 6, kNl = 8, kNu = 2;

struct Rng {
  std::mt19937 engine;
  std::normal_distribution<double> normal;
  MatrixXd Mat(int r, int c, double s = 1) {
    MatrixXd M(r, c);
    for (int i = 0; i < r * c; i++) M(i) = s * normal(engine);
    return M;
  }
  VectorXd Vec(int n, double s = 1) { return Mat(n, 1, s); }
};

LCS RandomLCS(Rng* rng) {
  vector<MatrixXd> A, B, D, E, F, H;
  vector<VectorXd> d, c;
  for (int k = 0; k < N; k++) {
    A.push_back(MatrixXd::Identity(kNx, kNx) + rng->Mat(kNx, kNx, 0.1));
    B.push_back(rng->Mat(kNx, kNu));
    D.push_back(rng->Mat(kNx, kNl, 0.3));
    d.push_back(rng->Vec(kNx, 0.1));
    E.push_back(rng->Mat(kNl, kNx));
    F.push_back(rng->Mat(kNl, kNl));
    H.push_back(rng->Mat(kNl, kNu));
    c.push_back(rng->Vec(kNl));
  }
  return LCS(A, B, D, d, E, F, H, c, 0.1);
}

TEST(RiccatiQPTest, MatchesOsqp) {
  int with_active_bounds = 0;
  for (int seed = 0; seed < 40; seed++) {
    Rng rng;
    rng.engine.seed(seed);
    const LCS lcs = RandomLCS(&rng);
    vector<MatrixXd> Q, R;
    for (int k = 0; k <= N; k++) {
      VectorXd q = rng.Vec(kNx).cwiseAbs();
      q(1) = 0;  // semidefinite, as in the controller
      Q.push_back(q.asDiagonal());
      if (k < N) R.push_back(MatrixXd::Identity(kNu, kNu) * 0.1);
    }
    vector<VectorXd> g_l, g_e, l_hat, e_hat, x_des, u_des;
    for (int k = 0; k < N; k++) {
      g_l.push_back(rng.Vec(kNl).cwiseAbs() + VectorXd::Constant(kNl, 0.01));
      g_e.push_back(rng.Vec(kNl).cwiseAbs() + VectorXd::Constant(kNl, 0.01));
      l_hat.push_back(rng.Vec(kNl));
      e_hat.push_back(rng.Vec(kNl));
      u_des.push_back(rng.Vec(kNu));
    }
    for (int k = 0; k <= N; k++) x_des.push_back(rng.Vec(kNx));
    vector<RiccatiQP::Constraint> constraints;
    for (int k = 0; k < N; k++) {
      for (int i = 0; i < kNu; i++) {
        constraints.push_back({k, false, VectorXd::Unit(kNu, i), -0.2, 0.3});
      }
      if (k > 0) constraints.push_back({k, true, rng.Vec(kNx), -0.4, 0.4});
    }
    RiccatiQP solver(lcs, Q, R, constraints);
    const VectorXd x0 = rng.Vec(kNx, 0.3);

    // Three sets of weights: new, the same (cached), one factor and one row.
    for (int variant = 0; variant < 3; variant++) {
      if (variant == 1) x_des[2] = rng.Vec(kNx);
      if (variant == 2) {
        for (int k = 0; k < N; k++) {
          g_l[k] *= 4.2;
          g_e[k] *= 4.2;
          (k % 2 ? g_l : g_e)[k](0) *= 100;
        }
      }
      vector<VectorXd> x, l, u, e;
      ASSERT_TRUE(solver.Solve(x0, x_des, u_des, g_l, g_e, l_hat, e_hat, &x, &l,
                               &u, &e));
      EXPECT_EQ(solver.num_factorizations(), variant == 2 ? 2 : 1);
      with_active_bounds += solver.num_active() > 0;

      drake::solvers::MathematicalProgram prog;
      vector<drake::solvers::VectorXDecisionVariable> xv, lv, uv, ev;
      for (int k = 0; k <= N; k++) {
        xv.push_back(prog.NewContinuousVariables(kNx));
        if (k == N) break;
        lv.push_back(prog.NewContinuousVariables(kNl));
        uv.push_back(prog.NewContinuousVariables(kNu));
        ev.push_back(prog.NewContinuousVariables(kNl));
      }
      prog.AddLinearEqualityConstraint(xv[0] == x0);
      for (int k = 0; k <= N; k++) {
        prog.AddQuadraticErrorCost(Q[k], x_des[k], xv[k]);
        if (k == N) break;
        prog.AddQuadraticErrorCost(R[k], u_des[k], uv[k]);
        prog.AddQuadraticErrorCost(MatrixXd(g_l[k].asDiagonal()), l_hat[k],
                                   lv[k]);
        prog.AddQuadraticErrorCost(MatrixXd(g_e[k].asDiagonal()), e_hat[k],
                                   ev[k]);
        prog.AddLinearEqualityConstraint(
            xv[k + 1] == lcs.A()[k] * xv[k] + lcs.B()[k] * uv[k] +
                             lcs.D()[k] * lv[k] + lcs.d()[k]);
        prog.AddLinearEqualityConstraint(
            ev[k] == lcs.E()[k] * xv[k] + lcs.F()[k] * lv[k] +
                         lcs.H()[k] * uv[k] + lcs.c()[k]);
      }
      for (const auto& c : constraints) {
        const auto& v = c.on_state ? xv[c.k] : uv[c.k];
        prog.AddLinearConstraint(c.a.transpose(),
                                 Eigen::VectorXd::Constant(1, c.lo),
                                 Eigen::VectorXd::Constant(1, c.hi), v);
      }
      drake::solvers::SolverOptions options;
      const auto id = drake::solvers::OsqpSolver::id();
      options.SetOption(id, "eps_abs", 1e-9);
      options.SetOption(id, "eps_rel", 1e-9);
      options.SetOption(id, "max_iter", 200000);
      const auto result =
          drake::solvers::OsqpSolver().Solve(prog, std::nullopt, options);
      ASSERT_TRUE(result.is_success());
      for (int k = 0; k < N; k++) {
        EXPECT_LT((result.GetSolution(xv[k + 1]) - x[k + 1]).norm(), 1e-5);
        EXPECT_LT((result.GetSolution(lv[k]) - l[k]).norm(), 1e-5);
        EXPECT_LT((result.GetSolution(uv[k]) - u[k]).norm(), 1e-5);
        EXPECT_LT((result.GetSolution(ev[k]) - e[k]).norm(), 1e-5);
      }
    }
  }
  EXPECT_GT(with_active_bounds, 60);  // of 120
}

// Bounds that contradict each other are reported, not looped on.
TEST(RiccatiQPTest, InfeasibleBounds) {
  Rng rng;
  const LCS lcs = RandomLCS(&rng);
  const VectorXd a = VectorXd::Unit(kNu, 0);
  RiccatiQP solver(lcs, vector<MatrixXd>(N + 1, MatrixXd::Identity(kNx, kNx)),
                   vector<MatrixXd>(N, MatrixXd::Identity(kNu, kNu)),
                   {{0, false, a, 1, 2}, {0, false, a, -2, -1}});
  const vector<VectorXd> ones(N, VectorXd::Ones(kNl)), zeros(N, 0 * ones[0]);
  vector<VectorXd> x, l, u, e;
  EXPECT_FALSE(solver.Solve(VectorXd::Zero(kNx),
                            vector<VectorXd>(N + 1, VectorXd::Zero(kNx)),
                            vector<VectorXd>(N, VectorXd::Zero(kNu)), ones,
                            ones, zeros, zeros, &x, &l, &u, &e));
}

// The whole C3+ solve, with both solvers, after changes of the problem.
TEST(RiccatiQPTest, C3PlusSolve) {
  Rng rng;
  const LCS lcs = RandomLCS(&rng), lcs2 = RandomLCS(&rng);
  c3::C3Options options;
  options.warm_start = false;
  options.end_on_qp_step = true;
  options.scale_lcs = true;
  options.num_threads = 1;
  options.delta_option = 1;
  options.admm_iter = 4;
  options.rho_scale = 2;
  options.final_augmented_cost_contact_scaling = 100;
  options.final_augmented_cost_contact_indices = vector<int>{0, 1};
  const int n_z = kNx + 2 * kNl + kNu;
  const c3::C3::CostMatrices costs(
      vector<MatrixXd>(N + 1, MatrixXd::Identity(kNx, kNx)),
      vector<MatrixXd>(N, 0.1 * MatrixXd::Identity(kNu, kNu)),
      vector<MatrixXd>(N, 0.1 * MatrixXd::Identity(n_z, n_z)),
      vector<MatrixXd>(N, MatrixXd::Identity(n_z, n_z)));
  const vector<VectorXd> x_des(N + 1, VectorXd::Ones(kNx));
  C3Plus osqp(lcs, costs, x_des, options), direct(lcs, costs, x_des, options);
  direct.set_use_riccati_qp(true);
  drake::solvers::SolverOptions tight;
  const auto id = drake::solvers::OsqpSolver::id();
  tight.SetOption(id, "eps_abs", 1e-10);
  tight.SetOption(id, "eps_rel", 1e-10);
  tight.SetOption(id, "max_iter", 200000);
  const VectorXd x0 = rng.Vec(kNx);
  int step = 0;
  const auto compare = [&]() {
    for (C3Plus* c : {&osqp, &direct}) c->Solve(x0);
    EXPECT_EQ(direct.num_direct_qps(), ++step * (options.admm_iter + 1));
    EXPECT_EQ(direct.num_osqp_fallbacks(), 0);
    for (int k = 0; k < N; k++) {
      EXPECT_LT((osqp.GetFullSolution()[k] - direct.GetFullSolution()[k])
                    .lpNorm<Eigen::Infinity>(), 1e-5);
      EXPECT_LT((osqp.GetInputSolution()[k] - direct.GetInputSolution()[k])
                    .lpNorm<Eigen::Infinity>(), 1e-5);
    }
  };
  for (C3Plus* c : {&osqp, &direct}) {
    c->SetSolverOptions(tight);
    c->AddLinearConstraint(Eigen::RowVectorXd::Unit(kNu, 0), -0.1, 0.1,
                           c3::ConstraintVariable::INPUT);
  }
  compare();
  for (C3Plus* c : {&osqp, &direct}) {
    c->UpdateTarget(vector<VectorXd>(N + 1, -2 * VectorXd::Ones(kNx)));
  }
  compare();
  for (c3::C3* c : {static_cast<c3::C3*>(&osqp), static_cast<c3::C3*>(&direct)}) {
    c->UpdateLCS(lcs2);
    c->AddLinearConstraint(Eigen::RowVectorXd::Unit(kNx, 2), -0.2, 0.2,
                           c3::ConstraintVariable::STATE);
  }
  compare();
}

}  // namespace
