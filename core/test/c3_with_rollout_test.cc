#include <memory>
#include <vector>

#include <gtest/gtest.h>

#include "core/c3_plus.h"
#include "core/c3_qp.h"
#include "core/c3_with_rollout.h"
#include "core/lcs.h"
#include "core/test/c3_cartpole_problem.hpp"
#include "multibody/lcs_factory.h"

#include "drake/multibody/parsing/parser.h"
#include "drake/multibody/plant/multibody_plant.h"
#include "drake/systems/framework/diagram_builder.h"

using c3::C3Plus;
using c3::C3QP;
using c3::LCS;
using c3::LCSFactoryOptions;
using c3::RolloutModeFixedQP;
using c3::multibody::LCSFactory;
using drake::AutoDiffXd;
using drake::SortedPair;
using drake::geometry::GeometryId;
using drake::multibody::MultibodyPlant;
using drake::systems::Context;
using Eigen::VectorXd;

namespace {

// Cartpole with soft walls, using the same LCS dimensions as
// C3CartpoleProblem (4 states, 2 contacts, 1 input, N = 5, dt = 0.01), with
// the dynamics linearized from the plant through an LCSFactory.
template <typename T>
class C3WithRolloutTest : public testing::Test, public C3CartpoleProblem {
 protected:
  void SetUp() override {
    if (std::is_same<T, C3Plus>::value) UseC3Plus();

    drake::systems::DiagramBuilder<double> builder;
    auto [plant, scene_graph] =
        drake::multibody::AddMultibodyPlantSceneGraph(&builder, 0.01);
    drake::multibody::Parser(&plant, &scene_graph)
        .AddModels(
            "examples/resources/cartpole_softwalls/cartpole_softwalls.sdf");
    plant.Finalize();
    plant_ = &plant;
    diagram_ = builder.Build();
    diagram_context_ = diagram_->CreateDefaultContext();
    plant_context_ =
        &diagram_->GetMutableSubsystemContext(plant, diagram_context_.get());
    plant_ad_ = drake::systems::System<double>::ToAutoDiffXd(plant);
    plant_context_ad_ = plant_ad_->CreateDefaultContext();

    const GeometryId pole = plant.GetCollisionGeometriesForBody(
        plant.GetBodyByName("Pole"))[0];
    const GeometryId left_wall = plant.GetCollisionGeometriesForBody(
        plant.GetBodyByName("left_wall"))[0];
    const GeometryId right_wall = plant.GetCollisionGeometriesForBody(
        plant.GetBodyByName("right_wall"))[0];
    std::vector<SortedPair<GeometryId>> contact_pairs = {{left_wall, pole},
                                                         {right_wall, pole}};

    auto factory_options = drake::yaml::LoadYamlFile<LCSFactoryOptions>(
        "examples/resources/cartpole_softwalls/"
        "c3_controller_cartpole_options.yaml",
        "lcs_factory_options");
    lcs_factory_ = std::make_unique<LCSFactory>(
        *plant_, *plant_context_, *plant_ad_, *plant_context_ad_,
        contact_pairs, factory_options);

    options.do_final_rollout = true;
    options.rollout_lambda_slack_costs = std::vector<double>(m, 1000.0);
    options.rollout_eta_slack_costs = std::vector<double>(m, 100.0);
  }

  LCS Linearize(const VectorXd& x, const VectorXd& u) {
    lcs_factory_->UpdateStateAndInput(x, u);
    return lcs_factory_->GenerateLCS();
  }

  std::unique_ptr<T> MakeSolver(bool use_factory = true) {
    return std::make_unique<T>(Linearize(x0, VectorXd::Zero(k)), cost,
                               xdesired, options,
                               use_factory ? lcs_factory_.get() : nullptr);
  }

  // Same LCP settings as the rollout
  static c3::LCSSimulateConfig RolloutLcpConfig() {
    c3::LCSSimulateConfig config;
    config.regularized = true;
    config.min_exp = -16;
    config.max_exp = -6;
    return config;
  }

  MultibodyPlant<double>* plant_;
  std::unique_ptr<drake::systems::Diagram<double>> diagram_;
  std::unique_ptr<Context<double>> diagram_context_;
  Context<double>* plant_context_;
  std::unique_ptr<MultibodyPlant<AutoDiffXd>> plant_ad_;
  std::unique_ptr<Context<AutoDiffXd>> plant_context_ad_;
  std::unique_ptr<LCSFactory> lcs_factory_;
};

using projection_types = ::testing::Types<C3QP, C3Plus>;
TYPED_TEST_SUITE(C3WithRolloutTest, projection_types);

TYPED_TEST(C3WithRolloutTest, DisabledByDefaultWithoutFactory) {
  this->options.do_final_rollout = std::nullopt;
  this->options.rollout_lambda_slack_costs = std::nullopt;
  this->options.rollout_eta_slack_costs = std::nullopt;
  auto solver = this->MakeSolver(false);
  EXPECT_FALSE(solver->IsFinalRolloutEnabled());
  EXPECT_EQ(solver->GetRolloutQP(), nullptr);
  EXPECT_NO_THROW(solver->Solve(this->x0));

  this->options.do_final_rollout = false;
  EXPECT_FALSE(this->MakeSolver(false)->IsFinalRolloutEnabled());
}

TYPED_TEST(C3WithRolloutTest, MissingFactoryThrows) {
  EXPECT_THROW(this->MakeSolver(false), std::runtime_error);
}

TYPED_TEST(C3WithRolloutTest, InvalidSlackCostsThrow) {
  using Costs = std::optional<std::vector<double>>;
  for (Costs C3Options::*costs : {&C3Options::rollout_lambda_slack_costs,
                                  &C3Options::rollout_eta_slack_costs}) {
    const Costs valid = this->options.*costs;
    this->options.*costs = std::nullopt;
    EXPECT_THROW(this->MakeSolver(), std::runtime_error);
    this->options.*costs = std::vector<double>(this->m + 1, 1.0);
    EXPECT_THROW(this->MakeSolver(), std::runtime_error);
    this->options.*costs = std::vector<double>(this->m, -1.0);
    EXPECT_THROW(this->MakeSolver(), std::runtime_error);
    this->options.*costs = valid;
    EXPECT_NO_THROW(this->MakeSolver());
  }
}

TYPED_TEST(C3WithRolloutTest, InvalidQuaternionIndicesThrow) {
  this->options.rollout_quaternion_indices = std::vector<int>{1};
  EXPECT_THROW(this->MakeSolver(), std::exception);
}

TYPED_TEST(C3WithRolloutTest, StatusAfterSolve) {
  auto solver = this->MakeSolver();
  EXPECT_EQ(solver->GetRolloutQP()->GetStatus(),
            RolloutModeFixedQP::Status::kNotRun);
  solver->Solve(this->x0);
  EXPECT_EQ(solver->GetRolloutQP()->GetStatus(),
            RolloutModeFixedQP::Status::kSuccess);
}

TYPED_TEST(C3WithRolloutTest, RolloutMatchesSimulation) {
  auto solver = this->MakeSolver();
  solver->Solve(this->x0);
  const int N = this->N;

  const RolloutModeFixedQP* rollout = solver->GetRolloutQP();
  ASSERT_NE(rollout, nullptr);
  const auto& x_roll = rollout->GetRolloutStateTrajectory();
  const auto& u_roll = rollout->GetRolloutInputTrajectory();
  const auto& lambda_roll = rollout->GetRolloutForceTrajectory();
  ASSERT_EQ(x_roll.size(), N + 1);
  ASSERT_EQ(u_roll.size(), N);
  EXPECT_TRUE(x_roll[0].isApprox(this->x0));

  // Each step is the LCS linearized about the previous rollout state
  for (int i = 0; i < N; ++i) {
    VectorXd x = x_roll[i];
    VectorXd u = u_roll[i];
    const LCS lcs = this->Linearize(x, u);
    auto [x_next, lambda] =
        lcs.SimulateAndReturnForce(x, u, this->RolloutLcpConfig());
    EXPECT_TRUE(x_next.isApprox(x_roll[i + 1], 1e-8)) << "i = " << i;
    EXPECT_TRUE(lambda.isApprox(lambda_roll[i], 1e-8)) << "i = " << i;
    EXPECT_TRUE(lcs.A()[0].isApprox(rollout->GetRolloutLCS().A()[i]));
  }
}

TYPED_TEST(C3WithRolloutTest, ModeFixedQPRespectsDynamicsAndModes) {
  auto solver = this->MakeSolver();
  solver->Solve(this->x0);
  const RolloutModeFixedQP* rollout = solver->GetRolloutQP();
  ASSERT_TRUE(rollout->Succeeded());

  const int N = this->N;
  const int m = this->m;
  const LCS& lcs = rollout->GetRolloutLCS();
  EXPECT_EQ(lcs.N(), N);

  const auto x = solver->GetStateSolution();
  const auto u = solver->GetInputSolution();
  const auto lambda = solver->GetForceSolution();
  const auto& eta = rollout->GetEtaSolution();
  const auto& lambda_slack = rollout->GetLambdaSlackSolution();
  const auto& eta_slack = rollout->GetEtaSlackSolution();
  const auto& lambda_roll = rollout->GetRolloutForceTrajectory();
  const double tol = 1e-3;

  EXPECT_TRUE(x[0].isApprox(this->x0, tol));
  for (int i = 0; i < N; ++i) {
    // The C3 solution was replaced by the mode-fixed QP solution
    EXPECT_TRUE(x[i].isApprox(rollout->GetStateSolution()[i]));
    EXPECT_TRUE(u[i].isApprox(rollout->GetInputSolution()[i]));
    EXPECT_TRUE(lambda[i].isApprox(rollout->GetForceSolution()[i]));

    const VectorXd x_next =
        (i + 1 < N) ? x[i + 1] : solver->GetFinalStateSolution();
    const VectorXd x_pred = lcs.A()[i] * x[i] + lcs.B()[i] * u[i] +
                            lcs.D()[i] * lambda[i] + lcs.d()[i];
    EXPECT_LT((x_next - x_pred).norm(), tol) << "dynamics, i = " << i;

    const VectorXd eta_pred = lcs.E()[i] * x[i] + lcs.F()[i] * lambda[i] +
                              lcs.H()[i] * u[i] + lcs.c()[i];
    EXPECT_LT((eta[i] - eta_pred).norm(), tol) << "eta, i = " << i;

    for (int j = 0; j < m; ++j) {
      EXPECT_GE(lambda_slack[i](j), -tol);
      EXPECT_GE(eta_slack[i](j), -tol);
      if (lambda_roll[i](j) > 1e-5) {
        EXPECT_LE(std::abs(eta[i](j)), eta_slack[i](j) + tol);
        EXPECT_GE(lambda[i](j), -lambda_slack[i](j) - tol);
      } else {
        EXPECT_LE(std::abs(lambda[i](j)), lambda_slack[i](j) + tol);
        EXPECT_GE(eta[i](j), -eta_slack[i](j) - tol);
      }
    }
  }
}

// The force and η slacks are independent: a prohibitive force slack cost
// keeps the force side of the mode hard (λ ≥ 0 if active, λ = 0 if not),
// whatever the η slack does.
TYPED_TEST(C3WithRolloutTest, ExpensiveForceSlackKeepsForceModeHard) {
  this->options.rollout_lambda_slack_costs =
      std::vector<double>(this->m, 1e8);
  this->options.rollout_eta_slack_costs = std::vector<double>(this->m, 1.0);
  auto solver = this->MakeSolver();
  solver->Solve(this->x0);
  const auto* rollout = solver->GetRolloutQP();
  ASSERT_EQ(rollout->GetStatus(), RolloutModeFixedQP::Status::kSuccess);

  const auto& lambda = rollout->GetForceSolution();
  const auto& lambda_roll = rollout->GetRolloutForceTrajectory();
  const double tol = 1e-3;  // OSQP's constraint tolerance
  for (int i = 0; i < this->N; ++i) {
    EXPECT_LT(rollout->GetLambdaSlackSolution()[i].cwiseAbs().maxCoeff(),
              1e-4);
    for (int j = 0; j < this->m; ++j) {
      if (lambda_roll[i](j) > 1e-5) {
        EXPECT_GE(lambda[i](j), -tol);
      } else {
        EXPECT_LT(std::abs(lambda[i](j)), tol)
            << i << "," << j << " slack "
            << rollout->GetLambdaSlackSolution()[i](j) << " lambda "
            << lambda[i].transpose();
      }
    }
  }
}

TYPED_TEST(C3WithRolloutTest, ScaledLCS) {
  this->options.scale_lcs = true;
  auto solver = this->MakeSolver();
  solver->Solve(this->x0);
  EXPECT_TRUE(solver->GetRolloutQP()->Succeeded());
  EXPECT_NE(solver->GetLambdaScaling(), 1.0);
}

TYPED_TEST(C3WithRolloutTest, ClosedLoopWithConstraints) {
  auto solver = this->MakeSolver();
  Eigen::RowVectorXd A = Eigen::RowVectorXd::Ones(1);
  solver->AddLinearConstraint(A, -10.0, 10.0, c3::INPUT);
  VectorXd x = this->x0;
  for (int step = 0; step < 5; ++step) {
    static_cast<c3::C3&>(*solver).UpdateLCS(
        this->Linearize(x, solver->GetInputSolution()[0]));
    solver->Solve(x);
    ASSERT_TRUE(solver->GetRolloutQP()->Succeeded());
    VectorXd u = solver->GetInputSolution()[0];
    EXPECT_LE(std::abs(u(0)), 10.0 + 1e-3);
    x = this->Linearize(x, u).Simulate(x, u);
  }
  solver->RemoveConstraints();
  EXPECT_NO_THROW(solver->Solve(x));
}

// Constraints added to C3 are enforced by the mode-fixed QP too, in C3's
// units: force constraints act on C3's scaled λ, so with scale_lcs the
// physical λ satisfies A λ / s in [lb, ub].
TYPED_TEST(C3WithRolloutTest, UserConstraintsMirroredWithScaling) {
  this->options.scale_lcs = true;
  auto solver = this->MakeSolver();
  solver->Solve(this->x0);
  const auto* rollout = solver->GetRolloutQP();
  ASSERT_EQ(rollout->GetStatus(), RolloutModeFixedQP::Status::kSuccess);
  const double s = solver->GetLambdaScaling();
  ASSERT_NE(s, 1.0);

  // Bounds at half of the unconstrained solution's peaks, so they bind
  double u_peak = 0, lambda_peak = 0;
  int j_peak = 0;
  for (int i = 0; i < this->N; ++i) {
    u_peak = std::max(u_peak, rollout->GetInputSolution()[i].cwiseAbs().maxCoeff());
    for (int j = 0; j < this->m; ++j) {
      if (rollout->GetForceSolution()[i](j) > lambda_peak) {
        lambda_peak = rollout->GetForceSolution()[i](j);
        j_peak = j;
      }
    }
  }
  ASSERT_GT(u_peak, 1e-2);
  const double u_bound = 0.5 * u_peak;
  solver->AddLinearConstraint(Eigen::RowVectorXd::Ones(1), -u_bound, u_bound,
                              c3::INPUT);
  const bool bound_force = lambda_peak > 1e-2;
  const double lambda_bound = 0.5 * lambda_peak / s;  // C3's scaled units
  if (bound_force) {
    Eigen::RowVectorXd A = Eigen::RowVectorXd::Zero(this->m);
    A(j_peak) = 1;
    solver->AddLinearConstraint(A, -1e6, lambda_bound, c3::FORCE);
  }

  solver->Solve(this->x0);
  ASSERT_EQ(rollout->GetStatus(), RolloutModeFixedQP::Status::kSuccess);
  const double tol = 1e-3;
  double lambda_max = -1e9;
  for (int i = 0; i < this->N; ++i) {
    EXPECT_LE(rollout->GetInputSolution()[i].cwiseAbs().maxCoeff(),
              u_bound + tol) << i;
    if (bound_force) {
      EXPECT_LE(rollout->GetForceSolution()[i](j_peak) / s,
                lambda_bound + tol) << i;
      lambda_max = std::max(lambda_max, rollout->GetForceSolution()[i](j_peak));
    }
  }
  // The bound binds at C3's value (λ / s), not at the physical λ
  if (bound_force) EXPECT_NEAR(lambda_max / s, lambda_bound, 5e-3);

  // Removed from the mode-fixed QP as well
  solver->RemoveConstraints();
  solver->Solve(this->x0);
  ASSERT_EQ(rollout->GetStatus(), RolloutModeFixedQP::Status::kSuccess);
  double u_peak_after = 0;
  for (int i = 0; i < this->N; ++i) {
    u_peak_after = std::max(
        u_peak_after, rollout->GetInputSolution()[i].cwiseAbs().maxCoeff());
  }
  EXPECT_GT(u_peak_after, u_bound + tol);
}

// C3Plus::AddStageLinearConstraint, on [x_k, λ_k, u_k, η_k, x_{k+1}] with λ
// and η in C3's scaled units, is enforced by the mode-fixed QP too.
TYPED_TEST(C3WithRolloutTest, StageConstraintMirrored) {
  if constexpr (!std::is_same_v<TypeParam, C3Plus>) {
    GTEST_SKIP() << "AddStageLinearConstraint is C3Plus only";
  } else {
  auto& f = *this;
  f.options.scale_lcs = true;
  auto solver = f.MakeSolver();
  solver->Solve(f.x0);
  const auto* rollout = solver->GetRolloutQP();
  ASSERT_EQ(rollout->GetStatus(), RolloutModeFixedQP::Status::kSuccess);
  const double s = solver->GetLambdaScaling();
  const int n = f.n, m = f.m, k = f.k;

  // Rows: u_k + x_{k+1}(0) <= b, and λ_k(j) + η_k(j) <= c (scaled)
  double b = 1e9, c_peak = 0;
  int j_peak = 0;
  for (int i = 0; i < f.N; ++i) {
    const VectorXd x_next = rollout->GetStateSolution()[i + 1];
    b = std::min(b, rollout->GetInputSolution()[i](0) + x_next(0));
    for (int j = 0; j < m; ++j) {
      const double v = (rollout->GetForceSolution()[i](j) +
                        rollout->GetEtaSolution()[i](j)) / s;
      if (v > c_peak) { c_peak = v; j_peak = j; }
    }
  }
  Eigen::MatrixXd A = Eigen::MatrixXd::Zero(2, 2 * n + 2 * m + k);
  A(0, n + m) = 1;           // u_k
  A(0, n + 2 * m + k) = 1;   // x_{k+1}(0)
  A(1, n + j_peak) = 1;              // λ_k(j)
  A(1, n + m + k + j_peak) = 1;      // η_k(j)
  const Eigen::Vector2d ub(b - 0.05, 0.5 * c_peak);
  const Eigen::Vector2d lb = Eigen::Vector2d::Constant(-1e6);
  solver->AddStageLinearConstraint(A, lb, ub);

  solver->Solve(f.x0);
  ASSERT_EQ(rollout->GetStatus(), RolloutModeFixedQP::Status::kSuccess);
  const double tol = 1e-3;
  double row1_max = -1e9;
  for (int i = 0; i < f.N; ++i) {
    const VectorXd x_next = rollout->GetStateSolution()[i + 1];
    EXPECT_LE(rollout->GetInputSolution()[i](0) + x_next(0), ub(0) + tol) << i;
    const double row1 = (rollout->GetForceSolution()[i](j_peak) +
                         rollout->GetEtaSolution()[i](j_peak)) / s;
    EXPECT_LE(row1, ub(1) + tol) << i;
    row1_max = std::max(row1_max, row1);
  }
  // The λ/η row binds in C3's scaled units
  EXPECT_NEAR(row1_max, ub(1), 5e-3);
  solver->RemoveConstraints();
  solver->Solve(f.x0);
  EXPECT_EQ(rollout->GetStatus(), RolloutModeFixedQP::Status::kSuccess);
  }
}

// A single-contact LCS where the LCP 0 ≤ λ ⊥ −λ + q ≥ 0 with q < 0 has no
// solution, so the rollout step must report a failure.
GTEST_TEST(RolloutSimulateStepTest, InfeasibleLcpFails) {
  const Eigen::MatrixXd I = Eigen::MatrixXd::Identity(1, 1);
  const Eigen::VectorXd one = Eigen::VectorXd::Ones(1);
  const LCS lcs(I, I, I, 0 * one, I, -I, 0 * I, -one, 1, 0.01);
  VectorXd x = -one;  // q = E x + H u + c = -2
  VectorXd u = 0 * one;
  VectorXd x_next, lambda;

  c3::LCSSimulateConfig config;
  EXPECT_FALSE(
      RolloutModeFixedQP::SimulateStep(lcs, x, u, config, &x_next, &lambda));
  config.regularized = true;
  config.min_exp = -16;
  config.max_exp = -6;
  EXPECT_FALSE(
      RolloutModeFixedQP::SimulateStep(lcs, x, u, config, &x_next, &lambda));
}

// For a solvable LCP, the step matches LCS::SimulateAndReturnForce.
GTEST_TEST(RolloutSimulateStepTest, MatchesLcsSimulate) {
  C3CartpoleProblem problem;
  VectorXd x = problem.x0;
  VectorXd u = Eigen::VectorXd::Constant(1, 0.3);
  VectorXd x_next, lambda;
  ASSERT_TRUE(RolloutModeFixedQP::SimulateStep(*problem.pSystem, x, u,
                                               c3::LCSSimulateConfig(),
                                               &x_next, &lambda));
  auto [x_expected, lambda_expected] =
      problem.pSystem->SimulateAndReturnForce(x, u);
  EXPECT_TRUE(x_next.isApprox(x_expected));
  EXPECT_TRUE(lambda.isApprox(lambda_expected));
  EXPECT_GT(lambda.norm(), 0);  // the pole starts in contact with a wall
}

}  // namespace

namespace {

// SetRecordIterates: one record per QP (each ADMM iteration, then the final
// QP), and the pre-rollout solution is what Solve would have returned
// without the rollout.
TYPED_TEST(C3WithRolloutTest, RecordsQPIteratesAndPreRolloutSolution) {
  this->options.end_on_qp_step = true;
  this->options.do_final_rollout = std::nullopt;
  auto plain = this->MakeSolver(false);
  plain->Solve(this->x0);

  this->options.do_final_rollout = true;
  auto solver = this->MakeSolver();
  EXPECT_TRUE(solver->GetQPIterates().empty());  // off by default
  solver->SetRecordIterates(true);
  solver->Solve(this->x0);

  const auto& iterates = solver->GetQPIterates();
  ASSERT_EQ(static_cast<int>(iterates.size()), this->options.admm_iter + 1);
  for (int i = 0; i <= this->options.admm_iter; ++i) {
    EXPECT_EQ(iterates[i].admm_iteration, i);
    EXPECT_EQ(iterates[i].is_final_solve, i == this->options.admm_iter);
    ASSERT_EQ(static_cast<int>(iterates[i].x.size()), this->N + 1);
    ASSERT_EQ(static_cast<int>(iterates[i].lambda.size()), this->N);
    ASSERT_EQ(static_cast<int>(iterates[i].u.size()), this->N);
    // x0 is an equality constraint, met to OSQP's tolerance
    EXPECT_TRUE(iterates[i].x[0].isApprox(this->x0, 1e-4))
        << i << ": " << iterates[i].x[0].transpose() << " vs "
        << this->x0.transpose() << " failed=" << iterates[i].qp_failed;
  }

  // Without the rollout, the solve is identical (same problem, same solver),
  // so the pre-rollout record matches the plain solver's solution.
  const auto& pre = solver->GetPreRolloutSolution();
  const auto z = plain->GetFullSolution();
  for (int i = 0; i < this->N; ++i) {
    EXPECT_TRUE(pre.x[i].isApprox(z[i].head(this->n), 1e-6)) << i;
    EXPECT_TRUE(pre.lambda[i].isApprox(z[i].segment(this->n, this->m), 1e-6) ||
                (pre.lambda[i] - z[i].segment(this->n, this->m)).norm() < 1e-8)
        << i;
  }
  // The final QP record is the pre-rollout solution (end_on_qp_step).
  EXPECT_TRUE(iterates.back().x[1].isApprox(pre.x[1], 1e-9));
  // The returned solution is the mode-fixed QP's.
  const auto& qp = solver->GetRolloutQP()->GetStateSolution();
  EXPECT_TRUE(solver->GetFullSolution()[1].head(this->n).isApprox(qp[1], 1e-9));
}

}  // namespace
