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
    options.rollout_slack_costs = std::vector<double>(m, 100.0);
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
  this->options.rollout_slack_costs = std::nullopt;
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
  this->options.rollout_slack_costs = std::nullopt;
  EXPECT_THROW(this->MakeSolver(), std::runtime_error);
  this->options.rollout_slack_costs = std::vector<double>(this->m + 1, 1.0);
  EXPECT_THROW(this->MakeSolver(), std::runtime_error);
  this->options.rollout_slack_costs = std::vector<double>(this->m, -1.0);
  EXPECT_THROW(this->MakeSolver(), std::runtime_error);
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
  const auto& slack = rollout->GetSlackSolution();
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
      EXPECT_GE(slack[i](j), -tol);
      if (lambda_roll[i](j) > 1e-5) {
        EXPECT_LE(std::abs(eta[i](j)), slack[i](j) + tol);
        EXPECT_GE(lambda[i](j), -slack[i](j) - tol);
      } else {
        EXPECT_LE(std::abs(lambda[i](j)), slack[i](j) + tol);
        EXPECT_GE(eta[i](j), -slack[i](j) - tol);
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
