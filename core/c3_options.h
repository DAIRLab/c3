#pragma once

#include <iostream>

#include <drake/common/yaml/yaml_io_options.h>

#include "drake/common/yaml/yaml_io.h"
#include "drake/common/yaml/yaml_read_archive.h"

namespace c3 {

struct C3Options {
  // Hyperparameters
  bool warm_start =
      true;  // Use results of current admm iteration as warm start for next
  std::optional<bool> penalize_input_change =
      true;  // Penalize change in input between iterations
  bool end_on_qp_step =
      true;  // If false, Run a half step calculating the state using the LCS
  bool scale_lcs =
      true;  // Scale the LCS matrices by a factor of norm(A[0])/norm(D[0])

  int num_threads = 10;  // 0 is dynamic, greater than 0 for a fixed count
  int delta_option =
      1;  // 1 initializes the state value of the delta value with x0

  std::optional<double> M = 1000;  // big M value for MIQP

  std::optional<double>
      qp_projection_alpha;  // alpha value for the QP projection
  std::optional<double>
      qp_projection_scaling;  // scaling factor for the QP projection

  std::optional<double>
      final_augmented_cost_contact_scaling;  // scaling factor for the final
                                             // augmented cost matrix for C3+
                                             // projection
  std::optional<std::vector<int>>
      final_augmented_cost_contact_indices;  // vector for scaling the final
                                             // augmented cost matrix for C3+
                                             // projection

  int admm_iter = 3;  // total number of ADMM iterations

  // See comments below for how we parse the .yaml into the cost matrices
  double gamma;          // scaling factor for state and input the cost matrices
  float rho_scale = 10;  // scaling of rho parameter (/rho = rho_scale * /rho)
  Eigen::MatrixXd Q;
  Eigen::MatrixXd R;
  Eigen::MatrixXd G;
  Eigen::MatrixXd U;

  // Uniform scaling of the cost matrices.
  // Q = w_Q * diag(q_vector)
  // R = w_R * diag(r_vector)
  // G = w_G * diag(g_vector)
  // U = w_U * diag(u_vector)
  double w_Q;
  double w_R;
  double w_G;
  double w_U;

  // Unused except when parsing the costs from a yaml
  // We assume a diagonal Q, R, G, U matrix, so we can just specify the diagonal
  // terms as *_vector. To make indexing even easier, we split the parsing of
  // the g_vector and u_vector into the x, lambda, and u terms. *_lambda are the
  // default weights. If not specified, the Stewart and Trinkle formulation of
  // *_gamma, *_lambda_n, *_lambda_t will be used.
  std::vector<double> q_vector;
  std::vector<double> r_vector;

  std::vector<double> g_x;
  std::vector<double> g_gamma;
  std::vector<double> g_lambda_n;
  std::vector<double> g_lambda_t;
  std::vector<double> g_lambda;
  std::vector<double> g_u;
  std::optional<std::vector<double>> g_eta_slack;
  std::optional<std::vector<double>> g_eta_n;
  std::optional<std::vector<double>> g_eta_t;
  std::optional<std::vector<double>> g_eta;

  std::vector<double> u_x;
  std::vector<double> u_gamma;
  std::vector<double> u_lambda_n;
  std::vector<double> u_lambda_t;
  std::vector<double> u_lambda;
  std::vector<double> u_u;
  std::optional<std::vector<double>> u_eta_slack;
  std::optional<std::vector<double>> u_eta_n;
  std::optional<std::vector<double>> u_eta_t;
  std::optional<std::vector<double>> u_eta;


  // Final rollout + mode-fixed QP (see c3_with_rollout.h). If true, after the
  // usual C3 solve the system is rolled out from x0 with the C3 inputs
  // (re-linearizing at every step), and a QP with the contact mode fixed by
  // the rollout is solved. Its solution replaces the C3 solution. If the LCP
  // solver fails during the rollout or the mode-fixed QP fails, C3 falls back
  // as for a failed QP (the state held with the previous solve's inputs;
  // last_solve_failed()).
  std::optional<bool> do_final_rollout = false;
  // Diagonals of the quadratic costs on the mode-fixed QP's mode constraint
  // slacks: ε_λ on the force side and ε_η on the η side (one entry per
  // contact variable each). Both are required if do_final_rollout is true.
  std::optional<std::vector<double>> rollout_lambda_slack_costs;
  std::optional<std::vector<double>> rollout_eta_slack_costs;
  // Rollout forces above this value mark a contact as active (η = 0),
  // otherwise it is inactive (λ = 0).
  std::optional<double> rollout_active_lambda_tolerance = 1e-5;
  // Quaternion costs for the mode-fixed QP. For each start index in
  // rollout_quaternion_indices, the 4x4 block of Q is replaced by
  //   gammaⁱ * weight * (hessian + regularization)
  // where hessian is that of the squared angle error between the rollout
  // quaternion and the target quaternion (as in C3Controller). Empty or unset
  // leaves Q unchanged.
  std::optional<std::vector<int>> rollout_quaternion_indices;
  std::optional<double> rollout_quaternion_weight;
  std::optional<double> rollout_quaternion_regularizer_fraction;

  template <typename Archive>
  void Serialize(Archive* a) {
    a->Visit(DRAKE_NVP(warm_start));
    a->Visit(DRAKE_NVP(penalize_input_change));
    a->Visit(DRAKE_NVP(end_on_qp_step));
    a->Visit(DRAKE_NVP(scale_lcs));

    a->Visit(DRAKE_NVP(num_threads));
    a->Visit(DRAKE_NVP(delta_option));

    a->Visit(DRAKE_NVP(M));
    a->Visit(DRAKE_NVP(qp_projection_alpha));
    a->Visit(DRAKE_NVP(qp_projection_scaling));
    a->Visit(DRAKE_NVP(final_augmented_cost_contact_scaling));
    a->Visit(DRAKE_NVP(final_augmented_cost_contact_indices));

    a->Visit(DRAKE_NVP(admm_iter));

    a->Visit(DRAKE_NVP(rho_scale));
    a->Visit(DRAKE_NVP(gamma));

    a->Visit(DRAKE_NVP(w_Q));
    a->Visit(DRAKE_NVP(w_R));
    a->Visit(DRAKE_NVP(w_G));
    a->Visit(DRAKE_NVP(w_U));
    a->Visit(DRAKE_NVP(q_vector));
    a->Visit(DRAKE_NVP(r_vector));
    a->Visit(DRAKE_NVP(g_x));
    a->Visit(DRAKE_NVP(g_gamma));
    a->Visit(DRAKE_NVP(g_lambda_n));
    a->Visit(DRAKE_NVP(g_lambda_t));
    a->Visit(DRAKE_NVP(g_lambda));
    a->Visit(DRAKE_NVP(g_u));
    a->Visit(DRAKE_NVP(g_eta_slack));
    a->Visit(DRAKE_NVP(g_eta_n));
    a->Visit(DRAKE_NVP(g_eta_t));
    a->Visit(DRAKE_NVP(g_eta));
    a->Visit(DRAKE_NVP(u_x));
    a->Visit(DRAKE_NVP(u_gamma));
    a->Visit(DRAKE_NVP(u_lambda_n));
    a->Visit(DRAKE_NVP(u_lambda_t));
    a->Visit(DRAKE_NVP(u_lambda));
    a->Visit(DRAKE_NVP(u_u));
    a->Visit(DRAKE_NVP(u_eta_slack));
    a->Visit(DRAKE_NVP(u_eta_n));
    a->Visit(DRAKE_NVP(u_eta_t));
    a->Visit(DRAKE_NVP(u_eta));
    a->Visit(DRAKE_NVP(do_final_rollout));
    a->Visit(DRAKE_NVP(rollout_lambda_slack_costs));
    a->Visit(DRAKE_NVP(rollout_eta_slack_costs));
    a->Visit(DRAKE_NVP(rollout_active_lambda_tolerance));
    a->Visit(DRAKE_NVP(rollout_quaternion_indices));
    a->Visit(DRAKE_NVP(rollout_quaternion_weight));
    a->Visit(DRAKE_NVP(rollout_quaternion_regularizer_fraction));

    std::vector<double> g_vector;
    g_vector.insert(g_vector.end(), g_x.begin(), g_x.end());
    if (g_lambda.empty()) {
      g_lambda.insert(g_lambda.end(), g_gamma.begin(), g_gamma.end());
      g_lambda.insert(g_lambda.end(), g_lambda_n.begin(), g_lambda_n.end());
      g_lambda.insert(g_lambda.end(), g_lambda_t.begin(), g_lambda_t.end());
    }
    g_vector.insert(g_vector.end(), g_lambda.begin(), g_lambda.end());
    g_vector.insert(g_vector.end(), g_u.begin(), g_u.end());
    std::vector<double> g_eta_vector = g_eta.value_or(std::vector<double>());
    if (g_eta_vector.empty() && g_eta_slack.has_value()) {
      g_eta_vector.insert(g_eta_vector.end(), g_eta_slack->begin(),
                          g_eta_slack->end());
      g_eta_vector.insert(g_eta_vector.end(), g_eta_n->begin(), g_eta_n->end());
      g_eta_vector.insert(g_eta_vector.end(), g_eta_t->begin(), g_eta_t->end());
    }
    g_vector.insert(g_vector.end(), g_eta_vector.begin(), g_eta_vector.end());

    std::vector<double> u_vector;
    u_vector.insert(u_vector.end(), u_x.begin(), u_x.end());
    if (u_lambda.empty()) {
      u_lambda.insert(u_lambda.end(), u_gamma.begin(), u_gamma.end());
      u_lambda.insert(u_lambda.end(), u_lambda_n.begin(), u_lambda_n.end());
      u_lambda.insert(u_lambda.end(), u_lambda_t.begin(), u_lambda_t.end());
    }
    u_vector.insert(u_vector.end(), u_lambda.begin(), u_lambda.end());
    u_vector.insert(u_vector.end(), u_u.begin(), u_u.end());
    std::vector<double> u_eta_vector = u_eta.value_or(std::vector<double>());
    if (u_eta_vector.empty() && u_eta_slack.has_value()) {
      u_eta_vector.insert(u_eta_vector.end(), u_eta_slack->begin(),
                          u_eta_slack->end());
      u_eta_vector.insert(u_eta_vector.end(), u_eta_n->begin(), u_eta_n->end());
      u_eta_vector.insert(u_eta_vector.end(), u_eta_t->begin(), u_eta_t->end());
    }
    u_vector.insert(u_vector.end(), u_eta_vector.begin(), u_eta_vector.end());

    Eigen::VectorXd q = Eigen::Map<Eigen::VectorXd, Eigen::Unaligned>(
        this->q_vector.data(), this->q_vector.size());
    Eigen::VectorXd r = Eigen::Map<Eigen::VectorXd, Eigen::Unaligned>(
        this->r_vector.data(), this->r_vector.size());
    Eigen::VectorXd g = Eigen::Map<Eigen::VectorXd, Eigen::Unaligned>(
        g_vector.data(), g_vector.size());
    Eigen::VectorXd u = Eigen::Map<Eigen::VectorXd, Eigen::Unaligned>(
        u_vector.data(), u_vector.size());

    Q = w_Q * q.asDiagonal();
    R = w_R * r.asDiagonal();
    G = w_G * g.asDiagonal();
    U = w_U * u.asDiagonal();
  }
};

inline C3Options LoadC3Options(const std::string& filename) {
  auto options = drake::yaml::LoadYamlFile<C3Options>(
      filename, std::nullopt, std::nullopt,
      drake::yaml::LoadYamlOptions{.allow_yaml_with_no_cpp = false,
                                   .allow_cpp_with_no_yaml = true,
                                   .retain_map_defaults = false});
  return options;
}

}  // namespace c3
