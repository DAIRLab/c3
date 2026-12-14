#include "c3_miqp.h"

namespace c3 {

using Eigen::MatrixXd;
using Eigen::VectorXd;
using std::vector;

C3MIQP::C3MIQP(const LCS& LCS, const CostMatrices& costs,
               const vector<VectorXd>& xdesired, const C3Options& options,
               multibody::LCSFactory* lcs_factory)
    : C3(LCS, costs, xdesired, options, lcs_factory), M_(options.M) {
  throw std::runtime_error(
      "The Gurobi bindings were not compiled. You'll need to use a different "
      "projection method. To compile with Gurobi, follow the instruction "
      "listed in install/README");
}

VectorXd C3MIQP::SolveSingleProjection(const MatrixXd& U,
                                       const VectorXd& delta_c,
                                       const MatrixXd& E, const MatrixXd& F,
                                       const MatrixXd& H, const VectorXd& c,
                                       const int admm_iteration,
                                       const int& warm_start_index) {
  throw std::runtime_error(
      "The Gurobi bindings were not compiled.  You'll need to use a different "
      "projection method.");
}

}  // namespace c3
