#pragma once

#include <vector>

#include <Eigen/Dense>

namespace c3 {

/*!
 * Solves the LCP 0 <= z _|_ Mz + q >= 0 with Lemke's method (covering vector
 * of ones) on a condensed tableau, which costs O(n^2) per pivot.  Drake's
 * MobyLcpSolver solves a linear system from scratch at every pivot, O(n^3),
 * but handles degenerate problems better.
 *
 * @param M, q the problem
 * @param[out] active the indices of the basic entries of z, increasing.  The
 *   tableau accumulates rounding errors, so callers should recompute z from
 *   this set and check it.
 * @return false on a secondary ray or after max_pivots
 */
bool LemkeActiveSet(const Eigen::MatrixXd& M, const Eigen::VectorXd& q,
                    std::vector<int>* active, int max_pivots = 1000);

}  // namespace c3
