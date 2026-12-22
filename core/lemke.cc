#include "core/lemke.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace c3 {

using Eigen::VectorXd;
using RowMatrixXd =
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

bool LemkeActiveSet(const Eigen::MatrixXd& M, const VectorXd& q,
                    std::vector<int>* active, int max_pivots) {
  const int n = q.size();
  active->clear();
  int r;
  if (n == 0 || q.minCoeff(&r) >= 0) return true;

  // Dictionary: basic = T(:, 0..n) * nonbasic + T(:, n + 1), starting from
  // w = M z + 1 z0 + q.  Variables are numbered w: 0..n-1, z: n..2n-1, z0: 2n.
  RowMatrixXd T(n, n + 2);
  T.leftCols(n) = M;
  T.col(n).setOnes();
  T.col(n + 1) = q;
  std::vector<int> basic(n), nonbasic(n + 1);
  for (int i = 0; i < n; i++) {
    basic[i] = i;
    nonbasic[i] = n + i;
  }
  nonbasic[n] = 2 * n;

  int s = n;  // entering column: z0, in the row with the most negative q
  for (int pivot = 0; pivot < max_pivots; pivot++) {
    const double p = T(r, s);
    T(r, s) = -1;
    T.row(r) /= -p;  // the leaving variable now sits in column s
    for (int i = 0; i < n; i++) {
      if (i == r) continue;
      const double f = T(i, s);
      if (f == 0) continue;
      T(i, s) = 0;
      T.row(i) += f * T.row(r);
    }
    std::swap(basic[r], nonbasic[s]);
    const int left = nonbasic[s];
    if (left == 2 * n) {
      for (int i = 0; i < n; i++) {
        if (basic[i] >= n) active->push_back(basic[i] - n);
      }
      std::sort(active->begin(), active->end());
      return true;
    }

    // The complement of the variable that left enters.
    const int entering = left < n ? left + n : left - n;
    s = std::find(nonbasic.begin(), nonbasic.end(), entering) -
        nonbasic.begin();

    // Ratio test.  Among ties, z0 leaves if it can, else the largest pivot.
    constexpr double kPivotTol = 1e-11;
    double min_ratio = std::numeric_limits<double>::infinity();
    for (int i = 0; i < n; i++) {
      if (T(i, s) < -kPivotTol) {
        min_ratio = std::min(min_ratio, std::max(T(i, n + 1), 0.0) / -T(i, s));
      }
    }
    if (!std::isfinite(min_ratio)) return false;  // secondary ray
    const double tie = min_ratio + 1e-12 * std::max(1.0, min_ratio);
    r = -1;
    for (int i = 0; i < n; i++) {
      if (T(i, s) >= -kPivotTol ||
          std::max(T(i, n + 1), 0.0) / -T(i, s) > tie) {
        continue;
      }
      if (basic[i] == 2 * n) {
        r = i;
        break;
      }
      if (r < 0 || T(i, s) < T(r, s)) r = i;
    }
  }
  return false;
}

}  // namespace c3
