// Times LCS::Simulate's LCP solvers on LCSs dumped by a controller.
// Usage: lemke_benchmark <lcs_*.txt> ...
// Each file holds matrices as "name rows cols" headers followed by row-major
// values (dairlib's DEFORM_LCS_DUMP_DIR writes them).  From each LCS's x0 the
// program simulates pushes along the last input and compares, per step, the
// next state of Drake's regularized Lemke solver and of LemkeActiveSet.
#include <chrono>
#include <fstream>
#include <iostream>
#include <map>

#include "core/lcs.h"
#include "core/lemke.h"

using Eigen::MatrixXd;
using Eigen::VectorXd;

int main(int argc, char** argv) {
  double ms_moby = 0, ms_fast = 0, ms_set = 0;
  int steps = 0, accepted = 0, same = 0, n_lambda = 0;
  for (int a = 1; a < argc; a++) {
    std::map<std::string, MatrixXd> v;
    std::ifstream f(argv[a]);
    std::string name;
    int r, c;
    while (f >> name >> r >> c) {
      MatrixXd& m = v[name] = MatrixXd(r, c);
      for (int i = 0; i < r; i++)
        for (int j = 0; j < c; j++) f >> m(i, j);
    }
    const c3::LCS lcs(v.at("A"), v.at("B"), v.at("D"), v.at("d"), v.at("E"),
                      v.at("F"), v.at("H"), v.at("c"), 5, v.at("dt")(0, 0));
    n_lambda = lcs.num_lambdas();
    c3::LCSSimulateConfig moby;
    moby.regularized = true;
    moby.min_exp = -8;
    c3::LCSSimulateConfig fast = moby;
    fast.fast_lemke = true;
    for (double push : {0., -1., -2., -3.}) {
      VectorXd x = v.at("x0").reshaped();
      VectorXd u = VectorXd::Zero(lcs.num_inputs());
      u(u.size() - 1) = push;
      for (int k = 0; k < 5; k++) {
        auto t0 = std::chrono::steady_clock::now();
        const VectorXd x_moby = lcs.Simulate(x, u, moby);
        auto t1 = std::chrono::steady_clock::now();
        const VectorXd x_fast = lcs.Simulate(x, u, fast);
        auto t2 = std::chrono::steady_clock::now();
        std::vector<int> active;
        accepted += c3::LemkeActiveSet(
            lcs.F()[0], lcs.E()[0] * x + lcs.c()[0] + lcs.H()[0] * u, &active);
        auto t3 = std::chrono::steady_clock::now();
        auto ms = [](auto d) {
          return std::chrono::duration<double, std::milli>(d).count();
        };
        ms_moby += ms(t1 - t0);
        ms_fast += ms(t2 - t1);
        ms_set += ms(t3 - t2);
        steps++;
        same += (x_moby - x_fast).lpNorm<Eigen::Infinity>() < 1e-6;
        x = x_moby;
      }
    }
  }
  std::cout << steps << " steps, " << n_lambda << " lambdas; ms per step: Moby "
            << ms_moby / steps << ", Simulate with fast_lemke "
            << ms_fast / steps << " (active set only " << ms_set / steps
            << "); terminated " << accepted << ", same next state " << same
            << std::endl;
}
