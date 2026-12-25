// 推論エンジンの検証。
//  1. JAX (FP64) の自動微分と一致するか
//  2. 力がエネルギーの数値微分と一致するか
//  3. セルリストが総当たりと同じ対を見つけるか、スキン付きでも値が変わらないか
//  4. まとめて評価しても 1 系ずつと同じ値か。レーン数を変えても同じか
//  5. 平行移動・周期境界の折り返しで値が変わらないか
#include <algorithm>
#include <iterator>
#include <map>
#include <random>
#include <sstream>

#include "../core/engine.hpp"
#include "../core/io.hpp"
#include "cases.hpp"

using namespace mlip;

struct Out {
  double e;
  std::vector<double> f;
};
static Out run(Engine& en, System s, bool brute, double skin, Gang& g) {
  NeighborList nl;
  if (brute) build_brute(s, kCutoff, skin, nl);
  else wrap(s), build_cells(s, kCutoff, skin, nl);
  Out o{0, std::vector<double>(3 * s.size())};
  EvalItem it{&s, &nl, o.f.data(), 0};
  en.eval(&it, 1, g, nullptr);
  o.e = it.energy;
  return o;
}
int main(int argc, char** argv) {
  const std::string dir = argc > 1 ? argv[1] : "model";
  static Weights w;
  if (!load_weights(dir + "/weights.bin", w)) return 1;
  auto cases = load_cases(dir + "/reference.txt");
  Gang one(1), four(4);
  std::printf("SIMD: %s, sizeof(Weights) = %zu\n", simd_name(), sizeof(Weights));

  struct Tol {
    Kernel k;
    double e, f;  // 原子あたりエネルギー [eV], 力 [eV/A]
  };
  // 力の許容値の根拠: ref-f64 は丸めだけ。table-f64 に残るのは表 (512 区間) の補間誤差で、
  // モデル自体の誤差 (約 3e-2 eV/A) の 1/300 を上限にする。FP16 は「この程度ずれる」ことの記録。
  std::vector<Tol> tol = {{Kernel::RefF64, 1e-11, 1e-10}, {Kernel::RefF32, 2e-6, 2e-4},  {Kernel::SimdF32, 2e-6, 2e-4},
                          {Kernel::TableF64, 1e-7, 1e-4}, {Kernel::TableF32, 2e-6, 2e-4}};
#ifdef MLIP_HAS_FP16
  tol.push_back({Kernel::TableMixed, 1e-2, 3e-1});
  tol.push_back({Kernel::TableF16, 2e-1, 2e0});
#endif

  std::printf("\n[1] JAX の自動微分との比較\n");
  std::map<int, std::unique_ptr<Engine>> en;
  for (const Tol& t : tol) en[int(t.k)] = make_engine(t.k, w);
  for (const Tol& t : tol) {
    double de = 0, df = 0;
    for (const Case& c : cases) {
      Out o = run(*en[int(t.k)], c.s, true, 0, one);
      de = std::max(de, std::abs(o.e - c.e) / c.s.size());
      df = std::max(df, max_diff(o.f, c.f));
    }
    char b[128];
    std::snprintf(b, sizeof b, "%-11s エネルギー/原子の最大差 [eV]", kKernelId[int(t.k)]);
    check(de < t.e, b, de, t.e);
    std::snprintf(b, sizeof b, "%-11s 力の最大差 [eV/A]", kKernelId[int(t.k)]);
    check(df < t.f, b, df, t.f);
  }

  std::printf("\n[2] 力 = -dE/dr (中心差分, FP64)\n");
  std::mt19937 rng(1);
  for (Kernel k : {Kernel::RefF64, Kernel::TableF64}) {
    double worst = 0;
    for (const Case& c : cases)
      for (int t = 0; t < 6; ++t) {
        const int q = static_cast<int>(rng() % (3 * c.s.size()));
        System a = c.s, b = c.s;
        const double h = 1e-4;
        a.pos[q] += h, b.pos[q] -= h;
        const double num = -(run(*en[int(k)], a, true, 0, one).e - run(*en[int(k)], b, true, 0, one).e) / (2 * h);
        worst = std::max(worst, std::abs(num - run(*en[int(k)], c.s, true, 0, one).f[q]));
      }
    // 表引き版の力は「補間されたエネルギー」の厳密な微分なので、同じ精度で一致するはず
    check(worst < 2e-6, kKernelId[int(k)], worst, 2e-6);
  }

  {
    // 1 A より近い原子がいたら、どの版ももっともらしい値を返してはいけない
    int silent = 0;
    for (const Tol& t : tol)
      for (double r : {0.0, 0.3, 0.9}) {
        System s;
        s.z = {4, 4, 4};
        s.pos = {0, 0, 0, r, 0, 0, 2.7, 0.4, 0};
        const bool ref = t.k == Kernel::RefF64 || t.k == Kernel::RefF32 || t.k == Kernel::SimdF32;
        if (ref && r > 0) continue;  // 式どおりの版は、重なっていなければ値が決まる
        silent += std::isfinite(run(*en[int(t.k)], s, true, 0, one).e);
      }
    check(silent == 0, "重なった原子には NaN を返す", silent, 0);
  }

  std::printf("\n[3] セルリスト\n");
  {
    // 境界ちょうどの対は float の丸めでどちらに転んでもよい (スキンの外周なので力に効かない)。
    // それ以外の食い違いは 1 つも許さない。
    int wrong = 0, border = 0;
    long pairs = 0;
    double df = 0;
    std::uniform_real_distribution<double> U(0, 1);
    for (int t = 0; t < 200; ++t) {
      System s;
      const int n = 1 + static_cast<int>(rng() % 220);
      const double skin = 0.8 * U(rng);
      for (int d = 0; d < 3; ++d) {
        s.periodic[d] = rng() % 3 != 0;
        s.box[d] = (5.9 + 16 * U(rng)) * (t % 10 == 9 ? 40 : 1);  // 10 回に 1 回は、だだっ広い空間にまばらに置く
      }
      for (int i = 0; i < n; ++i) {
        s.z.push_back(static_cast<uint8_t>(rng() % kSpecies));
        for (int d = 0; d < 3; ++d) s.pos.push_back(U(rng) * s.box[d]);
      }
      NeighborList a, b;
      build_brute(s, kCutoff, skin, a);
      build_cells(s, kCutoff, skin, b);
      pairs += a.edges();
      auto key = [](const NeighborList& l, int i) {
        std::vector<std::pair<int, int>> v;
        for (int e = l.begin[i]; e < l.begin[i + 1]; ++e) v.push_back({l.j[e], l.shift[e]});
        std::sort(v.begin(), v.end());
        return v;
      };
      for (int i = 0; i < n; ++i) {
        const auto x = key(a, i), y = key(b, i);
        std::vector<std::pair<int, int>> diff;
        std::set_symmetric_difference(x.begin(), x.end(), y.begin(), y.end(), std::back_inserter(diff));
        for (auto [j, code] : diff) {
          double sh[3], r2 = 0;
          shift_vector(s, code, sh);
          for (int d = 0; d < 3; ++d) r2 += std::pow(s.pos[3 * j + d] + sh[d] - s.pos[3 * i + d], 2);
          (std::abs(std::sqrt(r2) - (kCutoff + skin)) < 1e-5 ? border : wrong)++;
        }
      }
    }
    char m[128];
    std::snprintf(m, sizeof m, "総当たりと同じ対の集合 (%ld 対, 境界の丸め %d 件)", pairs, border);
    check(wrong == 0, m, wrong, 0);
    {
      System s;  // 13 原子が 800 A に散った系。マスの数が体積に比例すると、ここで何十 ms もかかる
      for (int i = 0; i < 13; ++i) s.z.push_back(0), s.pos.insert(s.pos.end(), {800 * U(rng), 800 * U(rng), 800 * U(rng)});
      NeighborList nl;
      double best = 1e300;
      for (int r = 0; r < 20; ++r) {
        const double t0 = now_us();
        build_cells(s, kCutoff, 0.5, nl);
        best = std::min(best, now_us() - t0);
      }
      check(best < 200, "まばらな系でもすぐ終わる [us]", best, 200);
    }
    for (const Case& c : cases)
      df = std::max(df, max_diff(run(*en[int(Kernel::TableF64)], c.s, true, 0, one).f, run(*en[int(Kernel::TableF64)], c.s, false, 0.6, one).f));
    check(df < 1e-10, "スキン 0.6 A を足しても力は同じ [eV/A]", df, 1e-10);
  }

  std::printf("\n[4] バッチとレーン数\n");
  for (Kernel k : {Kernel::SimdF32, Kernel::TableF32, Kernel::TableF64}) {
    std::vector<System> sys;
    std::vector<NeighborList> nl(cases.size() * 3);
    std::vector<Out> single, batched;
    for (int r = 0; r < 3; ++r)
      for (const Case& c : cases) sys.push_back(c.s);
    std::vector<EvalItem> it(sys.size());
    for (std::size_t i = 0; i < sys.size(); ++i) {
      wrap(sys[i]);
      build_cells(sys[i], kCutoff, 0.5, nl[i]);
      single.push_back({0, std::vector<double>(3 * sys[i].size())});
      EvalItem e{&sys[i], &nl[i], single[i].f.data(), 0};
      en[int(k)]->eval(&e, 1, one, nullptr);
      single[i].e = e.energy;
    }
    for (Gang* g : {&one, &four}) {
      batched = single;
      for (auto& b : batched) std::fill(b.f.begin(), b.f.end(), 1e9);
      for (std::size_t i = 0; i < sys.size(); ++i) it[i] = {&sys[i], &nl[i], batched[i].f.data(), 0};
      en[int(k)]->eval(it.data(), static_cast<int>(it.size()), *g, nullptr);
      double d = 0;
      for (std::size_t i = 0; i < sys.size(); ++i) d = std::max({d, max_diff(batched[i].f, single[i].f), std::abs(it[i].energy - single[i].e)});
      char b[128];
      std::snprintf(b, sizeof b, "%-10s 15 系の一括 = 個別 (レーン %d)", kKernelId[int(k)], g->lanes());
      check(d == 0, b, d, 0);
    }
  }

  {
    // 元素も大きさも違うバッチを同じエンジンで交互に評価する。
    // レーン間の同期が足りないと、ほかのレーンがまだ書いていない (前のバッチの) 値を読んでしまい、ここで食い違う。
    std::vector<std::vector<System>> sets(2);
    std::vector<std::vector<NeighborList>> nls(2);
    std::vector<std::vector<Out>> want(2);
    for (int t = 0; t < 2; ++t) {
      for (int k = 0; k < 24; ++k) {
        System s = cases[(k * (t + 1)) % cases.size()].s;
        for (auto& z : s.z) z = static_cast<uint8_t>((z + 1 + 3 * t + k) % kSpecies);
        wrap(s);
        sets[t].push_back(s);
      }
      nls[t].resize(24);
      for (int k = 0; k < 24; ++k) {
        build_cells(sets[t][k], kCutoff, 0.5, nls[t][k]);
        want[t].push_back({0, std::vector<double>(3 * sets[t][k].size())});
        EvalItem e{&sets[t][k], &nls[t][k], want[t][k].f.data(), 0};
        en[int(Kernel::TableF32)]->eval(&e, 1, one, nullptr);
        want[t][k].e = e.energy;
      }
    }
    int wrong = 0;
    std::vector<std::vector<double>> f(24);
    for (int r = 0; r < 600; ++r) {
      const int t = r & 1;
      std::vector<EvalItem> it(24);
      for (int k = 0; k < 24; ++k) f[k].assign(3 * sets[t][k].size(), 0), it[k] = {&sets[t][k], &nls[t][k], f[k].data(), 0};
      en[int(Kernel::TableF32)]->eval(it.data(), 24, four, nullptr);
      for (int k = 0; k < 24; ++k) wrong += it[k].energy != want[t][k].e || f[k] != want[t][k].f;
    }
    check(wrong == 0, "違うバッチを交互に 600 回評価しても混ざらない (レーン 4)", wrong, 0);
  }

  std::printf("\n[5] 平行移動と折り返し\n");
  {
    double de = 0;
    for (const Case& c : cases) {
      System s = c.s;
      for (std::size_t i = 0; i < s.pos.size(); ++i) s.pos[i] += (i % 3 == 0 ? 3.21 : i % 3 == 1 ? -7.7 : 1.3);
      de = std::max(de, std::abs(run(*en[int(Kernel::RefF64)], s, false, 0.3, one).e - c.e) / c.s.size());
    }
    check(de < 1e-10, "全体をずらしてもエネルギーは同じ [eV/原子]", de, 1e-10);
  }
  std::printf("\n%d 件成功, %d 件失敗\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
