// 空間分割 (split.hpp) の検証。
//  1. でたらめな系をでたらめに分け、動かしたり入れ替えたりしながら、総当たりの近傍で計算した答えと比べる
//  2. MD: 切り直しをはさんでも、軌跡が台数によらないか
//  3. 偏った系で、計算量で切ると仕事がそろうか
//  4. 端の場合: 原子より多い台数、1 原子、空
// 使い方: test_split model のフォルダ [1 で試す系の数]
#include <cstdlib>

#include "../core/io.hpp"
#include "../core/md.hpp"
#include "../core/split.hpp"
#include "../core/structures.hpp"
#include "../serve/workload.hpp"
#include "cases.hpp"

using namespace mlip;

static std::mt19937 rng(17);
static double uniform(double a, double b) { return std::uniform_real_distribution<double>(a, b)(rng); }
static int below(int n) { return static_cast<int>(rng() % static_cast<unsigned>(n)); }
static System landing(int cells, int layers, int ball) { return deposit(cells, layers, ball, 1, 5); }  // 銅の表面に金の粒子

// n 原子をばらまく。2.4 A より近づけない
static System scattered(int n) {
  System s;
  for (int d = 0; d < 3; ++d) s.periodic[d] = below(4) != 0, s.box[d] = 5.5 + (below(2) ? 0.4 : 19.5) * uniform(0, 1);
  for (int tries = 0; s.size() < n; ++tries) {
    if (tries % 500 == 499)
      for (double& b : s.box) b *= 1.1;
    double p[3], r2 = 1e9;
    for (int d = 0; d < 3; ++d) p[d] = uniform(0, s.box[d]);
    for (int i = 0; i < s.size() && r2 > 5.76; ++i) {
      r2 = 0;
      for (int d = 0; d < 3; ++d) {
        double x = p[d] - s.pos[3 * i + d];
        if (s.periodic[d]) x -= s.box[d] * std::nearbyint(x / s.box[d]);
        r2 += x * x;
      }
    }
    if (r2 > 5.76) s.pos.insert(s.pos.end(), p, p + 3), s.z.push_back(0);
  }
  return s;
}
static System any_system() {
  System s;
  if (const int kind = below(6); kind == 0) s = fcc_bulk(2 + below(3), 2 + below(3), 2 + below(4), 3.9);  // 原子の面が切り口にそろう
  else if (kind == 1) s = landing(4, 3, 60);
  else if (kind == 2) s = fcc_ball(150, 4.0);
  else s = scattered(1 + below(220));
  for (auto& z : s.z) z = static_cast<uint8_t>(below(kSpecies));
  return s;
}
// 全原子を同じ距離だけ動かす。向きはでたらめか、系の中心から外向き
static void push(System& s, double by) {
  const bool out = below(3) == 0;
  for (int i = 0; i < s.size(); ++i) {
    double v[3], r = 0;
    for (int d = 0; d < 3; ++d) v[d] = out ? (s.pos[3 * i + d] < s.box[d] / 2 ? -1.0 : 1.0) : uniform(-1, 1), r += v[d] * v[d];
    for (int d = 0; d < 3; ++d) s.pos[3 * i + d] += by * v[d] / std::sqrt(r);
  }
}
// いまの座標でカットオフ以内にある近傍が、どの区画のどの原子にもそろっているか。あわせて、誰も見ない写しや対がないか、写しが
// 「先に計算する原子」だけを指しているかも見る。近傍が欠けていても、カットオフのすぐ内側なら力はほとんど変わらないので、数で確かめる
static long lacking(const Split& p, const NeighborList& truth) {
  long bad = 0;
  for (int k = 0; k < p.zones(); ++k) {
    const Zone& z = p.zone(k);
    std::vector<char> needed(z.sys.size()), listed(z.sys.size());
    for (int e = 0; e < z.nl.begin[z.inner]; ++e) listed[z.nl.j[e]] = 1;
    bad += std::count(listed.begin() + z.own, listed.end(), 0);
    for (int e = z.nl.begin[z.inner]; e < z.nl.edges(); ++e) bad += z.nl.j[e] >= z.inner;
    const auto near = [&](int i, auto&& hit) {
      for (int e = z.nl.begin[i]; e < z.nl.begin[i + 1]; ++e) {
        double sh[3], r2 = 0;
        shift_vector(z.sys, z.nl.shift[e], sh);
        for (int d = 0; d < 3; ++d) r2 += std::pow(z.sys.pos[3 * z.nl.j[e] + d] + sh[d] - z.sys.pos[3 * i + d], 2);
        if (r2 < kCutoff * kCutoff) hit(z.nl.j[e]);
      }
    };
    for (int i = 0; i < z.sys.size(); ++i) {
      if (i >= z.own && !needed[i]) continue;  // Thick では、自分の原子から見える写しについても、その近傍が全部要る
      int n = 0;
      near(i, [&](int j) { ++n, needed[j] = needed[j] || (i < z.own && p.halo() == Halo::Thick); });
      bad += n != truth.begin[z.id[i] + 1] - truth.begin[z.id[i]];
    }
    for (const Zone::Part& q : z.from)
      for (int i = q.begin; i < q.end && p.halo() == Halo::Swap; ++i) bad += z.row[i - z.own] >= p.zone(q.zone).early;
  }
  return bad;
}

int main(int argc, char** argv) {
  static Weights w;
  const std::string dir = argc > 1 ? argv[1] : "model";
  if (!load_weights(dir + "/weights.bin", w)) return 1;
  auto f32 = make_engine(Kernel::TableF32, w), f64 = make_engine(Kernel::TableF64, w);
  Gang one(1);
  char m[400];

  const char* kEvent[] = {"初めての系", "余白いっぱいまで動く", "余白を越えて動く", "元素だけ変わる", "箱が変わる", "周期の有無だけ変わる", "別の系になる"};
  long wrong[2][7] = {}, lack = 0, runs = 0;
  double most = 0;
  const int systems = argc > 2 ? std::atoi(argv[2]) : 250;
  for (int t = 0; t < systems; ++t) {
    System s = any_system();
    const int zones = 1 + below(12);
    const bool thick = below(2), threads = below(2);
    const Halo halo = thick ? Halo::Thick : Halo::Swap;
    const Cut cut = below(2) ? Cut::Work : Cut::Volume;
    const Kernel kernel = thick ? Kernel::TableF64 : Kernel::TableF32;
    SplitRig rig(w, threads ? zones : 1, halo, cut, kernel, 1 + below(2));  // 1 台に 1〜2 スレッドか、1 スレッドで全区画か
    Split alone(zones, halo, cut);
    for (int event = 0; event < 7; ++event) {
      if (event == 1) push(s, 0.2499);
      if (event == 2) push(s, 0.2);  // 切ったときからの動きは、余白の半分 (0.25 A) は越えるが、余白 (0.5 A) は越えない
      if (event == 3)
        for (auto& z : s.z) z = static_cast<uint8_t>((z + 1 + below(kSpecies - 1)) % kSpecies);
      if (event == 4)
        for (int d = 0; d < 3; ++d) s.box[d] *= 1.01 + 0.01 * d;
      if (event == 5)
        if (const int d = below(3); s.box[d] > 0) s.periodic[d] ^= true;
      if (event == 6) {  // 原子の数は同じままにして、数だけでは見分けられないようにする
        const std::vector<uint8_t> z = s.z;
        s = scattered(s.size()), s.z = z;
      }
      std::vector<double> f(s.pos.size(), 1e9), g(s.pos.size());
      const double e = threads ? rig.eval(s, f.data()) : alone.eval(*rig.engine[0], s, f.data());
      NeighborList nl;
      build_brute(s, kCutoff, 0, nl);  // 基準: 分割の仕組みを通さない計算
      EvalItem it{&s, &nl, g.data(), 0};
      (thick ? *f64 : *f32).eval(&it, 1, one, nullptr);
      if (!std::isfinite(it.energy)) continue;  // 動かしたら重なってしまった
      ++runs, lack += lacking(threads ? rig.plan : alone, nl);
      if (!thick) {
        wrong[0][event] += e != it.energy || f != g;
        continue;
      }
      double top = 1;
      for (double x : g) top = std::max(top, std::abs(x));
      const double off = std::max(max_diff(f, g) / top, std::abs(e - it.energy) / std::max(1.0, std::abs(it.energy)));
      most = std::max(most, off), wrong[1][event] += !(off < 1e-11);
    }
  }
  std::printf("\n[1] 総当たりの計算との比較 (%d 系 x 7 通り。1〜12 台、うち %ld 回で比べられた)\n", systems, runs);
  for (int h = 0; h < 2; ++h) {
    long sum = 0;
    std::string where;
    for (int k = 0; k < 7; ++k)
      if (wrong[h][k]) sum += wrong[h][k], where += std::string(" ") + kEvent[k] + " " + std::to_string(wrong[h][k]);
    if (h == 0) std::snprintf(m, sizeof m, "力とエネルギーが 1 ビットも違わない (FP32)%s", where.c_str());
    else std::snprintf(m, sizeof m, "のりしろを厚く持つ方式も同じ答え (FP64、相対誤差 %.0e)%s", most, where.c_str());
    check(sum == 0, m, static_cast<double>(sum), 0);
  }
  check(lack == 0, "どの区画にも要る写しがそろい、要らない写しはない", static_cast<double>(lack), 0);

  // 粒子が表面に落ちてなじむ MD。途中で何度も切り直しが入り、原子が区画をまたぐ
  std::printf("\n[2] MD\n");
  const int steps = 400;
  std::vector<std::vector<double>> track;
  std::vector<double> energy;
  int cuts = 0, moved = 0;
  for (int zones : {1, 2, 4}) {
    MdSession md;
    md.s = landing(6, 4, 200);
    md.temperature = 900, md.gamma = 0.002;
    md.init_velocities(3);
    SplitRig team(w, zones);
    std::vector<int> who;
    for (int k = 0; k <= steps; ++k) {
      md.begin_step();
      const double e = team.eval(md.s, md.f.data());
      md.end_step(e);
      if (zones == 4 && k == 0)
        for (int i = 0; i < md.s.size(); ++i) who.push_back(team.plan.owner(i));
    }
    if (zones == 4) {
      cuts = team.plan.cuts();
      for (int i = 0; i < md.s.size(); ++i) moved += team.plan.owner(i) != who[i];
    }
    track.push_back(md.s.pos), track.push_back(md.v), energy.push_back(md.energy);
  }
  const bool same = track[2] == track[0] && track[4] == track[0] && track[3] == track[1] && track[5] == track[1] && energy[1] == energy[0] && energy[2] == energy[0];
  std::snprintf(m, sizeof m, "%d 歩後の座標と速度が、1, 2, 4 台で 1 ビットも違わない", steps);
  check(same, m, 0, 0);
  std::snprintf(m, sizeof m, "その間に %d 回切り直し、%d 原子が受け持ちを移った", cuts, moved);
  check(cuts > 5 && cuts < steps / 5 && moved > 0, m);

  std::printf("\n[3] 仕事の偏り\n");
  double worst[2] = {}, border = 0;
  for (int c = 0; c < 2; ++c)
    for (int zones : {2, 3, 4, 8}) {
      Split plan(zones, Halo::Swap, static_cast<Cut>(c));
      System s = landing(14, 5, 1500);
      for (double& x : s.pos) x += std::normal_distribution<double>(0, 0.1)(rng);  // 熱で揺れていないと、原子の面が切り口にそろい、面ごとにしか分けられない
      std::vector<double> f(s.pos.size());
      plan.eval(*f32, s, f.data());
      double sum = 0, top = 0;
      for (int k = 0; k < zones; ++k) sum += plan.load(k), top = std::max(top, plan.load(k));
      worst[c] = std::max(worst[c], top / (sum / zones));
      if (zones == 2) border = double(plan.zone(0).early + plan.zone(1).early) / s.size();
    }
  std::snprintf(m, sizeof m, "計算量で切ると、一番忙しい台の仕事 / 平均 (体積で切ると %.2f)", worst[1]);
  check(worst[0] < 1.05 && worst[1] > 1.5, m, worst[0], 1.05);
  check(border < 0.6, "2 台なら、先に計算する境目の原子は全体の半分ほど", border, 0.6);

  std::printf("\n[4] 端の場合\n");
  System lone, none, pair;
  lone.z = {5}, lone.pos = {1, 2, 3};
  pair.z = {4, 4}, pair.pos = {0, 0, 0, 2.7, 0, 0};
  double f1[6] = {1, 1, 1};
  bool fine = true;
  for (int zones : {1, 3, 8})
    for (Halo halo : {Halo::Swap, Halo::Thick}) {
      SplitRig team(w, zones, halo);
      fine &= std::abs(team.eval(lone, f1)) < 1e-6 && f1[0] == 0 && f1[1] == 0 && f1[2] == 0;
      fine &= team.eval(none, f1) == 0;
      const double e = team.eval(pair, f1);
      double f2[6];
      fine &= std::abs(e - Split(1).eval(*f32, pair, f2)) < 1e-5 && std::abs(f1[0] - f2[0]) < 1e-5 && std::abs(f1[0] + f1[3]) < 1e-5;
    }
  check(fine, "1 原子、空、2 原子を、1, 3, 8 台で順に計算できる");
  System touching = pair;
  touching.pos[3] = 0.5;
  check(std::isnan(Split(2).eval(*f32, touching, f1)), "重なった原子には NaN を返す");

  System s = landing(4, 3, 60);
  SplitRig rig(w, 3);
  std::vector<double> f(s.pos.size()), g(s.pos.size());
  rig.eval(s, f.data());
  const int limit0 = rig.plan.most_edges();
  bool together = true, uneven = false;
  for (int d = 0; d < 3; ++d) uneven |= rig.plan.zone(d).nl.edges() < limit0;
  for (int limit : {limit0 - 1, limit0, limit0 - 1, limit0}) {
    std::array<bool, 3> did;
    rig.gang.run([&](int d) { did[d] = rig.team.part(d, rig.plan, *rig.engine[d], *rig.lanes[d], s, g.data(), limit); });
    for (bool x : did) together &= x == (limit == limit0);
  }
  check(uneven && together && f == g, "1 区画でも辺の上限を超えたら全員がやめ、次の計算にはまた全員がそろう");

  std::printf("\n%d 件成功, %d 件失敗\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
