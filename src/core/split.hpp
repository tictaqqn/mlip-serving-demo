// 1 台に載らない大きい系を空間で区画に切り、何台かで同時に計算する。
//
// 区画は、自分の原子と「のりしろ」を持つ。のりしろは、区画の外側にあって自分の原子から見える原子の写し。
// 推論の 4 つのパスは、隣の原子の計算結果を読む直前で切れている (engine.hpp)。だから分割しても式は変わらず、パスの境目で
// 写しの行を持ち主からもらうだけでいい。
//
//   座標をもらう → パス1 → x1 をもらう → パス2 → a1 をもらう → パス3 → a0 をもらう → パス4
//
// どの原子もちょうど 1 台が 1 度だけ計算する。近傍を足す順番も分け方によらないように並べるので、何台に分けても力は
// 1 ビットも変わらない。パス 1〜3 は、隣の区画が結果を待っている境目の原子から先に計算する。その行は、残りの原子を計算して
// いるあいだに送れる (この CPU 版では、できたことだけを先に知らせる。写すのは、受け取る側のパスが終わってから)。
//
// Halo::Thick は比べるための別のやり方。のりしろをカットオフの 2 倍 (メッセージパッシングの段数ぶん) に広げ、途中では
// 何も受け渡さない。その代わり、写しの分のパス 1、3、4 も自分で計算し、最後に写しにかかる力を持ち主へ返す。
#pragma once
#include <functional>
#include <limits>
#include <memory>
#include <tuple>

#include "engine.hpp"

namespace mlip {

enum class Halo : int { Swap = 0, Thick = 1 };   // パスの境目で特徴をもらう / 厚く持って自分で計算する
enum class Cut : int { Work = 0, Volume = 1 };   // 計算量で等分する / 体積で等分する

struct Zone {
  struct Part {
    int zone, begin, end;  // 写し [begin, end) の持ち主
  };
  System sys;              // 自分の原子 [0, own) と写し [own, n)。切った軸の周期像は、ずらした写しとして持つ
  NeighborList nl;
  int own = 0;
  int early = 0;           // 自分の原子のうち、切り口の近くにいて、ほかの区画が借りにくるかもしれないもの (実際に借りられるのは
                           // 7〜8 割)。先頭に集めてある
  int inner = 0;           // 自分の原子 + そこから見える写し (Thick でパス 1 と 3 を計算する範囲)
  std::vector<int> id;     // 全体での番号
  std::vector<int> row;    // 写しごとに、持ち主の区画での番号 [n - own]
  std::vector<double> shift;             // 写しごとの、周期像のずれ [3 (n - own)]
  std::vector<Part> from;
  std::vector<double> force, energy;
  std::array<double, 3> lo{}, hi{};      // 自分の原子を囲む箱
  std::array<bool, 3> cut{};             // この軸で切られているか
  int copies() const { return sys.size() - own; }
};

class Split {
 public:
  explicit Split(int zones, Halo halo = Halo::Swap, Cut cut = Cut::Work, double skin = 0.5) : halo_(halo), cut_(cut), skin_(skin), zone_(std::max(1, zones)) {}

  int zones() const { return static_cast<int>(zone_.size()); }
  const Zone& zone(int k) const { return zone_[k]; }
  Halo halo() const { return halo_; }
  int owner(int atom) const { return owner_[atom]; }
  int cuts() const { return cuts_; }
  const std::vector<double>& reference() const { return ref_; }  // 最後に切ったときの座標
  // 区画 k の仕事の量。辺の数で表す
  double load(int k) const { return zone_[k].nl.begin[zone_[k].own] + kPerAtom * zone_[k].own; }
  // 辺が一番多い区画の、辺の数
  int most_edges() const {
    int m = 0;
    for (const Zone& z : zone_) m = std::max(m, z.nl.edges());
    return m;
  }

  // ---- 切る。どれかの原子が余白の半分より動いたら、切り直す
  bool stale(const System& s) const {
    if (ref_.size() != s.pos.size() || box_ != s.box || periodic_ != s.periodic) return true;
    double worst = 0;
    for (std::size_t i = 0; i < ref_.size(); i += 3) {
      const double x = s.pos[i] - ref_[i], y = s.pos[i + 1] - ref_[i + 1], z = s.pos[i + 2] - ref_[i + 2];
      worst = std::max(worst, x * x + y * y + z * z);
    }
    return worst >= 0.25 * skin_ * skin_;
  }
  // 切る回数。計算量で切るには近傍の数が要り、それを数えられるのは切ったあとなので、初めての系だけ 2 度切る
  int rounds(const System& s) const { return cut_ == Cut::Work && work_.size() != s.z.size() ? 2 : 1; }

  // 座標を箱の中へ折り返し、どの区画がどの原子を受け持つかを決める
  void divide(System& s) {
    wrap(s);
    const int n = s.size();
    if (work_.size() != s.z.size()) work_.clear();
    ref_ = s.pos, box_ = s.box, periodic_ = s.periodic;
    owner_.resize(n), local_.resize(n), order_.resize(n);
    for (int i = 0; i < n; ++i) order_[i] = i;
    std::array<double, 3> lo, hi;
    bound(s, order_.data(), order_.data() + n, {}, lo, hi);
    bisect(s, order_.data(), order_.data() + n, 0, zones(), lo, hi, {});
    ++cuts_;
  }

  // 区画 k の写しと近傍リストを作る。区画ごとに独立なので、並列に呼んでいい
  void build(const System& s, int k) {
    Zone& z = zone_[k];
    const double reach = kCutoff + skin_ + (halo_ == Halo::Thick ? kCutoff : 0);

    // 写しの候補: 自分の原子を囲む箱から reach 以内の原子
    z.id.resize(z.own), z.shift.clear();
    const int n = z.own ? s.size() : 0;
    for (int j = 0; j < n; ++j) {
      double at[3][8], gap[3][8];  // 軸ごとの、届きうる像のずれと、箱までの距離の 2 乗
      int m[3] = {};
      for (int d = 0; d < 3; ++d) {
        const double x = s.pos[3 * j + d], L = s.box[d];
        const bool whole = s.periodic[d] && !z.cut[d];  // 切っていない周期軸は、区画も周期的なままにする
        const int far = s.periodic[d] && z.cut[d] ? static_cast<int>(std::ceil(reach / L)) : 0;
        for (int a = -far; a <= far; ++a)
          if (const double y = x + a * L, g = whole ? 0 : std::max({z.lo[d] - y, y - z.hi[d], 0.0}); g < reach) at[d][m[d]] = a * L, gap[d][m[d]++] = g * g;
        if (!m[d]) break;
      }
      for (int a = 0; a < m[0]; ++a)
        for (int b = 0; b < m[1]; ++b)
          for (int c = 0; c < m[2]; ++c) {
            const bool self = owner_[j] == k && at[0][a] == 0 && at[1][b] == 0 && at[2][c] == 0;
            if (!self && gap[0][a] + gap[1][b] + gap[2][c] < reach * reach) z.id.push_back(j), z.shift.insert(z.shift.end(), {at[0][a], at[1][b], at[2][c]});
          }
    }
    for (int d = 0; d < 3; ++d) z.sys.periodic[d] = s.periodic[d] && !z.cut[d], z.sys.box[d] = z.sys.periodic[d] ? s.box[d] : 0;
    move(s, k);
    build_cells(z.sys, kCutoff, skin_, z.nl, halo_ == Halo::Swap ? z.own : -1);
    trim(z);
    move(s, k);
    z.force.resize(z.sys.pos.size()), z.energy.resize(z.id.size());
    if (halo_ == Halo::Swap) arrange(z, s);
  }
  // 数えた近傍の数を、次に切るときの重みにする。build が全区画ぶん終わってから呼ぶ
  void count() {
    work_.resize(owner_.size());
    for (const Zone& z : zone_)
      for (int i = 0; i < z.own; ++i) work_[z.id[i]] = static_cast<float>(z.nl.begin[i + 1] - z.nl.begin[i]) + kPerAtom;
  }

  // ---- 計算する
  // 区画 k に元素と座標を配る。写しには、持ち主の座標をずらして入れる
  void move(const System& s, int k) {
    Zone& z = zone_[k];
    z.sys.z.resize(z.id.size()), z.sys.pos.resize(3 * z.id.size());
    for (int i = 0; i < z.sys.size(); ++i) z.sys.z[i] = s.z[z.id[i]];  // 座標はそのままで、元素だけを入れ替えることもある
    for (int i = 0; i < z.own; ++i) std::copy_n(&s.pos[3 * std::size_t(z.id[i])], 3, &z.sys.pos[3 * std::size_t(i)]);
    for (int i = z.own; i < z.sys.size(); ++i)
      for (int d = 0; d < 3; ++d) z.sys.pos[3 * std::size_t(i) + d] = s.pos[3 * std::size_t(z.id[i]) + d] + z.shift[3 * std::size_t(i - z.own) + d];
  }
  EvalItem item(int k) {
    Zone& z = zone_[k];
    EvalItem it{&z.sys, &z.nl, z.force.data(), 0};
    const int n = z.sys.size(), o = z.own;
    const int upto[2][4] = {{o, o, o, o}, {z.inner, o, z.inner, n}};
    std::copy_n(upto[static_cast<int>(halo_)], 4, it.upto);
    it.early = z.early;
    it.atom_energy = z.energy.data();
    return it;
  }
  // 区画 k の写しのうち part 番目のまとまりに、持ち主の行を写す。mine と theirs は、それぞれの区画の先頭の行
  void pull(int k, int part, char* mine, const char* theirs, std::size_t bytes) const {
    const Zone& z = zone_[k];
    const Zone::Part& p = z.from[part];
    for (int i = p.begin; i < p.end; ++i) std::memcpy(mine + i * bytes, theirs + z.row[i - z.own] * bytes, bytes);
  }
  // 区画 k の原子の力とエネルギーを、全体の配列に書く。Thick では、ほかの区画が計算した「写しにかかる力」もここで足す
  void collect(int k, double* force, double* energy) const {
    const Zone& z = zone_[k];
    for (int i = 0; i < z.own; ++i) {
      std::copy_n(&z.force[3 * std::size_t(i)], 3, force + 3 * std::size_t(z.id[i]));
      energy[z.id[i]] = z.energy[i];
    }
    if (halo_ == Halo::Swap) return;
    for (const Zone& q : zone_)
      for (const Zone::Part& p : q.from)
        for (int i = p.begin; p.zone == k && i < p.end; ++i)
          for (int d = 0; d < 3; ++d) force[3 * std::size_t(q.id[i]) + d] += q.force[3 * std::size_t(i) + d];
  }

  // 1 スレッドで全区画を計算する (ブラウザ版と検証用)。区画をバッチの 1 件ずつとして並べるので、パスの足並みはそろっている
  double eval(Engine& engine, System& s, double* force) {
    if (stale(s)) {
      for (int r = rounds(s); r > 0; --r) {
        divide(s);
        for (int k = 0; k < zones(); ++k) build(s, k);
        count();
      }
    } else {
      for (int k = 0; k < zones(); ++k) move(s, k);
    }
    std::vector<EvalItem> items;
    std::vector<std::size_t> first{0};
    for (int k = 0; k < zones(); ++k) items.push_back(item(k)), first.push_back(first.back() + zone_[k].sys.size());
    const Swap swap = [&](int, bool ready, char* rows, std::size_t bytes) {
      for (int k = 0; k < zones() && !ready; ++k)
        for (std::size_t p = 0; p < zone_[k].from.size(); ++p) pull(k, static_cast<int>(p), rows + first[k] * bytes, rows + first[zone_[k].from[p].zone] * bytes, bytes);
    };
    Gang one(1);
    engine.eval(items.data(), zones(), one, nullptr, halo_ == Halo::Swap ? &swap : nullptr);
    energy_.resize(s.size());
    for (int k = 0; k < zones(); ++k) collect(k, force, energy_.data());
    return total();
  }
  // 原子ごとのエネルギーを全体の番号の順に足す。区画ごとに足してから合わせると、分け方で最後の桁が変わる
  double total() const {
    double e = 0;
    for (double x : energy_) e += x;
    return e;
  }
  std::vector<double>& energy() { return energy_; }

 private:
  static constexpr float kPerAtom = 12;  // 近傍の数によらない仕事 (更新と読み出し) は、辺 12〜16 本ぶん (bench_split で測った)

  // 原子を囲む箱。切っていない周期軸は、箱の端から端まで
  static void bound(const System& s, const int* a, const int* b, const std::array<bool, 3>& cut, std::array<double, 3>& lo, std::array<double, 3>& hi) {
    for (int d = 0; d < 3; ++d) {
      lo[d] = 0, hi[d] = s.periodic[d] ? s.box[d] : 0;
      if (a == b || (s.periodic[d] && !cut[d])) continue;
      lo[d] = 1e300, hi[d] = -1e300;
      for (const int* p = a; p != b; ++p) lo[d] = std::min(lo[d], s.pos[3 * std::size_t(*p) + d]), hi[d] = std::max(hi[d], s.pos[3 * std::size_t(*p) + d]);
    }
  }

  // 原子 [a, b) を区画 [z0, z1) に割り当てる。一番長い辺で 2 つに切ることを繰り返す
  void bisect(const System& s, int* a, int* b, int z0, int z1, std::array<double, 3> lo, std::array<double, 3> hi, std::array<bool, 3> cut) {
    if (z1 - z0 == 1) {
      Zone& z = zone_[z0];
      bound(s, a, b, cut, z.lo, z.hi);
      // 切り口からカットオフ + 余白より遠い原子は、どの区画の写しにもならない
      const int* const m = halo_ == Halo::Thick ? a : std::stable_partition(a, b, [&](int i) {
        for (int d = 0; d < 3; ++d)
          if (const double x = s.pos[3 * std::size_t(i) + d]; cut[d] && std::min(x - z.lo[d], z.hi[d] - x) < kCutoff + skin_) return true;
        return false;
      });
      z.id.assign(a, b), z.own = static_cast<int>(b - a), z.early = static_cast<int>(m - a), z.cut = cut;
      for (int i = 0; i < z.own; ++i) owner_[a[i]] = z0, local_[a[i]] = i;
      return;
    }
    if (cut_ == Cut::Work) bound(s, a, b, cut, lo, hi);  // 真空しかない所は切っても意味がないので、原子のいる範囲だけを見る
    int d = 0;
    for (int e = 1; e < 3; ++e)
      if (hi[e] - lo[e] > 1.001 * (hi[d] - lo[d])) d = e;
    const int zm = (z0 + z1) / 2;
    const double share = static_cast<double>(zm - z0) / (z1 - z0), width = hi[d] - lo[d];
    double x = lo[d] + share * width;
    if (cut_ == Cut::Work && width > 0) {
      constexpr int kBins = 4096;
      std::vector<double> bin(kBins + 1, 0.0);
      double sum = 0;
      for (const int* p = a; p != b; ++p) {
        const double w = work_.empty() ? 1 : work_[*p];
        bin[std::clamp(static_cast<int>((s.pos[3 * std::size_t(*p) + d] - lo[d]) / width * kBins), 0, kBins - 1)] += w;
        sum += w;
      }
      double left = 0;
      int k = 0;
      while (k < kBins && left + bin[k] / 2 < share * sum) left += bin[k++];
      x = lo[d] + width * k / kBins;
    }
    int* const m = std::stable_partition(a, b, [&](int i) { return s.pos[3 * std::size_t(i) + d] < x; });
    cut[d] = true;
    std::array<double, 3> mid = hi, from = lo;
    mid[d] = from[d] = x;
    bisect(s, a, m, z0, zm, lo, mid, cut);
    bisect(s, m, b, zm, z1, from, hi, cut);
  }

  // 近傍を (全体での番号, 周期像) の順に並べる。足す順番が分け方によらなくなるので、丸めも含めて同じ力になる
  static void arrange(Zone& z, const System& s) {
    std::vector<std::pair<int64_t, std::pair<int, uint8_t>>> list;
    for (int i = 0; i < z.own; ++i) {
      const int b = z.nl.begin[i], e = z.nl.begin[i + 1];
      list.clear();
      for (int q = b; q < e; ++q) {
        const int j = z.nl.j[q];
        int64_t code = z.nl.shift[q];
        for (int d = 0, unit = 9; d < 3 && j >= z.own; ++d, unit /= 3)
          if (const double a = z.shift[3 * std::size_t(j - z.own) + d]; a != 0) code += unit * std::lround(a / s.box[d]);
        list.push_back({int64_t(z.id[j]) * 1024 + code, {j, z.nl.shift[q]}});
      }
      std::sort(list.begin(), list.end());
      for (int q = b; q < e; ++q) std::tie(z.nl.j[q], z.nl.shift[q]) = list[q - b].second;
    }
  }
  // 箱の近くにいても、自分の原子からは見えない写しがある (結晶では 3 割)。辺でつながった写しだけを残し、持ち主ごとにまとめる。
  // Thick では、残した写しから見える 2 列目も要る。2 列目どうしの対は、力に寄与しないので捨てる
  void trim(Zone& z) {
    NeighborList& l = z.nl;
    const int all = z.sys.size(), last = halo_ == Halo::Thick ? 2 : 1;
    std::vector<int> ring(all, last + 1), order(z.own), to(all, -1);  // 何列目か (自分の原子は 0)、残す原子、新しい番号
    for (int i = 0; i < z.own; ++i) ring[i] = 0, order[i] = i;
    for (int r = 0; r < last; ++r)
      for (int i = 0; i < all; ++i)
        for (int e = l.begin[i]; ring[i] == r && e < l.begin[i + 1]; ++e) ring[l.j[e]] = std::min(ring[l.j[e]], r + 1);
    for (int i = z.own; i < all; ++i)
      if (ring[i] <= last) order.push_back(i);
    const std::vector<int> id = z.id;
    const std::vector<double> shift = z.shift;
    const auto group = [&](int i) { return std::pair(ring[i], owner_[id[i]]); };
    std::stable_sort(order.begin() + z.own, order.end(), [&](int a, int b) { return group(a) < group(b); });

    const int n = static_cast<int>(order.size());
    z.id.resize(n), z.row.resize(n - z.own), z.shift.resize(3 * std::size_t(n - z.own)), z.from.clear();
    z.inner = z.own;
    for (int i = 0; i < n; ++i) to[order[i]] = i;
    for (int i = z.own; i < n; ++i) {
      const int o = order[i], c = i - z.own;
      if (!c || group(o) != group(order[i - 1])) z.from.push_back({owner_[id[o]], i, i});
      ++z.from.back().end, z.inner += ring[o] == 1;
      z.id[i] = id[o], z.row[c] = local_[id[o]];
      std::copy_n(&shift[3 * std::size_t(o - z.own)], 3, &z.shift[3 * std::size_t(c)]);
    }

    const std::vector<int> begin = l.begin, j(l.j.begin() + begin[z.own], l.j.begin() + begin[all]);
    const std::vector<uint8_t> image(l.shift.begin() + begin[z.own], l.shift.begin() + begin[all]);
    int m = begin[z.own];
    for (int e = 0; e < m; ++e) l.j[e] = to[l.j[e]];
    l.begin.resize(n + 1);
    for (int i = z.own; i < n; ++i) {
      l.begin[i] = m;
      for (int e = begin[order[i]] - begin[z.own]; e < begin[order[i] + 1] - begin[z.own]; ++e)
        if (const int k = to[j[e]]; k >= 0 && (i < z.inner || k < z.inner)) l.j[m] = k, l.shift[m++] = image[e];
    }
    l.begin[n] = m, l.used = m;
  }

  Halo halo_;
  Cut cut_;
  double skin_;
  std::vector<Zone> zone_;
  std::vector<int> owner_, local_, order_;  // 原子ごとの、受け持つ区画と、その中での番号
  std::vector<float> work_;                 // 原子ごとの計算量の見積もり
  std::vector<double> ref_, energy_;        // 切ったときの座標、原子ごとのエネルギー
  std::array<double, 3> box_{};
  std::array<bool, 3> periodic_{};
  int cuts_ = 0;
};

#ifndef MLIP_NO_THREADS
// 1 区画を 1 デバイスが受け持ち、同時に計算する。デバイスごとに 1 本のスレッドが、自分の番号と自分のエンジンで part を呼ぶ
class SplitTeam {
 public:
  struct Clock {
    double compute = 0, copy = 0, wait = 0, build = 0;  // 累計 [us]
  };
  explicit SplitTeam(int devices) : clock(devices), fence_(devices), port_(devices) {}
  int devices() const { return static_cast<int>(clock.size()); }

  // デバイス d の分担。全員が同じ系を渡して呼び、全員が終わったところで戻る。
  // 辺が limit 本を超える区画があれば、メモリを使い切る前に全員がやめて false を返す
  bool part(int d, Split& plan, Engine& engine, Gang& gang, System& s, double* force, int limit = std::numeric_limits<int>::max()) {
    Clock& c = clock[d];
    double t = now_us();
    const auto lap = [&](double& into) {
      const double u = now_us();
      into += u - t, t = u;
    };
    if (d == 0) rounds_ = plan.stale(s) ? plan.rounds(s) : 0, plan.energy().resize(s.size());
    fence_.wait(), lap(c.wait);
    if (!rounds_) plan.move(s, d), lap(c.copy);
    for (int r = 0; r < rounds_; ++r) {
      if (d == 0) plan.divide(s);
      fence_.wait();
      plan.build(s, d);
      fence_.wait();
      if (d == 0) plan.count();
      lap(c.build);
    }
    if (plan.most_edges() > limit) return false;

    const Swap swap = [&](int pass, bool ready, char* rows, std::size_t bytes) {
      const uint64_t now = 3 * turn_ + pass + 1;
      if (ready) {
        port_[d].rows[pass] = rows;
        port_[d].done.store(now, std::memory_order_release);
        return;
      }
      lap(c.compute);
      const Zone& z = plan.zone(d);
      for (std::size_t p = 0; p < z.from.size(); ++p) {
        const Port& from = port_[z.from[p].zone];
        if (from.done.load(std::memory_order_acquire) < now) {
          spin_until([&] { return from.done.load(std::memory_order_acquire) >= now; });
          lap(c.wait);
        }
        plan.pull(d, static_cast<int>(p), rows, from.rows[pass], bytes);
        lap(c.copy);
      }
    };
    EvalItem it = plan.item(d);
    engine.eval(&it, 1, gang, nullptr, plan.halo() == Halo::Swap ? &swap : nullptr);
    lap(c.compute);
    if (plan.halo() == Halo::Thick) fence_.wait(), lap(c.wait);
    plan.collect(d, force, plan.energy().data());
    lap(c.copy);
    fence_.wait();
    if (d == 0) energy = plan.total(), ++turn_;
    fence_.wait();
    lap(c.wait);
    return true;
  }

  // 全員がそろうまで待つ
  void sync() { fence_.wait(); }

  std::vector<Clock> clock;
  double energy = 0;  // 直近の計算のエネルギー

 private:
  // デバイスどうしの受け渡し口。done は、境目の原子を計算し終えたパスの通し番号
  struct alignas(64) Port {
    std::atomic<uint64_t> done{0};
    const char* rows[3] = {};
  };
  Barrier fence_;
  std::vector<Port> port_;
  int rounds_ = 0;     // この回に切り直す回数
  uint64_t turn_ = 0;  // 終えた計算の回数
};

// 区画と、デバイスの役をするスレッドとエンジンをひとまとめにしたもの (検証と計測用)
struct SplitRig {
  Split plan;
  SplitTeam team;
  std::vector<std::unique_ptr<Engine>> engine;
  std::vector<std::unique_ptr<Gang>> lanes;  // 1 台のデバイスを何本かのスレッドで動かすとき
  Gang gang;
  SplitRig(const Weights& w, int devices, Halo halo = Halo::Swap, Cut cut = Cut::Work, Kernel kernel = Kernel::TableF32, int threads = 1) : plan(devices, halo, cut), team(devices), gang(devices) {
    for (int d = 0; d < devices; ++d) engine.push_back(make_engine(kernel, w)), lanes.push_back(std::make_unique<Gang>(threads));
  }
  double eval(System& s, double* force) {
    gang.run([&](int d) { team.part(d, plan, *engine[d], *lanes[d], s, force); });
    return team.energy;
  }
};
#endif

}  // namespace mlip
