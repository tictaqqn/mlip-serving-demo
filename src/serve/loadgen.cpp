// 負荷生成。大勢の研究者が、それぞれ別の系の MD を同時に回している状況を作る。
//
// 1 人 = 1 スレッド = 1 接続。応答が返るまで次の依頼を出さない (閉ループ) ので、サーバが遅ければ依頼も減る。
//   step      積分は手元で行い、力だけを毎ステップ問い合わせる (begin_step → /v1/predict → end_step)
//   resident  MD のループごとサーバに任せ、chunk ステップ進んだ結果を受け取る (/v1/md)
//
//   build/loadgen --port 8080 --clients 32 --mix mixed --seconds 10
#include <unistd.h>

#include <atomic>
#include <csignal>
#include <thread>

#include "http.hpp"
#include "wire.hpp"
#include "workload.hpp"

using namespace mlip;

namespace {

constexpr const char* kMixId[] = {"mixed", "small", "large"};

struct Options {
  std::string host = "127.0.0.1", json;
  int port = 0, clients = 32, chunk = 50, huge = 0;
  Mix mix = Mix::Mixed;
  double seconds = 10, warmup = 2;
  double gap_ms = 0;  // 応答を受けてから次を頼むまでの間隔。遠くから使うときの通信の往復をまねる
  bool binary = true, resident = false;
};

// 待ち時間の分布。1% 刻みの対数の目盛りで数えるので、画面のデモで何日回し続けてもメモリは増えない。
struct Histogram {
  static constexpr double kLow = 1e-3, kStep = 1.01;  // [ms]
  std::vector<long> bin = std::vector<long>(2200);    // 1 us から 50 分まで
  long count = 0;

  void add(double ms) {
    const double k = std::log(std::max(ms, kLow) / kLow) / std::log(kStep);
    ++bin[std::min(bin.size() - 1, static_cast<std::size_t>(k))], ++count;
  }
  void add(const Histogram& o) {
    for (std::size_t k = 0; k < bin.size(); ++k) bin[k] += o.bin[k];
    count += o.count;
  }
  double percentile(double p) const {
    long left = static_cast<long>(p * static_cast<double>(count));
    for (std::size_t k = 0; k < bin.size(); ++k)
      if ((left -= bin[k]) < 0) return kLow * std::pow(kStep, static_cast<double>(k) + 0.5);
    return 0;
  }
};

// 1 人ぶんの集計。計測区間 (ウォームアップ後) に入ったものだけを数える。
struct Tally {
  double steps = 0;    // 進んだステップ数
  double batches = 0;  // 1 / バッチ件数 の合計。steps / batches が平均バッチ件数になる
  Histogram wait;      // 依頼を出してから結果を読み終えるまで
  long errors = 0;
  std::string last_error;
};

double now_s() { return now_us() * 1e-6; }

void run_client(const Options& o, int k, const Tenant& tenant, double from, double until, Tally& tally) {
  HttpClient http(o.host, o.port);
  MdSession md = tenant.md;
  Request q;
  q.session = std::to_string(static_cast<long>(::getpid()) * 1000 + k);  // 負荷生成を 2 つ同時に動かしても重ならないように
  q.name = tenant.name;
  q.md = o.resident;
  q.sys = md.s;
  q.steps = q.report_every = o.chunk;
  q.dt = md.dt, q.temperature = md.temperature, q.friction = md.gamma;
  std::string reply;
  // シミュレータ (sim.hpp) と同じく、間隔の 1 割を平均とするばらつきを足し、始まる時刻もばらけさせる
  std::mt19937 rng(static_cast<unsigned>(k) + 1);
  std::exponential_distribution<double> late(1);
  auto sleep_ms = [](double ms) { std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(ms)); };
  if (o.gap_ms > 0) sleep_ms(std::uniform_real_distribution<double>(0, 100)(rng));

  for (double begin = now_s(); begin < until;) {
    if (o.gap_ms > 0 && !o.resident) sleep_ms(o.gap_ms * (1 + 0.1 * late(rng)));
    if (!o.resident) md.begin_step();
    const double sent = now_s();
    q.sys.pos = md.s.pos;
    if (o.resident) q.vel = md.v;
    // 途中経過を受け渡す resident では、続きの計算がずれないように float64 で送る
    const std::string body = o.binary ? write_binary_request(q, o.resident) : write_json_request(q);
    const int status = http.request("POST", o.resident ? "/v1/md" : "/v1/predict", o.binary ? kBinaryType : kJsonType, body, reply);
    Reply r;
    std::string error = status == 200 ? "" : status ? reply : "接続できません";
    try {
      if (error.empty()) r = o.binary ? read_binary_reply(reply) : read_json_reply(reply);
      if (error.empty() && (o.resident ? r.pos : r.force).size() != md.s.pos.size()) error = "応答の原子数が合いません";
    } catch (const Bad& e) {
      error = e.what();
    }
    const double got = now_s();
    if (!error.empty()) {
      if (got >= from) ++tally.errors, tally.last_error = error;
      md = tenant.md;  // 最初の構造からやり直す
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
      begin = now_s();
      continue;
    }
    if (o.resident) md.s.pos = std::move(r.pos), md.v = std::move(r.vel);
    else md.f = std::move(r.force), md.end_step(r.energy);

    // 計測区間の端をまたいだ依頼は、区間と重なった割合だけ数える。
    // resident は 1 件が何十ステップもあるので、丸ごと数えたり捨てたりすると誤差が大きい。
    const double end = now_s(), inside = std::max(0.0, std::min(end, until) - std::max(begin, from)) / (end - begin);
    const double steps = inside * (o.resident ? o.chunk : 1);
    tally.steps += steps, tally.batches += steps / r.batch_size;
    if (got >= from && got <= until) tally.wait.add((got - sent) * 1000);
    begin = end;
  }
}

constexpr const char* kUsage =
    "使い方: loadgen --port P [オプション]\n"
    "  --host 127.0.0.1\n"
    "  --clients 32      同時に MD を回す人数\n"
    "  --mix mixed       系の大きさ: mixed small large\n"
    "  --huge 0          この原子数の大きな結晶を回す人を 1 人足す\n"
    "  --seconds 10      計測する時間\n"
    "  --warmup 2        計測を始める前に回しておく時間\n"
    "  --format bin      bin json\n"
    "  --mode step       step (1 ステップごとに力を聞く) resident (MD ごとサーバに任せる)\n"
    "  --chunk 50        resident で 1 回に頼むステップ数\n"
    "  --gap-ms 0        step で、応答を受けてから次を頼むまで待つ時間 [ms]。通信の往復をまねる\n"
    "  --json out.json   結果を JSON でも書き出す\n";

Options parse_options(int argc, char** argv) {
  Options o;
  for (int i = 1; i < argc; ++i) {
    const std::string k = argv[i];
    if (k == "--help" || k == "-h") std::fputs(kUsage, stdout), std::exit(0);
    if (i + 1 >= argc) throw Bad(k + " の値がありません\n\n" + kUsage);
    const std::string v = argv[++i];
    auto num = [&](double lo, double hi) {
      char* end = nullptr;
      const double x = std::strtod(v.c_str(), &end);
      if (v.empty() || *end || !(x >= lo && x <= hi)) throw Bad(k + " の値が範囲外です: " + v);
      return x;
    };
    auto one_of = [&](auto&... names) {
      int at = 0, found = -1;
      ((v == names ? void(found = at) : void(), ++at), ...);
      if (found < 0) throw Bad(k + " の値が不正です: " + v + "\n\n" + kUsage);
      return found;
    };
    if (k == "--host") o.host = v;
    else if (k == "--port") o.port = static_cast<int>(num(1, 65535));
    else if (k == "--clients") o.clients = static_cast<int>(num(1, 1000));
    else if (k == "--huge") o.huge = static_cast<int>(num(0, kMaxAtoms));
    else if (k == "--mix") o.mix = static_cast<Mix>(one_of(kMixId[0], kMixId[1], kMixId[2]));
    else if (k == "--seconds") o.seconds = num(0.1, 86400);
    else if (k == "--warmup") o.warmup = num(0, 3600);
    else if (k == "--format") o.binary = one_of("bin", "json") == 0;
    else if (k == "--mode") o.resident = one_of("step", "resident") == 1;
    else if (k == "--chunk") o.chunk = static_cast<int>(num(1, 1000000));
    else if (k == "--gap-ms") o.gap_ms = num(0, 10000);
    else if (k == "--json") o.json = v;
    else throw Bad("知らないオプションです: " + k + "\n\n" + kUsage);
  }
  if (!o.port) throw Bad(kUsage);
  return o;
}

}  // namespace

int main(int argc, char** argv) {
  Options o;
  try {
    o = parse_options(argc, argv);
  } catch (const Bad& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 2;
  }
  std::signal(SIGPIPE, SIG_IGN);
  std::string info;
  for (int k = 0; HttpClient(o.host, o.port).request("GET", "/api/info", kJsonType, "", info) != 200; ++k) {
    if (k == 20) std::fprintf(stderr, "サーバの準備を待っている: %s:%d\n", o.host.c_str(), o.port);
    if (k == 600) {  // 1 分。GPU が何台もあると、ドライバの準備だけで 10 秒以上かかることがある
      std::fprintf(stderr, "サーバにつながりません\n");
      return 1;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(100));  // 同時に起動したサーバの準備を待つ
  }

  std::vector<Tenant> tenants = make_workload(o.mix, o.clients);
  if (o.huge) {  // 1 台に載らない大きさの結晶を回す人を 1 人足す
    const int cells = std::max(2, static_cast<int>(std::lround(std::cbrt(o.huge / 4.0)))), n = 4 * cells * cells * cells;
    const std::size_t at = info.find("\"max_atoms\":");
    const int most = at == std::string::npos ? n : std::atoi(info.c_str() + at + 12);
    if (n > most) std::fprintf(stderr, "大きな結晶 (%d 原子) は、このサーバの上限 (%d 原子) を超えるので加えない。CPU 版なら、サーバの --devices を増やすと上限が上がる\n", n, most);
    else tenants.push_back(make_tenant("Cu 巨大結晶", fcc_bulk(cells, cells, cells, kLattice[1] * 1.01), 1, 1, 0, 600, 99));
  }
  const char *mix = kMixId[static_cast<int>(o.mix)], *mode = o.resident ? "resident" : "step", *format = o.binary ? "bin" : "json";
  long atoms = 0;
  for (const Tenant& t : tenants) atoms += t.md.s.size();
  std::printf("%d 人 (%s, 合計 %ld 原子), %s / %s, ウォームアップ %g 秒 + 計測 %g 秒\n", o.clients, mix, atoms, mode, format, o.warmup, o.seconds);

  std::vector<Tally> tally(tenants.size());
  std::vector<std::thread> threads;
  const double from = now_s() + o.warmup, until = from + o.seconds;
  for (std::size_t k = 0; k < tenants.size(); ++k)
    threads.emplace_back([&, k] { run_client(o, static_cast<int>(k), tenants[k], from, until, tally[k]); });
  for (auto& t : threads) t.join();

  double atom_steps = 0, steps = 0, batches = 0, slowest = 1e300, fastest = 0;
  long errors = 0;
  std::string last_error;
  Histogram wait;
  for (std::size_t k = 0; k < tally.size(); ++k) {
    const Tally& t = tally[k];
    const double speed = t.steps / o.seconds;
    atom_steps += speed * tenants[k].md.s.size();
    slowest = std::min(slowest, speed), fastest = std::max(fastest, speed);
    steps += t.steps, batches += t.batches;
    wait.add(t.wait);
    errors += t.errors;
    if (!t.last_error.empty()) last_error = t.last_error;
  }
  const double per_client = steps / o.seconds / o.clients, batch = batches > 0 ? steps / batches : 0;
  const double p50 = wait.percentile(0.5), p90 = wait.percentile(0.9), p99 = wait.percentile(0.99);

  std::printf("  処理量        %.0f 原子ステップ/s\n", atom_steps);
  std::printf("  1 人あたり    %.1f ステップ/s (最も遅い人 %.1f, 速い人 %.1f)\n", per_client, slowest, fastest);
  std::printf("  待ち時間      p50 %.2f ms, p90 %.2f ms, p99 %.2f ms%s\n", p50, p90, p99, o.resident ? (" (" + std::to_string(o.chunk) + " ステップぶん)").c_str() : "");
  std::printf("  平均バッチ    %.1f 件\n", batch);
  std::printf("  依頼          %ld 件, エラー %ld 件%s%s\n", wait.count, errors, errors ? "\n  最後のエラー  " : "", last_error.c_str());

  if (!o.json.empty()) {
    Json j;
    j.open('{').key("clients").num(o.clients).key("mix").str(mix).key("mode").str(mode).key("format").str(format).key("chunk").num(o.resident ? o.chunk : 1);
    j.key("seconds").num(o.seconds).key("atoms").num(atoms).key("atom_steps_per_s").ms(atom_steps);
    j.key("steps_per_s_per_client").ms(per_client).key("slowest_client_steps_per_s").ms(slowest).key("fastest_client_steps_per_s").ms(fastest);
    j.key("p50_ms").ms(p50).key("p90_ms").ms(p90).key("p99_ms").ms(p99).key("mean_batch").ms(batch);
    j.key("requests").num(wait.count).key("errors").num(errors);
    j.key("server").raw(info).close('}');
    std::FILE* f = std::fopen(o.json.c_str(), "w");
    if (!f) {
      std::fprintf(stderr, "書き込めません: %s\n", o.json.c_str());
      return 1;
    }
    std::fprintf(f, "%s\n", j.s.c_str());
    std::fclose(f);
  }
  return errors || !wait.count ? 1 : 0;
}
