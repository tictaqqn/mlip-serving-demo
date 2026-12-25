// 依頼と応答の符号化。JSON と、小さなバイナリ形式 (Content-Type: application/x-mlip) の 2 通り。
//
// JSON は curl で試せて中身も読めるが、1 原子あたり送りも戻りも 60 バイトほどになり、数値の文字列化にも時間がかかる。
// 毎ステップ通信する MD ではバイナリを使う (float32 なら 1 原子あたり送り 13 バイト、戻り 12 バイト)。
//
// ---------------- バイナリ形式の仕様 (リトルエンディアン) ----------------
// real は、flags の bit0 が立っていれば float64、そうでなければ float32。応答の real も要求と同じ型になる。
//
// 要求 = WireRequest (40 バイト)
//      + WireMd (40 バイト, /v1/md のときだけ)
//      + session (UTF-8) + name (UTF-8) + 本文の先頭から数えて 8 の倍数になるまでの 0 埋め
//      + real[3n] 座標 [A] + real[3n] 速度 [A/fs] (flags の bit1 が立っているときだけ)
//      + uint8[n] 元素番号 (0..5 = Ni Cu Pd Ag Pt Au)
// 応答 = WireReply (40 バイト)
//      + /v1/predict: real[3n] 力 [eV/A]
//      + /v1/md:      float64[m] 位置エネルギー [eV] + float64[m] 運動エネルギー [eV] + real[3n] 座標 + real[3n] 速度
//
// 実数配列は型の大きさの倍数の位置から始まるので、JavaScript の Float64Array や numpy.frombuffer でそのまま読める。
// 長さは過不足なく合っていること。エラーのときは HTTP の状態が 4xx になり、本文は形式によらず JSON {"error": "..."}。
// Python での実装例は client/mlip_client.py。
#pragma once
#include <algorithm>
#include <bit>
#include <charconv>
#include <concepts>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "../core/types.hpp"

namespace mlip {

inline constexpr int kMaxAtoms = 200000;  // 書式の上限。サーバが受け付けるのは、このうち --split x 台数まで
inline constexpr const char* kBinaryType = "application/x-mlip";
inline constexpr const char* kJsonType = "application/json";

// 受け付けられない入力。HTTP の入り口で受け止めて 4xx の応答に変える。
struct Bad : std::runtime_error {
  using std::runtime_error::runtime_error;
};

struct Request {
  std::string session, name;  // 省略可。session が同じなら、サーバは前回の近傍リストを使い回す
  System sys;
  bool md = false;
  // ここから下は /v1/md だけ
  std::vector<double> vel;    // [A/fs]。空なら温度から作る
  int steps = 0;
  int report_every = 1;       // 何ステップごとにエネルギーを記録するか
  double dt = 2;              // [fs]
  double temperature = 300;   // [K]
  double friction = 0;        // [1/fs]。0 なら熱浴なし (エネルギー保存)
  uint64_t seed = 0;          // 0 ならサーバが決める
};

struct Reply {
  double energy = 0;                // [eV]。md では最後の座標での値
  double queue_ms = 0;              // 待ち行列にいた時間   (md では全ステップの合計)
  double compute_ms = 0;            // バッチの所要時間     (同上)
  double batch_size = 0;            // 一緒に計算した件数   (md では平均)
  std::vector<double> force;        // predict の結果 [eV/A]
  std::vector<double> pos, vel;     // md の最終状態。座標は折り返さない
  std::vector<double> energies, kinetic;  // report_every ステップごとの位置エネルギーと運動エネルギー [eV]
};

// ---------------------------------------------------------------- JSON を書く

// 浮動小数点の to_chars / from_chars がそろっているとは限らない (macOS の libc++ など)。なければ C の関数で代用する
#if defined(__cpp_lib_to_chars) && __cpp_lib_to_chars >= 201611L
#define MLIP_FAST_FLOAT 1
#endif

class Json {
 public:
  std::string s;

  Json& open(char c) { return sep(), s += c, *this; }  // '{' か '['
  Json& close(char c) { return s += c, *this; }
  Json& key(std::string_view k) { return str(k), s += ':', *this; }
  Json& raw(std::string_view v) { return sep(), s += v, *this; }
  Json& flag(bool b) { return raw(b ? "true" : "false"); }
  Json& num(double x) {
    if (!std::isfinite(x)) return raw("null");  // JSON には NaN も無限大もない
    sep();
    char b[32];
#ifdef MLIP_FAST_FLOAT
    s.append(b, std::to_chars(b, b + sizeof b, x).ptr);  // 読み戻すと元の値に戻る最短の表記
#else
    s.append(b, static_cast<std::size_t>(std::snprintf(b, sizeof b, "%.17g", x)));
#endif
    return *this;
  }
  template <std::integral T>
  Json& num(T x) {
    sep();
    char b[24];
    s.append(b, std::to_chars(b, b + sizeof b, x).ptr);
    return *this;
  }
  Json& ms(double x) { return num(std::round(x * 1000) / 1000); }  // 時刻や所要時間は 1 us まで
  Json& str(std::string_view v) {
    sep();
    s += '"';
    for (const char c : v) {
      if (c == '"' || c == '\\') s += '\\', s += c;
      else if (static_cast<unsigned char>(c) < 0x20) append_hex(c);
      else s += c;
    }
    s += '"';
    return *this;
  }
  Json& list(const std::vector<double>& v) {
    open('[');
    for (double x : v) num(x);
    return close(']');
  }
  Json& xyz(const std::vector<double>& v) {  // [[x,y,z],...]
    open('[');
    for (std::size_t i = 0; i + 2 < v.size(); i += 3) open('[').num(v[i]).num(v[i + 1]).num(v[i + 2]).close(']');
    return close(']');
  }

 private:
  // 直前が値で終わっていれば区切りを入れる。これで呼ぶ側はカンマを気にしなくてよい。
  void sep() {
    if (!s.empty() && s.back() != '{' && s.back() != '[' && s.back() != ':') s += ',';
  }
  void append_hex(char c) {
    char b[8];
    std::snprintf(b, sizeof b, "\\u%04x", static_cast<unsigned>(c));
    s += b;
  }
};

inline std::string error_json(std::string_view why) {
  return Json().open('{').key("error").str(why).close('}').s;
}

// ---------------------------------------------------------------- JSON を読む

inline bool utf8_ok(std::string_view s) {
  for (std::size_t i = 0; i < s.size();) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    const std::size_t n = c < 0x80 ? 1 : c >= 0xC2 && c < 0xE0 ? 2 : c >= 0xE0 && c < 0xF0 ? 3 : c >= 0xF0 && c < 0xF5 ? 4 : 0;
    if (!n || i + n > s.size()) return false;
    uint32_t u = n == 1 ? c : c & (0x7Fu >> n);
    for (std::size_t k = 1; k < n; ++k) {
      if ((s[i + k] & 0xC0) != 0x80) return false;
      u = u << 6 | (s[i + k] & 0x3Fu);
    }
    if ((n == 3 && u < 0x800) || (n == 4 && (u < 0x10000 || u > 0x10FFFF)) || (u >= 0xD800 && u < 0xE000)) return false;
    i += n;
  }
  return true;
}

// 木を作らずに、前から順に値を取り出す読み手。形が違えば Bad を投げる。
// 大きいのは数値の配列だけなので、そこは文字列から直接 vector に入れる。
// 入れ子を再帰でたどることはないので、"[[[[..." のような入力でスタックを使い切る心配もない。
class JsonReader {
 public:
  explicit JsonReader(std::string_view s) : begin_(s.data()), p_(begin_), end_(begin_ + s.size()) {}

  // キーごとに fn(key) を呼ぶ。値は fn が読む。
  template <class Fn>
  void object(Fn&& fn) {
    expect('{');
    if (accept('}')) return;
    do {
      const std::string key = string();
      expect(':');
      fn(key);
    } while (accept(','));
    expect('}');
  }
  template <class Fn>
  void array(Fn&& fn) {
    expect('[');
    if (accept(']')) return;
    do fn();
    while (accept(','));
    expect(']');
  }
  void finish() {
    if (peek()) fail("余分な文字があります");
  }

  char peek() {  // 次の文字。終わりなら 0
    while (p_ < end_ && (*p_ == ' ' || *p_ == '\n' || *p_ == '\t' || *p_ == '\r')) ++p_;
    return p_ < end_ ? *p_ : '\0';
  }
  bool null() { return word("null"); }
  bool boolean() {
    if (word("true")) return true;
    if (!word("false")) fail("true か false が必要です");
    return false;
  }
  double number() {
    // JSON の数値は '-' か数字で始まる。ここで NaN, Infinity, 16 進などを落とす。
    const char first = peek();
    const char* q = p_ + (first == '-');
    if (q >= end_ || *q < '0' || *q > '9' || (end_ - q > 1 && (q[1] | 0x20) == 'x')) fail("数値が必要です");
    double x = 0;
#ifdef MLIP_FAST_FLOAT
    const auto [e, ec] = std::from_chars(p_, end_, x);
    if (ec != std::errc()) x = std::strtod(p_, nullptr);  // 桁あふれ。無限大か 0 になる
#else
    char* e;
    x = std::strtod(p_, &e);  // 本文は std::string の一部なので、必ず '\0' で止まる
    if (e > end_) fail("数値が途中で切れています");
#endif
    p_ = e;
    return x;
  }
  long long integer(const std::string& what, long long lo, long long hi) {
    const double x = number();
    if (!(x >= static_cast<double>(lo) && x <= static_cast<double>(hi)) || x != std::floor(x))
      throw Bad(what + " は " + std::to_string(lo) + " から " + std::to_string(hi) + " までの整数で指定してください");
    return static_cast<long long>(x);
  }
  std::string string() {
    expect('"');
    std::string s;
    for (;;) {
      const char c = next();
      if (c == '"') break;
      if (static_cast<unsigned char>(c) < 0x20) fail("文字列に制御文字が入っています");
      if (c != '\\') {
        s += c;
        continue;
      }
      switch (const char e = next()) {
        case '"': case '\\': case '/': s += e; break;
        case 'b': s += '\b'; break;
        case 'f': s += '\f'; break;
        case 'n': s += '\n'; break;
        case 'r': s += '\r'; break;
        case 't': s += '\t'; break;
        case 'u': {
          uint32_t u = hex4();
          if (u >= 0xD800 && u < 0xDC00) {  // 絵文字などは 2 つ組で来る
            const uint32_t low = next() == '\\' && next() == 'u' ? hex4() : 0;
            if (low < 0xDC00 || low > 0xDFFF) fail("\\u の組が壊れています");
            u = 0x10000 + ((u - 0xD800) << 10) + (low - 0xDC00);
          }
          put_utf8(s, u);
          break;
        }
        default: fail("知らないエスケープです");
      }
    }
    if (!utf8_ok(s)) fail("文字列が UTF-8 ではありません");
    return s;
  }
  // [1, 2, ...]
  void numbers(std::vector<double>& out, std::size_t max) {
    out.clear();
    array([&] {
      if (out.size() == max) fail("配列が長すぎます");
      out.push_back(number());
    });
  }
  // [[x, y, z], ...] を平らな配列にする
  void triples(std::vector<double>& out, std::size_t max) {
    out.clear();
    array([&] {
      if (out.size() == 3 * max) fail("配列が長すぎます");
      expect('['), out.push_back(number());
      expect(','), out.push_back(number());
      expect(','), out.push_back(number());
      expect(']');
    });
  }

 private:
  [[noreturn]] void fail(const char* why) const {
    throw Bad("JSON を読めません (" + std::to_string(p_ - begin_) + " バイト目): " + why);
  }
  bool accept(char c) { return peek() == c && p_ < end_ ? (++p_, true) : false; }
  void expect(char c) {
    if (accept(c)) return;
    const char why[] = {'\'', c, '\'', '\0'};
    fail((std::string(why) + " が必要です").c_str());
  }
  bool word(std::string_view w) {
    peek();
    if (std::string_view(p_, static_cast<std::size_t>(end_ - p_)).substr(0, w.size()) != w) return false;
    p_ += w.size();
    return true;
  }
  char next() {
    if (p_ >= end_) fail("文字列が閉じていません");
    return *p_++;
  }
  uint32_t hex4() {
    uint32_t u = 0;
    for (int k = 0; k < 4; ++k) {
      const char c = next(), l = static_cast<char>(c | 0x20);
      if (!((c >= '0' && c <= '9') || (l >= 'a' && l <= 'f'))) fail("\\u の後ろが 16 進数ではありません");
      u = u << 4 | static_cast<uint32_t>(c <= '9' ? c - '0' : l - 'a' + 10);
    }
    return u;
  }
  static void put_utf8(std::string& s, uint32_t u) {
    static constexpr uint32_t kLead[] = {0x00, 0xC0, 0xE0, 0xF0};
    const int more = u < 0x80 ? 0 : u < 0x800 ? 1 : u < 0x10000 ? 2 : 3;  // 2 バイト目以降の数
    s += static_cast<char>(kLead[more] | u >> (6 * more));
    for (int k = more - 1; k >= 0; --k) s += static_cast<char>(0x80 | (u >> (6 * k) & 0x3F));
  }

  const char *begin_, *p_, *end_;
};

// ---------------------------------------------------------------- 依頼と応答の JSON

inline uint8_t species_of(double atomic_number) {
  std::string known;
  for (int k = 0; k < kSpecies; ++k) {
    if (kAtomicNumber[k] == atomic_number) return static_cast<uint8_t>(k);
    known += std::string(k ? " " : "") + kElement[k];
  }
  throw Bad("学習していない元素です: 原子番号 " + Json().num(atomic_number).s + " (使えるのは " + known + ")");
}

inline Request read_json_request(std::string_view body, bool md) {
  Request r;
  r.md = md;
  std::vector<double> z, v;
  JsonReader in(body);
  in.object([&](const std::string& k) {
    if (in.null()) return;  // null は省略と同じ
    if (k == "session") r.session = in.peek() == '"' ? in.string() : std::to_string(in.integer(k, -(1LL << 53), 1LL << 53));
    else if (k == "name") r.name = in.string();
    else if (k == "numbers") in.numbers(z, kMaxAtoms);
    else if (k == "positions") in.triples(r.sys.pos, kMaxAtoms);
    else if (k == "cell") {
      in.numbers(v, 3);
      if (v.size() != 3) throw Bad("cell は [Lx, Ly, Lz] で指定してください (直方体の箱だけに対応)");
      std::copy(v.begin(), v.end(), r.sys.box.begin());
    } else if (k == "pbc") {
      std::size_t d = 0;
      in.array([&] {
        const bool on = in.boolean();
        if (d < 3) r.sys.periodic[d] = on;
        ++d;
      });
      if (d != 3) throw Bad("pbc は [true, true, false] のように 3 つ指定してください");
    } else if (md && k == "velocities") in.triples(r.vel, kMaxAtoms);
    else if (md && k == "steps") r.steps = static_cast<int>(in.integer(k, 1, 1000000));
    else if (md && k == "report_every") r.report_every = static_cast<int>(in.integer(k, 1, 1000000));
    else if (md && k == "dt_fs") r.dt = in.number();
    else if (md && k == "temperature_K") r.temperature = in.number();
    else if (md && k == "friction_per_fs") r.friction = in.number();
    else if (md && k == "seed") r.seed = static_cast<uint64_t>(in.integer(k, 0, 1LL << 53));
    else throw Bad("知らない項目です: " + (k.size() > 40 ? "" : k));  // 綴り間違いを黙って見逃さない
  });
  in.finish();
  for (double a : z) r.sys.z.push_back(species_of(a));
  return r;
}

inline std::string write_json_request(const Request& r) {
  Json j;
  j.s.reserve(r.sys.pos.size() * 20 + r.vel.size() * 24 + 512);
  j.open('{').key("session").str(r.session).key("name").str(r.name).key("numbers").open('[');
  for (uint8_t z : r.sys.z) j.num(kAtomicNumber[z]);
  j.close(']').key("positions").xyz(r.sys.pos).key("cell").open('[');
  for (double x : r.sys.box) j.num(x);
  j.close(']').key("pbc").open('[');
  for (bool p : r.sys.periodic) j.flag(p);
  j.close(']');
  if (r.md) {
    if (!r.vel.empty()) j.key("velocities").xyz(r.vel);
    j.key("steps").num(r.steps).key("report_every").num(r.report_every).key("dt_fs").num(r.dt);
    j.key("temperature_K").num(r.temperature).key("friction_per_fs").num(r.friction).key("seed").num(r.seed);
  }
  return std::move(j.close('}').s);
}

inline std::string write_json_reply(const Reply& r, bool md) {
  Json j;
  j.s.reserve((r.force.size() + r.pos.size() + r.vel.size() + r.energies.size() * 2) * 23 + 256);
  j.open('{').key("energy").num(r.energy);
  if (md) j.key("energies").list(r.energies).key("kinetic").list(r.kinetic).key("positions").xyz(r.pos).key("velocities").xyz(r.vel);
  else j.key("forces").xyz(r.force);
  j.key("queue_ms").ms(r.queue_ms).key("compute_ms").ms(r.compute_ms).key("batch_size").ms(r.batch_size).close('}');
  return std::move(j.s);
}

inline Reply read_json_reply(std::string_view body) {
  Reply r;
  JsonReader in(body);
  in.object([&](const std::string& k) {
    if (k == "energy") r.energy = in.number();
    else if (k == "forces") in.triples(r.force, kMaxAtoms);
    else if (k == "positions") in.triples(r.pos, kMaxAtoms);
    else if (k == "velocities") in.triples(r.vel, kMaxAtoms);
    else if (k == "energies") in.numbers(r.energies, body.size());
    else if (k == "kinetic") in.numbers(r.kinetic, body.size());
    else if (k == "queue_ms") r.queue_ms = in.number();
    else if (k == "compute_ms") r.compute_ms = in.number();
    else if (k == "batch_size") r.batch_size = in.number();
    else throw Bad("応答に知らない項目があります: " + k);
  });
  in.finish();
  return r;
}

// ---------------------------------------------------------------- 依頼と応答のバイナリ

static_assert(std::endian::native == std::endian::little, "構造体をそのままコピーするので、リトルエンディアンの機械を前提にする");

enum : uint8_t { kFloat64 = 1, kHasVelocity = 2 };  // flags

struct WireRequest {
  char magic[4] = {'M', 'L', 'P', 'Q'};
  uint8_t version = 1;
  uint8_t kind = 0;            // 0 = predict, 1 = md
  uint8_t flags = 0;           // bit0: real は float64, bit1: 速度つき
  uint8_t pbc = 0;             // 周期境界。bit0 = x, bit1 = y, bit2 = z
  uint32_t n = 0;              // 原子数
  uint16_t session_bytes = 0;  // 0 なら省略
  uint16_t name_bytes = 0;     // 0 なら省略
  double cell[3] = {};         // 箱の辺の長さ [A]
};
struct WireMd {
  double dt_fs, temperature_K, friction_per_fs;
  uint64_t seed;               // 0 ならサーバが決める
  uint32_t steps, report_every;
};
struct WireReply {
  char magic[4] = {'M', 'L', 'P', 'R'};
  uint8_t version = 1, kind = 0, flags = 0, reserved = 0;
  uint32_t n = 0;              // 原子数
  uint32_t m = 0;              // エネルギーの記録の数 (predict では 0)
  double energy = 0;           // [eV]
  float queue_ms = 0, compute_ms = 0, batch_size = 0;
  uint32_t reserved2 = 0;
};
static_assert(sizeof(WireRequest) == 40 && sizeof(WireMd) == 40 && sizeof(WireReply) == 40);

template <class T>
inline void put_bytes(std::string& o, const T* p, std::size_t n) {
  o.append(reinterpret_cast<const char*>(p), n * sizeof(T));
}
inline void put_reals(std::string& o, const std::vector<double>& v, bool f64) {
  if (f64) return put_bytes(o, v.data(), v.size());
  const std::vector<float> f(v.begin(), v.end());
  put_bytes(o, f.data(), f.size());
}

class ByteReader {
 public:
  explicit ByteReader(std::string_view s) : s_(s) {}
  template <class T>
  void get(T* out, std::size_t n) {
    if (n > (s_.size() - at_) / sizeof(T)) throw Bad("バイナリの長さが足りません");
    if (n) std::memcpy(out, s_.data() + at_, n * sizeof(T));
    at_ += n * sizeof(T);
  }
  std::string text(std::size_t n) {
    std::string t(std::min(n, s_.size()), '\0');
    get(t.data(), n);
    if (!utf8_ok(t)) throw Bad("session か name が UTF-8 ではありません");
    return t;
  }
  void reals(std::vector<double>& out, std::size_t n, bool f64) {
    out.resize(n);
    if (f64) return get(out.data(), n);
    std::vector<float> f(n);
    get(f.data(), n);
    std::copy(f.begin(), f.end(), out.begin());
  }
  void align8() { at_ = std::min((at_ + 7) / 8 * 8, s_.size()); }
  void finish() const {
    if (at_ != s_.size()) throw Bad("バイナリの長さが合いません (余りがあります)");
  }

 private:
  std::string_view s_;
  std::size_t at_ = 0;
};

inline Request read_binary_request(std::string_view body, bool md, bool& f64) {
  ByteReader in(body);
  WireRequest h;
  in.get(&h, 1);
  if (std::memcmp(h.magic, WireRequest{}.magic, 4) || h.version != 1) throw Bad("x-mlip 形式 (版 1) として読めません");
  if (h.kind != (md ? 1 : 0)) throw Bad("kind が呼び出し先と合いません (predict は 0, md は 1)");
  if (h.flags > (md ? 3 : 1) || h.pbc > 7) throw Bad("flags か pbc に知らないビットが立っています");
  if (h.n > static_cast<uint32_t>(kMaxAtoms)) throw Bad("原子が多すぎます (この形式で送れるのは " + std::to_string(kMaxAtoms) + " 原子まで。サーバが受け付ける数は、/api/info の max_atoms にあります)");
  f64 = h.flags & kFloat64;
  Request r;
  r.md = md;
  if (md) {
    WireMd m;
    in.get(&m, 1);
    if (m.steps < 1 || m.steps > 1000000 || m.report_every < 1 || m.report_every > 1000000) throw Bad("steps と report_every は 1 から 1000000 までです");
    r.dt = m.dt_fs, r.temperature = m.temperature_K, r.friction = m.friction_per_fs;
    r.seed = m.seed, r.steps = static_cast<int>(m.steps), r.report_every = static_cast<int>(m.report_every);
  }
  r.session = in.text(h.session_bytes);
  r.name = in.text(h.name_bytes);
  in.align8();
  in.reals(r.sys.pos, 3 * std::size_t(h.n), f64);
  if (h.flags & kHasVelocity) in.reals(r.vel, 3 * std::size_t(h.n), f64);
  r.sys.z.resize(h.n);
  in.get(r.sys.z.data(), h.n);
  in.finish();
  for (uint8_t z : r.sys.z)
    if (z >= kSpecies) throw Bad("元素番号が範囲外です (0..5 = Ni Cu Pd Ag Pt Au)");
  for (int d = 0; d < 3; ++d) r.sys.box[d] = h.cell[d], r.sys.periodic[d] = h.pbc >> d & 1;
  return r;
}

inline std::string write_binary_request(const Request& r, bool f64) {
  WireRequest h;
  h.kind = r.md;
  h.flags = static_cast<uint8_t>((f64 ? kFloat64 : 0) | (r.vel.empty() ? 0 : kHasVelocity));
  h.n = static_cast<uint32_t>(r.sys.size());
  h.session_bytes = static_cast<uint16_t>(r.session.size()), h.name_bytes = static_cast<uint16_t>(r.name.size());
  for (int d = 0; d < 3; ++d) h.cell[d] = r.sys.box[d], h.pbc |= static_cast<uint8_t>(r.sys.periodic[d] << d);
  std::string o;
  o.reserve(128 + r.session.size() + r.name.size() + (r.sys.pos.size() + r.vel.size()) * 8 + r.sys.z.size());
  put_bytes(o, &h, 1);
  if (r.md) {
    const WireMd m{r.dt, r.temperature, r.friction, r.seed, static_cast<uint32_t>(r.steps), static_cast<uint32_t>(r.report_every)};
    put_bytes(o, &m, 1);
  }
  o += r.session;
  o += r.name;
  o.resize((o.size() + 7) / 8 * 8);
  put_reals(o, r.sys.pos, f64);
  put_reals(o, r.vel, f64);
  put_bytes(o, r.sys.z.data(), r.sys.z.size());
  return o;
}

inline std::string write_binary_reply(const Reply& r, bool md, bool f64) {
  WireReply h;
  h.kind = md, h.flags = f64 ? kFloat64 : 0;
  h.n = static_cast<uint32_t>((md ? r.pos : r.force).size() / 3), h.m = static_cast<uint32_t>(r.energies.size());
  h.energy = r.energy;
  h.queue_ms = static_cast<float>(r.queue_ms), h.compute_ms = static_cast<float>(r.compute_ms), h.batch_size = static_cast<float>(r.batch_size);
  std::string o;
  o.reserve(sizeof h + (r.force.size() + r.pos.size() + r.vel.size() + r.energies.size() * 2) * 8);
  put_bytes(o, &h, 1);
  if (!md) return put_reals(o, r.force, f64), o;
  put_reals(o, r.energies, true), put_reals(o, r.kinetic, true);
  put_reals(o, r.pos, f64), put_reals(o, r.vel, f64);
  return o;
}

inline Reply read_binary_reply(std::string_view body) {
  ByteReader in(body);
  WireReply h;
  in.get(&h, 1);
  if (std::memcmp(h.magic, WireReply{}.magic, 4) || h.version != 1 || h.n > static_cast<uint32_t>(kMaxAtoms)) throw Bad("応答を x-mlip 形式として読めません");
  Reply r;
  r.energy = h.energy, r.queue_ms = h.queue_ms, r.compute_ms = h.compute_ms, r.batch_size = h.batch_size;
  const bool f64 = h.flags & kFloat64;
  const std::size_t n3 = 3 * std::size_t(h.n);
  if (h.kind == 0) in.reals(r.force, n3, f64);
  else in.reals(r.energies, h.m, true), in.reals(r.kinetic, h.m, true), in.reals(r.pos, n3, f64), in.reals(r.vel, n3, f64);
  in.finish();
  return r;
}

// ---------------------------------------------------------------- base64 (SSE は文字しか送れないため)
inline std::string base64(const void* data, std::size_t n) {
  static constexpr char kDigit[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  const unsigned char* p = static_cast<const unsigned char*>(data);
  std::string o((n + 2) / 3 * 4, '=');
  for (std::size_t i = 0, k = 0; i < n; i += 3, k += 4) {
    const uint32_t v = static_cast<uint32_t>(p[i] << 16 | (i + 1 < n ? p[i + 1] << 8 : 0) | (i + 2 < n ? p[i + 2] : 0));
    o[k] = kDigit[v >> 18], o[k + 1] = kDigit[v >> 12 & 63];
    if (i + 1 < n) o[k + 2] = kDigit[v >> 6 & 63];
    if (i + 2 < n) o[k + 3] = kDigit[v & 63];
  }
  return o;
}

}  // namespace mlip
