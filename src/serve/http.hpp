// poll() で動く 1 スレッドの HTTP/1.1 サーバと、負荷生成に使うブロッキングクライアント。
//
// 接続数に強いのは epoll や kqueue だが、数百接続までなら差は出ない。poll() なら Linux と macOS で同じコードになる。
// 依頼が 1 件そろうたびに on_request を呼ぶ。応答は reply() で返す。その場で返しても、計算が終わってから返してもよい。
// 本文は Content-Length つきだけを受け付ける (チャンク転送には対応しない)。
#pragma once
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <functional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "../core/types.hpp"

namespace mlip {

inline constexpr std::size_t kMaxHeader = 32 << 10;
inline constexpr std::size_t kMaxBody = 64 << 20;

// host:port で待ち受ける (server = true) か、host:port につなぐ。失敗したら -1 で、理由は errno に入る。
inline int open_socket(const std::string& host, int port, bool server) {
  addrinfo hint{}, *list = nullptr;
  hint.ai_socktype = SOCK_STREAM;
  hint.ai_flags = server ? AI_PASSIVE : 0;
  if (::getaddrinfo(host.c_str(), std::to_string(port).c_str(), &hint, &list)) return errno = EADDRNOTAVAIL, -1;
  int fd = -1, err = 0;
  const int on = 1;
  for (const addrinfo* a = list; a && fd < 0; a = a->ai_next) {
    fd = ::socket(a->ai_family, a->ai_socktype, a->ai_protocol);
    if (fd < 0) continue;
    if (server) ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &on, sizeof on);
    const bool ok = server ? !::bind(fd, a->ai_addr, a->ai_addrlen) && !::listen(fd, 256) : !::connect(fd, a->ai_addr, a->ai_addrlen);
    if (!ok) err = errno, ::close(fd), fd = -1;
  }
  ::freeaddrinfo(list);
  if (fd < 0) errno = err;
  return fd;
}

// 小さな応答をためずにすぐ送る。これがないと、遅延 ACK と組み合わさって 1 往復に 40 ms かかることがある。
inline void no_delay(int fd) {
  const int on = 1;
  ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &on, sizeof on);
}

struct HttpRequest {
  std::string method;
  std::string path;       // %xx を戻し、? 以降を除いたもの
  std::string type;       // Content-Type (小文字にして ; 以降を除く)
  std::string_view body;  // on_request の中でだけ有効
};

class HttpServer {
 public:
  using Id = uint64_t;  // 接続の通し番号。fd と違って使い回さないので、切断後に出た応答が別の客に届くことはない
  std::function<void(Id, const HttpRequest&)> on_request;
  std::function<void(Id)> on_close;

  HttpServer() {
    if (::pipe(wake_)) std::abort();
    for (int fd : wake_) non_blocking(fd);
  }
  ~HttpServer() {
    for (auto& [id, c] : conns_) ::close(c.fd);
    for (int fd : {wake_[0], wake_[1], listen_})
      if (fd >= 0) ::close(fd);
  }
  HttpServer(const HttpServer&) = delete;
  HttpServer& operator=(const HttpServer&) = delete;

  bool listen(const std::string& host, int port) {
    listen_ = open_socket(host, port, true);
    if (listen_ >= 0) non_blocking(listen_);
    return listen_ >= 0;
  }
  int port() const {  // port 0 で開いたときに、割り当てられた番号を知るため
    sockaddr_storage a{};
    socklen_t n = sizeof a;
    ::getsockname(listen_, reinterpret_cast<sockaddr*>(&a), &n);
    return ntohs(a.ss_family == AF_INET6 ? reinterpret_cast<sockaddr_in6*>(&a)->sin6_port : reinterpret_cast<sockaddr_in*>(&a)->sin_port);
  }

  // 別スレッドやシグナルハンドラから poll() を起こす (自己パイプ)。満杯で書けなくても、起きることは決まっているので構わない。
  void wake() {
    const int saved = errno;
    [[maybe_unused]] const ssize_t k = ::write(wake_[1], "", 1);
    errno = saved;
  }

  // 待つ、読む (依頼がそろえば on_request)、書く、片付ける、を 1 周だけ行う。
  void turn(double timeout_ms) {
    const double t = seconds();
    fds_.clear();
    ready_.clear();
    fds_.push_back({wake_[0], POLLIN, 0});
    fds_.push_back({listen_, static_cast<short>(t < rest_until_ ? 0 : POLLIN), 0});
    for (auto& [id, c] : conns_) {
      if (process(id, c)) timeout_ms = 0;  // 前の応答を待つ間に、次の依頼がもう届いていた
      const int in = c.in.size() <= kMaxHeader + kMaxBody ? POLLIN : 0, out = c.sent < c.out.size() ? POLLOUT : 0;
      fds_.push_back({c.fd, static_cast<short>(in | out), 0});
      ready_.push_back({id, &c});
    }
    if (::poll(fds_.data(), static_cast<nfds_t>(fds_.size()), timeout_ms > 0 ? static_cast<int>(std::ceil(timeout_ms)) : 0) > 0) {
      if (fds_[0].revents)
        while (::read(wake_[0], buf_.data(), buf_.size()) > 0) {}
      for (std::size_t k = 0; k < ready_.size(); ++k) {
        auto [id, c] = ready_[k];
        const int ev = fds_[k + 2].revents;
        if (ev & ~POLLOUT) receive(id, *c);
        if (ev & POLLOUT) flush(*c);
      }
      if (fds_[1].revents) accept_all();
    }
    sweep();
  }

  void reply(Id id, int status, std::string_view type, std::string_view body, std::string_view extra = {}) {
    if (const auto it = conns_.find(id); it != conns_.end()) respond(it->second, status, type, body, extra);
  }
  // 終わりのない応答 (Server-Sent Events) を始める。続きは send() で流す。
  void stream(Id id, std::string_view type) {
    send(id, "HTTP/1.1 200 OK\r\nContent-Type: " + std::string(type) + "\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n");
    if (const auto it = conns_.find(id); it != conns_.end()) it->second.state = kStreaming;
  }
  void send(Id id, std::string_view data) {
    if (const auto it = conns_.find(id); it != conns_.end()) it->second.out += data, flush(it->second);
  }
  std::size_t unsent(Id id) const {
    const auto it = conns_.find(id);
    return it == conns_.end() ? 0 : it->second.out.size() - it->second.sent;
  }

 private:
  // 依頼待ち → 応答待ち → 依頼待ち ... と進む。kDraining は最後の応答を送って閉じるところ。
  enum State { kReading, kBusy, kStreaming, kDraining };
  struct Conn {
    int fd = -1;
    State state = kReading;
    std::string in, out;
    std::size_t sent = 0;            // out のうち送り終えた量
    std::size_t head = 0, need = 0;  // ヘッダの長さと、本文まで含めた長さ (need = 0 ならヘッダをまだ読めていない)
    HttpRequest req;
    bool keep = true;                // 応答のあとも接続を使い続けるか
    bool dead = false;
    double last = 0;                 // 最後に動きがあった時刻 [s]
  };

  static double seconds() { return now_us() * 1e-6; }
  static void non_blocking(int fd) { ::fcntl(fd, F_SETFL, ::fcntl(fd, F_GETFL) | O_NONBLOCK); }

  void accept_all() {
    for (;;) {
      const int fd = ::accept(listen_, nullptr, nullptr);
      if (fd < 0) {
        // fd を使い切ると accept は失敗し続け、poll は即座に戻り続ける。空回りしないように少し休む。
        if (errno == EMFILE || errno == ENFILE || errno == ENOBUFS || errno == ENOMEM) rest_until_ = seconds() + 0.1;
        return;
      }
      non_blocking(fd);
      no_delay(fd);
      Conn& c = conns_[++last_id_];
      c.fd = fd;
      c.last = seconds();
    }
  }

  void receive(Id id, Conn& c) {
    const ssize_t k = ::recv(c.fd, buf_.data(), buf_.size(), 0);
    if (k < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) return;
    if (k <= 0) {  // 相手が閉じた。計算中の依頼があっても、もう応答の行き先がない
      c.dead = true;
      return;
    }
    if (c.state == kStreaming || c.state == kDraining) return;  // 読み捨てる
    c.in.append(buf_.data(), static_cast<std::size_t>(k));
    c.last = seconds();
    process(id, c);
  }

  // 届いたバイト列から依頼を 1 件切り出して on_request に渡す。渡したら true。
  // まとめて送られてきても、1 周に 1 件、前の応答を送り終えてからにする。続けて片付けると、1 本の接続がほかの全員を
  // 止めてしまい、応答を読まない相手には送り残しが際限なく溜まる。
  bool process(Id id, Conn& c) {
    if (c.state != kReading || c.dead || !c.out.empty() || c.in.empty() || !(c.need || parse_head(c)) || c.in.size() < c.need) return false;
    c.req.body = std::string_view(c.in).substr(c.head, c.need - c.head);
    c.state = kBusy;
    on_request(id, c.req);
    c.in.erase(0, c.need);
    c.need = 0;
    if (c.in.empty() && c.in.capacity() > (1 << 20)) c.in.shrink_to_fit();
    return true;
  }

  bool parse_head(Conn& c) {
    constexpr auto npos = std::string_view::npos;
    c.in.erase(0, c.in.find_first_not_of("\r\n"));  // 本文の後ろに余分な改行を付けるクライアントがいる
    if (c.in.empty()) return false;
    if (c.in[0] < 'A' || c.in[0] > 'Z') return refuse(c, 400, "HTTP の依頼として読めません");
    const std::size_t end = c.in.find("\r\n\r\n");
    if (std::min(end, c.in.size()) > kMaxHeader) return refuse(c, 431, "ヘッダが長すぎます");
    if (end == npos) return false;

    const std::string_view head = std::string_view(c.in).substr(0, end);
    std::size_t eol = head.find("\r\n");
    const std::string_view line = head.substr(0, eol);  // 例: GET /index.html?x=1 HTTP/1.1
    const std::size_t a = line.find(' '), b = line.rfind(' ');
    c.req = {};
    if (a == npos || b <= a + 1 || line[a + 1] != '/' || line.size() != b + 9 || line.substr(b + 1, 7) != "HTTP/1.")
      return refuse(c, 400, "HTTP/1.1 の依頼として読めません");
    c.req.method = line.substr(0, a);
    const std::string_view target = line.substr(a + 1, b - a - 1);
    if (!unescape(target.substr(0, target.find('?')), c.req.path)) return refuse(c, 400, "パスの書き方が不正です");
    c.keep = line.back() != '0';  // HTTP/1.0 は 1 回ごとに切るのが既定

    std::size_t length = 0;
    bool has_length = false, expects_continue = false;
    while (eol != npos) {
      const std::size_t at = eol + 2;
      eol = head.find("\r\n", at);
      const std::string_view h = head.substr(at, eol == npos ? npos : eol - at);
      const std::size_t colon = h.find(':');
      if (colon == npos || colon == 0) return refuse(c, 400, "ヘッダの書き方が不正です");
      const std::string key = tidy(h.substr(0, colon)), value = tidy(h.substr(colon + 1));
      if (key == "content-length") {
        // 長さの解釈が食い違うと、次の依頼の頭を読み違える。少しでもおかしければ断る。
        if (has_length || value.empty() || value.find_first_not_of("0123456789") != npos) return refuse(c, 400, "Content-Length が不正です");
        if (value.size() > 9 || std::stoul(value) > kMaxBody) return refuse(c, 413, "本文が大きすぎます (上限 64 MB)");
        has_length = true;
        length = std::stoul(value);
      } else if (key == "transfer-encoding") {
        return refuse(c, 501, "チャンク転送には対応していません。Content-Length を付けてください");
      } else if (key == "content-type") {
        c.req.type = tidy(std::string_view(value).substr(0, value.find(';')));
      } else if (key == "connection") {
        if (value.find("close") != npos) c.keep = false;
        else if (value.find("keep-alive") != npos) c.keep = true;
      } else if (key == "expect") {
        expects_continue = value == "100-continue";
      }
    }
    c.head = end + 4;
    c.need = c.head + length;
    if (expects_continue && c.in.size() < c.need) c.out += "HTTP/1.1 100 Continue\r\n\r\n", flush(c);  // curl は大きな本文の前にこれを待つ
    return true;
  }

  // どこまでが 1 件なのか分からなくなった依頼。理由を返して接続を閉じる。
  bool refuse(Conn& c, int status, const char* why) {
    c.req = {};
    c.keep = false;
    c.in.clear();
    respond(c, status, "application/json", std::string("{\"error\":\"") + why + "\"}", {});
    return false;
  }

  void respond(Conn& c, int status, std::string_view type, std::string_view body, std::string_view extra) {
    c.out += "HTTP/1.1 " + std::to_string(status) + " " + reason(status) + "\r\nContent-Type: ";
    c.out += type;
    c.out += "\r\nContent-Length: " + std::to_string(body.size()) + "\r\nCache-Control: no-store\r\n";
    c.out += extra;
    c.out += c.keep ? "Connection: keep-alive\r\n\r\n" : "Connection: close\r\n\r\n";
    if (c.req.method != "HEAD") c.out += body;
    c.state = c.keep ? kReading : kDraining;
    c.last = seconds();
    flush(c);
  }

  void flush(Conn& c) {
    while (c.sent < c.out.size()) {
      const ssize_t k = ::send(c.fd, c.out.data() + c.sent, c.out.size() - c.sent, 0);
      if (k < 0 && errno == EINTR) continue;
      if (k < 0) {
        if (errno != EAGAIN && errno != EWOULDBLOCK) c.dead = true;
        break;
      }
      c.sent += static_cast<std::size_t>(k);
      c.last = seconds();
    }
    if (c.sent == c.out.size()) {
      c.out.clear();
      c.sent = 0;
      // 読み残しがあるまま close() すると RST が飛び、送ったばかりのエラー応答まで相手側で捨てられることがある。
      // 送信側だけ閉じ、相手が閉じるのを sweep() で待つ。
      if (c.state == kDraining) ::shutdown(c.fd, SHUT_WR);
    } else if (c.sent > (1 << 20)) {
      c.out.erase(0, c.sent);
      c.sent = 0;
    }
  }

  void sweep() {
    const double t = seconds();
    for (auto it = conns_.begin(); it != conns_.end();) {
      const Conn& c = it->second;
      const double idle = t - c.last;
      if (!c.dead && !(c.state == kDraining && idle > (c.out.empty() ? 2 : 300))  /* 送り終えたら、相手が閉じるのを 2 秒だけ待つ */ && !(c.state == kReading && idle > 300)) {
        ++it;
        continue;
      }
      const Id id = it->first;
      ::close(c.fd);
      it = conns_.erase(it);
      on_close(id);
    }
  }

  static const char* reason(int status) {
    switch (status) {
      case 200: return "OK";
      case 400: return "Bad Request";
      case 404: return "Not Found";
      case 405: return "Method Not Allowed";
      case 413: return "Content Too Large";
      case 431: return "Request Header Fields Too Large";
      case 501: return "Not Implemented";
      case 503: return "Service Unavailable";
      default: return "Error";
    }
  }
  // 前後の空白を除いて小文字にする
  static std::string tidy(std::string_view v) {
    const std::size_t a = v.find_first_not_of(" \t");
    if (a == std::string_view::npos) return {};
    std::string s(v.substr(a, v.find_last_not_of(" \t") - a + 1));
    for (char& c : s)
      if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
    return s;
  }
  static bool unescape(std::string_view v, std::string& out) {
    auto hex = [](char c) { return c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1; };
    for (std::size_t i = 0; i < v.size(); ++i) {
      if (v[i] != '%') {
        out += v[i];
        continue;
      }
      const int hi = i + 2 < v.size() ? hex(v[i + 1]) : -1, lo = hi >= 0 ? hex(v[i + 2]) : -1;
      if (lo < 0) return false;
      out += static_cast<char>(hi * 16 + lo);
      i += 2;
    }
    return true;
  }

  int wake_[2] = {-1, -1}, listen_ = -1;
  double rest_until_ = 0;
  Id last_id_ = 0;
  std::unordered_map<Id, Conn> conns_;
  std::vector<pollfd> fds_;
  std::vector<std::pair<Id, Conn*>> ready_;
  std::vector<char> buf_ = std::vector<char>(256 << 10);
};

// 1 本の接続を使い続けるブロッキングクライアント。このサーバとだけ話せればよいので最低限のことしかしない。
class HttpClient {
 public:
  HttpClient(std::string host, int port) : host_(std::move(host)), port_(port) {}
  ~HttpClient() { drop(); }
  HttpClient(const HttpClient&) = delete;
  HttpClient& operator=(const HttpClient&) = delete;

  // 戻り値は状態コード。通信できなければ 0。
  int request(const char* method, const std::string& path, const std::string& type, std::string_view body, std::string& reply) {
    out_ = std::string(method) + " " + path + " HTTP/1.1\r\nHost: " + host_ + "\r\nContent-Type: " + type;
    out_ += "\r\nContent-Length: " + std::to_string(body.size()) + "\r\n\r\n";
    out_ += body;
    for (;;) {
      const bool reused = fd_ >= 0;
      if (!reused && !open()) return 0;
      const int status = send_all() ? receive(reply) : 0;
      if (status) return status;
      drop();
      if (!reused) return 0;  // 使い回しの接続は相手の都合で閉じられていることがある。そのときだけ、つなぎ直して 1 度やり直す
    }
  }

 private:
  bool open() {
    fd_ = open_socket(host_, port_, false);
    if (fd_ < 0) return false;
    no_delay(fd_);
    const timeval limit{120, 0};
    ::setsockopt(fd_, SOL_SOCKET, SO_RCVTIMEO, &limit, sizeof limit);
    return true;
  }
  void drop() {
    if (fd_ >= 0) ::close(fd_);
    fd_ = -1;
  }
  bool send_all() {
    for (std::size_t at = 0; at < out_.size();) {
      const ssize_t k = ::send(fd_, out_.data() + at, out_.size() - at, 0);
      if (k < 0 && errno == EINTR) continue;
      if (k <= 0) return false;
      at += static_cast<std::size_t>(k);
    }
    return true;
  }
  int receive(std::string& reply) {
    reply.clear();
    std::size_t need = std::string::npos, head = 0;
    char buf[64 << 10];
    while (reply.size() < need) {
      const ssize_t k = ::recv(fd_, buf, sizeof buf, 0);
      if (k < 0 && errno == EINTR) continue;
      if (k <= 0) return 0;
      reply.append(buf, static_cast<std::size_t>(k));
      if (head) continue;
      const std::size_t end = reply.find("\r\n\r\n"), at = reply.find("Content-Length: ");
      if (end == std::string::npos) continue;
      if (at == std::string::npos || at > end || reply.compare(0, 9, "HTTP/1.1 ")) return 0;
      head = end + 4;
      need = head + std::strtoul(reply.c_str() + at + 16, nullptr, 10);
    }
    const int status = std::atoi(reply.c_str() + 9);
    reply.erase(0, head);
    return status;
  }

  std::string host_, out_;
  int port_, fd_ = -1;
};

}  // namespace mlip
