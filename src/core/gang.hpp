// 「1 台のアクセラレータ」に見立てたレーンの束。
// 全レーンが同じカーネルを一斉に実行し、カーネルの境目でバリア同期する (GPU の動き方の縮小模型)。
#pragma once
#include <functional>

#ifndef MLIP_NO_THREADS
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>
#if defined(__x86_64__)
#include <immintrin.h>
#endif
#endif

namespace mlip {

#ifdef MLIP_NO_THREADS

struct Barrier {
  explicit Barrier(int = 1) {}
  void wait() {}
};

class Gang {
 public:
  explicit Gang(int = 1) {}
  int lanes() const { return 1; }
  void barrier() {}
  template <class Fn>
  void run(Fn&& fn) { fn(0); }
};

#else

inline void cpu_relax() {
#if defined(__x86_64__)
  _mm_pause();
#elif defined(__aarch64__)
  __asm__ __volatile__("yield");
#endif
}

// ready() が真になるまで待つ。待ちは短いことが多いので、しばらくはスピンする
template <class P>
inline void spin_until(P&& ready) {
  for (int k = 0; !ready(); ++k) {
    if (k < 4000) cpu_relax();
    else std::this_thread::yield();
  }
}

// n 本のスレッドが全員そろうまで待つ
class Barrier {
 public:
  explicit Barrier(int n = 1) : n_(n) {}
  void wait() {
    if (n_ == 1) return;
    const unsigned e = epoch_.load(std::memory_order_relaxed);
    if (arrived_.fetch_add(1, std::memory_order_acq_rel) == n_ - 1) {
      arrived_.store(0, std::memory_order_relaxed);
      epoch_.store(e + 1, std::memory_order_release);
    } else {
      spin_until([&] { return epoch_.load(std::memory_order_acquire) != e; });
    }
  }

 private:
  int n_;
  alignas(64) std::atomic<int> arrived_{0};
  alignas(64) std::atomic<unsigned> epoch_{0};
};

class Gang {
 public:
  explicit Gang(int lanes = 1) : n_(lanes < 1 ? 1 : lanes), fence_(n_) {
    for (int t = 1; t < n_; ++t) th_.emplace_back([this, t] { worker(t); });
  }
  ~Gang() {
    {
      std::lock_guard<std::mutex> g(mu_);
      stop_ = true;
      gen_.fetch_add(1, std::memory_order_release);
    }
    cv_.notify_all();
    for (auto& t : th_) t.join();
  }
  Gang(const Gang&) = delete;
  Gang& operator=(const Gang&) = delete;

  int lanes() const { return n_; }

  // fn(lane) を全レーンで実行し、全員が終わるまで待つ。呼び出し側がレーン 0。
  template <class Fn>
  void run(Fn&& fn) {
    if (n_ == 1) {
      fn(0);
      return;
    }
    job_ = std::ref(fn);
    done_.store(0, std::memory_order_relaxed);
    {
      std::lock_guard<std::mutex> g(mu_);
      gen_.fetch_add(1, std::memory_order_release);
    }
    cv_.notify_all();
    fn(0);
    spin_until([&] { return done_.load(std::memory_order_acquire) == n_ - 1; });
  }

  // カーネル間の同期
  void barrier() { fence_.wait(); }

 private:
  void worker(int lane) {
    unsigned seen = 0;
    for (;;) {
      // しばらくスピンしてから眠る。連続したバッチでは起床コストを払わずに済む。
      int k = 0;
      while (gen_.load(std::memory_order_acquire) == seen && k < 20000) cpu_relax(), ++k;
      if (gen_.load(std::memory_order_acquire) == seen) {
        std::unique_lock<std::mutex> g(mu_);
        cv_.wait(g, [&] { return gen_.load(std::memory_order_acquire) != seen; });
      }
      seen = gen_.load(std::memory_order_acquire);
      if (stop_) return;
      job_(lane);
      done_.fetch_add(1, std::memory_order_acq_rel);
    }
  }

  int n_;
  Barrier fence_;
  std::vector<std::thread> th_;
  std::function<void(int)> job_;
  std::mutex mu_;
  std::condition_variable cv_;
  bool stop_ = false;
  alignas(64) std::atomic<unsigned> gen_{0};
  alignas(64) std::atomic<int> done_{0};
};

#endif

}  // namespace mlip
