// ファイル入出力 (ネイティブ版だけで使う)
#pragma once
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "model.hpp"

namespace mlip {

inline std::string slurp(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  return std::string((std::istreambuf_iterator<char>(f)), {});
}

inline bool load_weights(const std::string& path, Weights& w) {
  const std::string s = slurp(path);
  if (parse_weights(s.data(), s.size(), w)) return true;
  std::fprintf(stderr, "重みを読めません: %s (%zu bytes)\n", path.c_str(), s.size());
  return false;
}

}  // namespace mlip
