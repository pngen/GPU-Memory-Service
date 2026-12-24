#pragma once
// Strict command-line numbers: the whole text must be a number the target holds.
#include <charconv>
#include <cstring>
#include <system_error>

namespace gpu_memory_service {

template <typename T>
bool parseNumber(const char* text, T& out) {
  const char* end = text + std::strlen(text);
  const auto [stop, error] = std::from_chars(text, end, out);
  return text != end && error == std::errc() && stop == end;
}

}  // namespace gpu_memory_service
