// both.cpp: the Mac's GPU (gpu 0) and an NVIDIA card (gpu 1) in one MLX. Every result is checked against the CPU's.
#include <chrono>
#include <iostream>
#include <thread>
#include "mlx/mlx.h"
using namespace mlx::core;
static int bad;
static void is(const char* n, bool ok) { if (!ok) bad++; printf("%-52s %s\n", n, ok ? "ok" : "WRONG"); fflush(stdout); }
template <typename F> static void run(const char* n, F f) {
  try { is(n, f()); } catch (const std::exception& e) { is(n, false); printf("   %s\n", e.what()); }
}
static const Device mac(Device::gpu, 0), nv(Device::gpu, 1), cpu(Device::cpu);
static bool same(array a, array b) { return a.shape() == b.shape() && allclose(astype(a, float32, cpu), astype(b, float32, cpu), 1e-4, 1e-4, false, cpu).item<bool>(); }
static array rnd(Shape s, int k, StreamOrDevice d) { return random::normal(s, float32, 0, 1, random::key(k), d); }

// a small network layer, on whatever GPU
static array layer(array x, array w, array n, StreamOrDevice d) {
  auto h = fast::rms_norm(x, n, 1e-5, d); auto q = reshape(matmul(h, w, d), {x.shape(0), x.shape(1), 4, -1}, d);
  q = transpose(q, {0, 2, 1, 3}, d); q = fast::rope(q, q.shape(-1), false, 10000.0f, 1.0f, 0, std::nullopt, d);
  auto a = fast::scaled_dot_product_attention(q, q, q, 1.0f / std::sqrt(float(q.shape(-1))), -1, "causal", {}, {}, false, d);
  return add(x, tanh(reshape(transpose(a, {0, 2, 1, 3}, d), x.shape(), d), d), d);
}

int main() {
  config::update("MLX_ENABLE_TF32", 0); // full precision, as in MLX's own tests
  printf("GPUs: %d; default %d\n", device_count(Device::gpu), default_device().index);
  if (device_count(Device::gpu) < 2) return 1;
  for (int i = 0; i < 2; i++) printf("  gpu %d: %s\n", i, std::get<std::string>(device_info(Device(Device::gpu, i)).at("device_name")).c_str());
  auto x = rnd({64, 64}, 1, cpu), y = rnd({64, 64}, 2, cpu); eval(x, y);
  auto want = matmul(add(x, y, cpu), y, cpu); eval(want);
  run("one operation on each", [&] { return same(add(x, y, mac), add(x, y, cpu)) && same(add(x, y, nv), add(x, y, cpu)); });
  run("Mac, then card", [&] { return same(matmul(add(x, y, mac), y, nv), want); });
  run("card, then Mac", [&] { return same(matmul(add(x, y, nv), y, mac), want); });
  run("same array twice, both GPUs in one step", [&] { auto a = square(x, mac), b = square(x, nv); return same(subtract(add(a, a, nv), add(b, b, mac), nv), zeros({64, 64}, cpu)); });
  run("card to CPU to Mac", [&] { return same(negative(negative(add(x, y, nv), cpu), mac), add(x, y, cpu)); });
  run("Mac to CPU to card", [&] { return same(negative(negative(add(x, y, mac), cpu), nv), add(x, y, cpu)); });
  run("views: slice, transpose, step, reversed, broadcast", [&] {
    bool ok = true; for (auto [a, b] : {std::pair{mac, nv}, std::pair{nv, mac}}) {
      auto t = exp(x, a); auto c = exp(x, cpu);
      ok &= same(add(slice(t, {3, 5}, {40, 50}, a), array(1.f), b), add(slice(c, {3, 5}, {40, 50}, cpu), array(1.f), cpu));
      ok &= same(add(transpose(t, a), array(1.f), b), add(transpose(c, cpu), array(1.f), cpu));
      ok &= same(sqrt(slice(t, {1, 2}, {60, 60}, {3, 7}, a), b), sqrt(slice(c, {1, 2}, {60, 60}, {3, 7}, cpu), cpu));
      ok &= same(sqrt(slice(t, {63, 63}, {-65, -65}, {-1, -2}, a), b), sqrt(slice(c, {63, 63}, {-65, -65}, {-1, -2}, cpu), cpu));
      ok &= same(add(broadcast_to(slice(t, {0, 0}, {1, 64}, a), {5, 64}, a), array(2.f), b), add(broadcast_to(slice(c, {0, 0}, {1, 64}, cpu), {5, 64}, cpu), array(2.f), cpu)); }
    return ok; });
  run("empty, one number, every type", [&] {
    bool ok = add(zeros({0, 3}, nv), array(1.f), mac).size() == 0; eval(add(zeros({0, 3}, mac), array(1.f), nv));
    ok &= add(add(array(2.f), array(3.f), mac), array(1.f), nv).item<float>() == 6 && add(add(array(2.f), array(3.f), nv), array(1.f), mac).item<float>() == 6;
    for (auto t : {bool_, uint8, int8, uint16, int16, uint32, int32, uint64, int64, float16, bfloat16, float32, complex64}) {
      auto v = astype(arange(0, 9, cpu), t, cpu); ok &= array_equal(stop_gradient(copy(flatten(copy(v, nv), mac), nv), nv), v, cpu).item<bool>() && array_equal(transpose(reshape(transpose(reshape(v, {3, 3}, nv), nv), {3, 3}, mac), mac), reshape(v, {3, 3}, cpu), cpu).item<bool>(); }
    return ok; });
  run("300 random operations between three devices", [&] {
    std::vector<array> a = {x, y}, c = {x, y}; srand(7); const Device d[] = {mac, nv, cpu};
    for (int i = 0; i < 300; i++) { int p = rand() % a.size(), q = rand() % a.size(), k = rand() % 4, w = rand() % 3;
      auto f = [&](std::vector<array>& s, Device e) { return k == 0 ? tanh(add(s[p], s[q], e), e) : k == 1 ? tanh(matmul(s[p], s[q], e), e) : k == 2 ? transpose(s[p], e) : maximum(s[p], s[q], e); };
      a.push_back(f(a, d[w])); c.push_back(f(c, cpu)); if (i % 37 == 36) async_eval(a.back()); }
    eval(a); eval(c); bool ok = true; for (int i = 0; i < a.size(); i++) ok &= allclose(a[i], c[i], 1e-3, 1e-3, false, cpu).item<bool>(); return ok; });
  run("layers in turn on both GPUs, as on the CPU's", [&] {
    auto h = rnd({2, 32, 128}, 3, cpu), n = ones({128}, cpu); std::vector<array> w; for (int i = 0; i < 6; i++) w.push_back(multiply(rnd({128, 128}, 10 + i, cpu), array(.1f), cpu));
    eval(h, n); eval(w); auto a = h, b = h; for (int i = 0; i < 6; i++) { a = layer(a, w[i], n, i % 2 ? nv : mac); b = layer(b, w[i], n, mac); }
    return allclose(a, b, 1e-3, 1e-3, false, cpu).item<bool>() && !array_equal(a, h, cpu).item<bool>(); });
  run("gradient through both", [&] {
    auto f = [&](Device p, Device q) { return grad([=](const array& v) { return sum(square(tanh(matmul(sin(v, p), v, q), p), q), cpu); })(x); };
    auto g = f(mac, nv); return same(g, f(cpu, cpu)) && same(f(nv, mac), g); });
  run("compiled, its parts on both", [&] {
    auto f = compile([](const std::vector<array>& v) { return std::vector<array>{add(exp(multiply(v[0], v[1], nv), nv), tanh(add(v[0], v[1], mac), mac), nv)}; });
    bool ok = true; for (int i = 0; i < 3; i++) ok &= same(f({x, y})[0], add(exp(multiply(x, y, cpu), cpu), tanh(add(x, y, cpu), cpu), cpu)); return ok; });
  run("two threads, one per GPU, and back", [&] {
    bool r[2]; std::thread t[2]; for (int i = 0; i < 2; i++) t[i] = std::thread([&, i] { try { auto s = new_stream(i ? nv : mac), o = new_stream(i ? mac : nv); auto v = x;
      for (int k = 0; k < 40; k++) { v = tanh(add(v, y, k % 5 ? s : o), s); eval(v); } auto c = x; for (int k = 0; k < 40; k++) c = tanh(add(c, y, cpu), cpu); r[i] = same(v, c); clear_streams(); } catch (std::exception& e) { printf("   %s\n", e.what()); r[i] = false; } });
    t[0].join(); t[1].join(); return r[0] && r[1]; });
  run("an error on the card, then work again", [&] {
    try { eval(linalg::inv(x, nv)); return false; } catch (const std::exception&) {} return same(add(x, y, nv), add(x, y, cpu)); });
  run("memory goes back (60 x 400 MB through the card)", [&] {
    for (int i = 0; i < 60; i++) { auto v = add(ones({100, 1000, 1000}, mac), array(float(i)), nv); if (max(v, mac).item<float>() != i + 1) return false; } return true; });
  for (auto [a, b, n] : {std::tuple{mac, nv, "Mac to card"}, std::tuple{nv, mac, "card to Mac"}}) for (int kb : {16, 1024, 262144}) { float mb = kb / 1024.f;
    auto t = ones({kb, 1 << 8}, a); eval(t); double best = 1e9; for (int i = 0; i < 6; i++) { auto s = std::chrono::steady_clock::now(); auto c = copy(t, b); auto z = slice(contiguous(c, false, b), {0, 0}, {1, 1}, b); eval(add(z, array(1.f), b)); best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - s).count()); }
    printf("  %s, %g MB: %.2f ms, %.2f GB/s\n", n, mb, best * 1e3, mb / 1024. / best); }
  printf("both: %d wrong\n", bad); return bad;
}
