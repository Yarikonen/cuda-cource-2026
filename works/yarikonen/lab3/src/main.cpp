#include <png.h>

#include <charconv>
#include <chrono>
#include <climits>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "gpu.hpp"

namespace {
using Clock = std::chrono::steady_clock;
using Pixels = std::vector<unsigned char>;

struct Args {
  const char *input = nullptr;
  const char *output = nullptr;
  Options options;
};

int Positive(std::string_view s) {
  int n;
  auto end = s.data() + s.size();
  auto result = std::from_chars(s.data(), end, n);
  if (result.ec != std::errc{} || result.ptr != end || n <= 0) {
    throw std::invalid_argument("Expected a positive integer");
  }
  return n;
}

Mode ParseMode(std::string_view value) {
  if (value == "global") {
    return Mode::global;
  }
  if (value == "shared") {
    return Mode::shared;
  }
  if (value == "shared1x8") {
    return Mode::shared1x8;
  }
  if (value == "shared1x8_strip") {
    return Mode::shared1x8_strip;
  }
  throw std::invalid_argument("Invalid mode");
}

Args ParseArgs(int argc, char **argv) {
  Args args;
  auto &opt = args.options;
  if (argc % 2 == 0) {
    throw std::invalid_argument("Missing argument value");
  }
  for (int i = 1; i < argc; i += 2) {
    std::string_view key = argv[i];
    std::string_view value = argv[i + 1];
    if (key == "--input") {
      args.input = argv[i + 1];
    } else if (key == "--output") {
      args.output = argv[i + 1];
    } else if (key == "--mode") {
      opt.mode = ParseMode(value);
    } else if (key == "--block-x") {
      opt.block_x = Positive(value);
    } else if (key == "--block-y") {
      opt.block_y = Positive(value);
    } else if (key == "--repeat") {
      opt.repeat = Positive(value);
    } else {
      throw std::invalid_argument("Invalid argument or mode");
    }
  }
  if (!args.input || !args.output || !*args.input || !*args.output ||
      opt.block_x > 1024 / opt.block_y) {
    throw std::invalid_argument("Missing path or invalid block size");
  }
  if (opt.mode == Mode::shared1x8 && opt.block_x < 3) {
    throw std::invalid_argument("shared1x8 requires --block-x >= 3");
  }
  return args;
}

struct Image {
  png_image png{};
  Image() { png.version = PNG_IMAGE_VERSION; }
  ~Image() { png_image_free(&png); }
};

Pixels ReadPng(const char *path, png_image &png) {
  if (!png_image_begin_read_from_file(&png, path)) {
    throw std::invalid_argument(png.message);
  }
  if ((png.format != PNG_FORMAT_RGB && png.format != PNG_FORMAT_GRAY) ||
      png.width > INT_MAX / png.height) {
    throw std::invalid_argument("Expected an 8-bit RGB or grayscale PNG");
  }
  Pixels pixels(PNG_IMAGE_SIZE(png));
  if (!png_image_finish_read(&png, nullptr, pixels.data(), 0, nullptr)) {
    throw std::invalid_argument(png.message);
  }
  return pixels;
}

Pixels Grayscale(const Pixels &rgb) {
  Pixels gray(rgb.size() / 3);
  for (size_t i = 0; i < gray.size(); ++i) {
    int r = rgb[3 * i];
    int g = rgb[3 * i + 1];
    int b = rgb[3 * i + 2];
    gray[i] = (299 * r + 587 * g + 114 * b + 500) / 1000;
  }
  return gray;
}

double Ms(Clock::time_point start, Clock::time_point stop) {
  return std::chrono::duration<double, std::milli>(stop - start).count();
}

void Run(const Args &args) {
  auto start = Clock::now();
  Image image;
  auto &png = image.png;
  Pixels pixels = ReadPng(args.input, png);
  auto read = Clock::now();
  if (png.format == PNG_FORMAT_RGB) {
    pixels = Grayscale(pixels);
  }
  auto gray = Clock::now();
  Pixels edges(pixels.size());
  Times t =
      RunGpu(pixels.data(), edges.data(), png.width, png.height, args.options);
  auto write = Clock::now();
  png.format = PNG_FORMAT_GRAY;
  png.flags |= PNG_IMAGE_FLAG_FAST;
  if (!png_image_write_to_file(&png, args.output, 0, edges.data(), 0,
                               nullptr)) {
    throw std::runtime_error(png.message);
  }
  auto end = Clock::now();
  std::cout << "read_ms=" << Ms(start, read) << " gray_ms=" << Ms(read, gray)
            << " h2d_ms=" << t.h2d << " kernel_ms=" << t.kernel
            << " d2h_ms=" << t.d2h << " write_ms=" << Ms(write, end)
            << " total_ms=" << Ms(start, end) << '\n';
}
}  // namespace

int main(int argc, char **argv) {
  if (argc == 2 && std::string_view(argv[1]) == "--help") {
    std::cout
        << "submission --input input.png --output edges.png "
           "[--mode global|shared|shared1x8|shared1x8_strip] [--block-x "
           "16] [--block-y 16] "
           "[--repeat 1]\n"
           "8-bit RGB or gray PNG without alpha -> 8-bit gray PNG. Default: "
           "global.\n"
           "shared1x8 requires block-x >= 3 (two halo columns).\n"
           "Block dimensions: up to 1024 threads. Repeat > 1 adds one "
           "warmup.\n";
    return 0;
  }
  try {
    Run(ParseArgs(argc, argv));
  } catch (const std::invalid_argument &e) {
    std::cerr << e.what() << '\n';
    return 2;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
  return 0;
}
